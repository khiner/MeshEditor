#include "usd/SceneImport.h"
#include "usd/AnimationImport.h"
#include "usd/AudioImport.h"
#include "usd/PhysicsImport.h"
#include "usd/Scene.h"

#include "Profile.h"
#include "TransformMath.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "action/Object.h"
#include "gpu/PBRMaterial.h"
#include "graph/Graph.h"
#include "graph/MaterialImport.h"
#include "materialx/Library.h"
#include "mesh/Mesh.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshCreate.h"
#include "mesh/MeshStore.h"
#include "object/ObjectOps.h"
#include "render/GpuBufferOps.h"
#include "render/LightComponents.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "render/Textures.h"
#include "scene/CameraLens.h"
#include "scene/Entity.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "viewport/ViewportEvents.h"

#include <format>
#include <map>

namespace usd {
void WriteEdgeCreases(MeshStore &meshes, uint32_t store_id, const Subdivision &subdivision) {
    if (subdivision.CreaseEdges.empty()) return;
    std::map<std::pair<uint32_t, uint32_t>, float> sharpness;
    for (size_t i = 0; i < subdivision.CreaseEdges.size(); ++i) {
        const auto [a, b] = subdivision.CreaseEdges[i];
        sharpness[std::minmax(a, b)] = subdivision.CreaseSharpness[i];
    }
    const Mesh mesh{meshes, store_id};
    const auto &connectivity = mesh.GetConnectivity();
    const auto corners = meshes.Arenas().FaceCorners.Buffer.GetSpan<uint32_t>();
    const auto to_vertex = [&](Mesh::HH h) { return mesh.VertexOrdinal(Mesh::VH{corners[connectivity.HalfedgeAddress(*h).Value()]}); };
    const auto attribute = meshes.AddAttribute(store_id, AttributeDomain::Edge, AttributeType::Float, EdgeCreaseName).value();
    for (const auto e : mesh.edges()) {
        const auto h = connectivity.EdgeHalfedge(*e);
        const auto opposite = connectivity.Opposite(h);
        const auto from = opposite ? to_vertex(opposite) : to_vertex(connectivity.Previous(h));
        const auto found = sharpness.find(std::minmax(from, to_vertex(h)));
        if (found != sharpness.end()) meshes.SetAttribute<float>(attribute, *e, std::span{&found->second, 1u});
    }
}

namespace {
// A named attribute of the float components, in the domain.
CustomAttribute FloatAttribute(std::string_view name, AttributeType type, std::span<const float> values, SourceDomain domain = SourceDomain::Vertex) {
    CustomAttribute a{.Name = AttributeNameOf(name), .Type = type, .Words = std::vector<uint32_t>(values.size()), .Domain = domain};
    std::memcpy(a.Words.data(), values.data(), values.size_bytes());
    return a;
}

// A material of the load: a Material prim's for one side, or a gprim's generated display material.
struct LoadedMaterial {
    state::Entity Entity{state::Null};
    std::vector<std::string> Primvars; // The primvar of each texture coordinate set it reads
};

struct Loader {
    state::Registry &R;
    const Stage &S;
    Scene &In;
    graph::MaterialImport Context{};
    std::map<std::pair<std::string, bool>, LoadedMaterial> Materials{}; // By Material prim path and double-sidedness
    std::map<std::tuple<std::array<float, 4>, bool, bool>, state::Entity> DisplayMaterials{}; // By color, double-sidedness and translucency
    std::vector<std::pair<state::Entity, AnimationChannel>> Channels{}; // Keys of the materials' records

    // The material of each Material prim the slots bind, made single-sided, double-sided, or both as two materials.
    void LoadMaterials() {
        // MeshEditor's relationship holds the document's Material prims in its order, and each one's attribute the sides that no gprim binds.
        // Other materials build in the order of their first binding, since a prototype's path differs between opens of a stage.
        std::vector<std::pair<std::string, std::pair<bool, bool>>> sides; // Single, double
        std::map<std::string, size_t, std::less<>> side_of;
        const auto scope = PrimAt(S, "/Materials");
        const auto listed = scope ? RelationshipOf(*scope, "mesheditor:materials") : std::nullopt;
        for (const auto &path : listed ? Targets(*listed) : std::vector<std::string>{}) {
            const auto prim = PrimAt(S, path);
            if (!prim || !side_of.try_emplace(path, sides.size()).second) continue;
            const auto unbound = TokenOf(*prim, "mesheditor:unboundSides");
            sides.emplace_back(path, std::pair{unbound == "single" || unbound == "both", unbound == "double" || unbound == "both"});
        }
        const auto note = [&](const MaterialSlot &slot) {
            if (slot.Material.empty()) return;
            const auto [found, added] = side_of.try_emplace(slot.Material, sides.size());
            if (added) sides.emplace_back(slot.Material, std::pair{false, false});
            auto &[single, both] = sides[found->second].second;
            (slot.DoubleSided ? both : single) = true;
        };
        for (const auto &mesh : In.Meshes)
            for (const auto &slot : mesh.Slots) note(slot);
        for (const auto &node : In.Nodes) {
            if (const auto *shape = std::get_if<Shape>(&node.Content)) note(shape->Slot);
        }
        std::vector<MaterialSlot> variant_slots;
        for (const auto &[node, slots] : In.Variants.Slots) {
            for (uint32_t s = 0; s < slots.size(); ++s) {
                for (const auto &material : slots[s]) {
                    if (material) note(variant_slots.emplace_back(VariantSlot(node, s, *material)));
                }
            }
        }
        graph::ReadNetworks(Context, sides | std::views::transform([&](const auto &side) { return *PrimAt(S, side.first); }) | std::ranges::to<std::vector>());
        for (const auto &[path, used] : sides) {
            const auto prim = PrimAt(S, path);
            for (const bool double_sided : {false, true}) {
                if (!(double_sided ? used.second : used.first)) continue;
                // The builder gives the material it built for the prim already, so a second side builds anew.
                Context.Materials.erase(path);
                auto imported = graph::ImportMaterial(R, *prim, Context);
                if (!imported) {
                    action::Warn(R, std::format("{}, so the gprims that bind it take their display color", imported.error()));
                    break;
                }
                if (!double_sided) action::object::Apply(R, action::object::Action{action::object::UpdateMaterial<uint32_t>{imported->Material, uint16_t(offsetof(PBRMaterial, DoubleSided)), 0u}});
                for (auto &channel : imported->Channels) Channels.emplace_back(imported->Material, std::move(channel));
                Materials.emplace(std::pair{path, double_sided}, LoadedMaterial{imported->Material, std::move(imported->Primvars)});
            }
        }
        // A variant's material that does not load takes its display material here, so the materials build before the meshes whatever binds them.
        for (const auto &slot : variant_slots) MaterialOf(slot);
    }

    // The material slot of the node's gprim that binds the Material prim at the path.
    MaterialSlot VariantSlot(uint32_t node, uint32_t slot, const std::string &material) const {
        const auto &content = In.Nodes[node].Content;
        auto variant = std::holds_alternative<Shape>(content) ? std::get<Shape>(content).Slot : In.Meshes[std::get<uint32_t>(content)].Slots[slot];
        variant.Material = material;
        return variant;
    }

    // The slot's material: its Material prim's for its side, or a generated material of its display color when it binds none or one left out.
    LoadedMaterial MaterialOf(const MaterialSlot &slot) {
        if (!slot.Material.empty()) {
            if (const auto found = Materials.find(std::pair{slot.Material, slot.DoubleSided}); found != Materials.end()) return found->second;
        }
        const auto &c = slot.DisplayColor;
        const auto key = std::tuple{std::array{c.x, c.y, c.z, c.w}, slot.DoubleSided, slot.Translucent};
        if (const auto found = DisplayMaterials.find(key); found != DisplayMaterials.end()) return {found->second};
        const auto entity = AddMaterial(R, DisplayColorRecord(GetMaterials(R)[0], c, c.w < 1.f || slot.Translucent ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque, slot.DoubleSided ? 1u : 0u), "displayColor");
        R.Resources.get<RenderChanges>().Materials.emplace(entity);
        DisplayMaterials.emplace(key, entity);
        return {entity};
    }

    // Moves the texture coordinate sets the mesh's materials read into its four sets, with v flipped.
    // Other primvars typed as texture coordinates take the free sets in name order, and the rest stay named attributes.
    void AssignTexcoords(SceneMesh &mesh, MeshSource &source, std::span<const LoadedMaterial> slot_materials, std::string_view path) {
        std::array<std::string, MeshStore::MaxUvSets> names;
        for (const auto &material : slot_materials) {
            for (uint32_t set = 0; set < std::min<size_t>(material.Primvars.size(), MeshStore::MaxUvSets); ++set) {
                const auto &name = material.Primvars[set];
                if (name.empty()) continue;
                if (names[set].empty()) names[set] = name;
                else if (names[set] != name) action::Warn(R, std::format("The materials of the mesh {} read texture coordinate set {} from both {} and {}, and the set takes {}", path, set, names[set], name, names[set]));
            }
        }
        for (const auto &texcoords : mesh.Texcoords) {
            if (!texcoords.Role || std::ranges::contains(names, texcoords.Name)) continue;
            if (const auto free = std::ranges::find(names, std::string{}); free != names.end()) *free = texcoords.Name;
        }
        const std::array sets{&source.Attrs.TexCoords0, &source.Attrs.TexCoords1, &source.Attrs.TexCoords2, &source.Attrs.TexCoords3};
        for (auto &texcoords : mesh.Texcoords) {
            const auto set = std::ranges::find(names, texcoords.Name);
            if (set == names.end()) {
                source.Attrs.Custom.push_back(FloatAttribute(texcoords.Name, AttributeType::Vec2, std::span{reinterpret_cast<const float *>(texcoords.Values.Values.data()), texcoords.Values.Values.size() * 2u}, texcoords.Values.Domain));
                continue;
            }
            for (size_t i = 0; i < texcoords.Values.Values.size(); ++i) texcoords.Values.Values[i].y = texcoords.FlippedV[i];
            *sets[set - names.begin()] = std::move(texcoords.Values);
        }
    }

    // Appends a node of the kind to the mesh's graph, linked from the displayed node, and displays it.
    state::Entity AppendNode(state::Entity mesh_entity, uint16_t kind) {
        const auto from = R.get<const graph::GeometryGraph>(mesh_entity).DisplayNode;
        action::nodes::Apply(R, action::nodes::Action{action::nodes::AddNode{mesh_entity, action::nodes::KindNode{kind}}});
        const auto node = graph::NodesOf(R, mesh_entity).back();
        action::nodes::Apply(R, action::nodes::Action{action::nodes::Link{mesh_entity, from, graph::InputCountOf(R, from), node, 0u}});
        action::nodes::Apply(R, action::nodes::Action{action::nodes::SetDisplay{mesh_entity, node}});
        return node;
    }
    // A geompropvalue op node reading the named attribute of the type, linked into the node's input.
    void LinkAttribute(state::Entity mesh_entity, state::Entity to, std::string_view input, std::string_view attribute, mx::Type type, std::vector<uint32_t> fallback) {
        action::nodes::Apply(R, action::nodes::Action{action::nodes::AddNode{mesh_entity, action::nodes::OpNode{"geompropvalue"}}});
        const auto op = graph::NodesOf(R, mesh_entity).back();
        action::nodes::Apply(R, action::nodes::Action{action::nodes::SetOpInput{op, "default", std::make_unique<action::nodes::OpInputValue>(action::nodes::OpLiteral{type, std::move(fallback)})}});
        action::nodes::Apply(R, action::nodes::Action{action::nodes::SetOpInput{op, "geomprop", std::make_unique<action::nodes::OpInputValue>(std::string{attribute})}});
        const auto sockets = graph::SocketsOf(R, to);
        const auto socket = uint16_t(std::ranges::find_if(sockets, [&](const graph::Socket &s) { return s.Name && std::string_view{s.Name} == input; }) - sockets.begin());
        action::nodes::Apply(R, action::nodes::Action{action::nodes::Link{mesh_entity, op, graph::InputCountOf(R, op), to, socket}});
    }
};

PrimitiveParameters ParametersOf(const Shape &shape) {
    switch (shape.Type) {
        case ShapeType::Cube: return primitive::Cube{.HalfExtents = vec3{shape.Size, shape.Size, shape.Size} / 2.f};
        case ShapeType::Sphere: return primitive::UVSphere{.Radius = shape.Radius, .Slices = ShapeSegments, .Stacks = ShapeSegments / 2u};
        case ShapeType::Cylinder: return primitive::Cylinder{.Radius = shape.Radius, .Height = shape.Height, .TopRadius = shape.TopRadius, .Slices = ShapeSegments};
        case ShapeType::Cone: return primitive::Cylinder{.Radius = shape.Radius, .Height = shape.Height, .TopRadius = 0.f, .Slices = ShapeSegments};
        case ShapeType::Capsule: return primitive::Capsule{.Radius = shape.Radius, .Height = shape.Height, .Slices = ShapeSegments, .Rings = ShapeSegments / 4u};
        case ShapeType::Plane: return primitive::Plane{.HalfExtents = vec2{shape.Width, shape.Length} / 2.f};
    }
    return primitive::Cube{};
}
LinkCollection ToLinkCollection(const Link &link, std::span<const state::Entity> objects) {
    LinkCollection collection{.IncludeRoot = link.IncludeRoot};
    for (const auto [n, included] : link.Rules) {
        if (objects[n] != state::Null) collection.Rules.emplace(objects[n], included);
    }
    return collection;
}
// The path of the prim the object exports as: the path it loaded from when it keeps one, else its parent's path and its name as a prim name.
std::string PrimPathOf(const state::Registry &r, state::Entity object) {
    const auto *path = r.try_get<const PrimPath>(object);
    if (path && path->Value.starts_with('/')) return path->Value;
    const auto parent = ParentOrNull(r, object);
    const auto name = path ? path->Value.substr(path->Value.rfind('/') + 1u) : GetName(r, object);
    return std::format("{}/{}", parent == state::Null ? std::string{} : PrimPathOf(r, parent), PrimName(name));
}
} // namespace

std::expected<state::Entity, std::string> LoadStage(state::Registry &r, const std::filesystem::path &path) {
    const profile::CpuScope scope{"LoadStage"};
    const auto stage = Open(path);
    if (!stage) return std::unexpected{std::string{"the stage does not open"}};
    auto read = ReadScene(*stage);
    if (!read) return std::unexpected{std::move(read.error())};
    // MeshEditor's attributes of the default prim hold the names of the saved scene and its animation.
    const auto held_name = [&](std::string_view name) {
        const auto prim = DefaultPrim(*stage);
        return prim ? Get<std::string>(*prim, name) : std::nullopt;
    };
    // A document without a scene loads the stage into a new one, which holds what the stage keeps beyond its prims.
    if (FrameScene(r) == state::Null) {
        const auto created = r.create();
        r.emplace<::Scene>(created);
        r.emplace<Name>(created, path.stem().string());
    }
    // A scene holding no objects takes the saved scene's name.
    if (const auto scene_name = held_name("mesheditor:scene")) {
        const auto acting = FrameScene(r);
        if (std::ranges::none_of(r.view<const SceneMembership>(), [&](state::Entity root) { return InScene(r, root, acting); })) {
            r.emplace_or_replace<Name>(acting, *scene_name);
        }
    }
    auto &scene = *read;
    for (auto &problem : scene.Problems) action::Warn(r, std::move(problem));

    Loader loader{.R = r, .S = *stage, .In = scene};
    loader.LoadMaterials();

    // Meshes are created in one batch, the gprims' and then each point instancer's points per prototype.
    std::vector<MeshSource> sources;
    std::vector<uint32_t> mesh_of_source;
    std::vector<std::vector<uint32_t>> source_records;
    for (uint32_t m = 0; m < scene.Meshes.size(); ++m) {
        auto &mesh = scene.Meshes[m];
        if (mesh.Data.Positions.empty()) continue;
        std::vector<LoadedMaterial> slot_materials;
        std::vector<uint32_t> records;
        for (const auto &slot : mesh.Slots) {
            slot_materials.push_back(loader.MaterialOf(slot));
            records.push_back(MaterialIndexOf(r, slot_materials.back().Entity));
        }
        // The points of a mesh without faces take its one slot's material.
        auto element_slots = mesh.Data.FaceCount() == 0 ? std::vector<uint32_t>(mesh.Data.Positions.size(), 0u) : std::move(mesh.FaceSlots);
        MeshSource source{.Data = std::move(mesh.Data), .Attrs = std::move(mesh.Attrs), .Primitives = {.ElementPrimitiveIndices = std::move(element_slots), .MaterialIndices = records}, .FlatShaded = mesh.Faceted};
        loader.AssignTexcoords(mesh, source, slot_materials, mesh.Path);
        AttachDeform(scene, m, source);
        sources.push_back(std::move(source));
        mesh_of_source.push_back(m);
        source_records.push_back(std::move(records));
    }
    struct InstancerPart {
        uint32_t Node, Points;
    };
    std::vector<InstancerPart> instancer_parts;
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        auto *instancer = std::get_if<PointInstancer>(&scene.Nodes[n].Content);
        if (!instancer) continue;
        for (uint32_t p = 0; p < instancer->Points.size(); ++p) {
            auto &points = instancer->Points[p];
            MeshSource source{.Data = MeshData{std::move(points.Positions)}};
            source.Attrs.Custom.push_back(FloatAttribute("orientations", AttributeType::Vec4, std::span{reinterpret_cast<const float *>(points.Rotations.data()), points.Rotations.size() * 4u}));
            source.Attrs.Custom.push_back(FloatAttribute("scales", AttributeType::Vec3, std::span{reinterpret_cast<const float *>(points.Scales.data()), points.Scales.size() * 3u}));
            sources.push_back(std::move(source));
            instancer_parts.push_back({n, p});
        }
    }
    auto created = CreateMeshes(r, sources);
    std::vector<state::Entity> mesh_entities(scene.Meshes.size(), state::Null), instancer_meshes;
    for (uint32_t i = 0; i < created.size(); ++i) {
        const auto e = AddMeshData(r, created[i].StoreId);
        if (!created[i].AuthoredCornerNormals.empty() || sources[i].Attrs.Shading) r.emplace<AuthoredCornerNormals>(e, std::move(created[i].AuthoredCornerNormals), std::move(created[i].HeldCornerNormals));
        if (i >= mesh_of_source.size()) {
            instancer_meshes.push_back(e);
            continue;
        }
        const auto m = mesh_of_source[i];
        mesh_entities[m] = e;
        // A subdivided mesh appends a Subdivision Surface at its levels with its rules.
        if (const auto &subdivision = scene.Meshes[m].Subdivision) {
            WriteEdgeCreases(r.Resources.get<MeshStore>(), created[i].StoreId, *subdivision);
            const auto node = loader.AppendNode(e, graph::KindOf<graph::SubdivisionSurface>);
            const auto &rules = subdivision->Rules;
            r.replace<graph::SubdivisionSurface>(node, graph::SubdivisionSurface{.Levels = std::min(subdivision->Levels, uint32_t(field::SpecOf<&graph::SubdivisionSurface::Levels>.Max)), .Scheme = rules.Scheme, .Boundary = rules.Boundary, .FaceVarying = rules.FaceVarying, .Triangles = rules.Triangles});
        }
    }

    // Each prototype's objects form a scene subgraph the document keeps for its instances, inner prototypes first.
    ReserveEntityNames(r, scene.Nodes.size());
    std::vector<state::Entity> objects(scene.Nodes.size(), state::Null), subgraphs(scene.Prototypes.size(), state::Null);
    state::Entity first_camera = state::Null;
    const auto create = [&](uint32_t n) {
        const auto &node = scene.Nodes[n];
        if (node.Dropped) return;
        const ObjectCreateInfo info{.Name = node.Name, .Transform = node.Ops.value_or(ToTransform(node.Transform)), .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false};
        const MeshObjectCreateInfo mesh_info{.Name = node.Name, .Transform = info.Transform, .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false};
        state::Entity e = state::Null;
        if (const auto *mesh = std::get_if<uint32_t>(&node.Content); mesh && mesh_entities[*mesh] != state::Null) {
            e = AddMeshObject(r, mesh_entities[*mesh], mesh_info);
        } else if (const auto *shape = std::get_if<Shape>(&node.Content)) {
            const auto [mesh_entity, object] = AddMeshPrimitive(r, ParametersOf(*shape), mesh_info);
            e = object;
            const auto &o = shape->Orientation;
            if (o[0] != vec3{1, 0, 0} || o[1] != vec3{0, 1, 0} || o[2] != vec3{0, 0, 1}) {
                const auto node_entity = loader.AppendNode(mesh_entity, graph::KindOf<graph::TransformElements>);
                const mat3 rotation{o[0], o[1], o[2]};
                r.patch<graph::TransformElements>(node_entity, [&](auto &t) { t.Delta.R = Normalize(ToQuat(rotation)); });
            }
            // A curved shape shades smooth, with the edges of its flat caps sharp.
            if (shape->Type != ShapeType::Cube && shape->Type != ShapeType::Plane) {
                const auto shade = loader.AppendNode(mesh_entity, graph::KindOf<graph::Shade>);
                r.patch<graph::Shade>(shade, [](auto &s) { s.Mode = graph::ShadeMode::ByAngle; });
            }
            const auto material = loader.MaterialOf(shape->Slot).Entity;
            r.emplace_or_replace<MeshMaterialAssignment>(mesh_entity, 0u, material);
        } else if (const auto *camera = std::get_if<CameraLens>(&node.Content)) {
            e = AddCamera(r, info, *camera);
            if (first_camera == state::Null && node.Prototype == NoIndex) first_camera = e;
        } else if (const auto *light = std::get_if<Light>(&node.Content)) {
            e = AddLight(r, info, light->Value);
        } else if (const auto *instance = std::get_if<Instance>(&node.Content)) {
            e = AddInstance(r, subgraphs[instance->Prototype], info);
        } else if (const auto *skeleton = std::get_if<Skeleton>(&node.Content)) {
            e = AddSkeleton(r, scene.Animation, skeleton->Index, info, std::string_view{node.Path}.substr(node.Path.rfind('/') + 1u));
        } else {
            e = AddEmpty(r, info);
        }
        objects[n] = e;
        if (node.Parent != NoIndex) SetParent(r, e, objects[node.Parent]);
        if (node.Kept.Prims.empty()) return;
        if (node.Prototype == NoIndex || !scene.Prototypes[node.Prototype].Path.starts_with("/__Prototype")) {
            r.emplace<KeptPrims>(e, node.Kept);
            return;
        }
        // A native prototype's path changes between opens of a stage, so its objects keep paths below it.
        const auto below = [prefix = scene.Prototypes[node.Prototype].Path + "/"](const std::string &path) { return path.starts_with(prefix) ? path.substr(prefix.size()) : path; };
        KeptPrims kept;
        for (const auto &[path, prim] : node.Kept.Prims) {
            auto &relative = kept.Prims[below(path)] = prim;
            for (auto &[_, property] : relative.Properties) std::ranges::transform(property.Targets, property.Targets.begin(), below);
        }
        r.emplace<KeptPrims>(e, std::move(kept));
    };
    std::vector<std::vector<uint32_t>> prototype_nodes(scene.Prototypes.size());
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (const auto p = scene.Nodes[n].Prototype; p != NoIndex) prototype_nodes[p].push_back(n);
    }
    // Prototypes make their subgraphs in the order the read meets them, each after those of the prototypes it instances.
    std::vector<uint32_t> prototype_order;
    std::vector<bool> ordered(scene.Prototypes.size(), false);
    const auto order_prototype = [&](this auto &&self, uint32_t p) -> void {
        if (ordered[p]) return;
        ordered[p] = true;
        for (const auto n : prototype_nodes[p]) {
            if (const auto *instance = std::get_if<Instance>(&scene.Nodes[n].Content)) self(instance->Prototype);
        }
        prototype_order.push_back(p);
    };
    for (uint32_t p = 0; p < scene.Prototypes.size(); ++p) order_prototype(p);
    for (const auto p : prototype_order) {
        std::vector<state::Entity> items;
        for (const auto n : prototype_nodes[p]) {
            create(n);
            items.push_back(objects[n]);
        }
        std::ranges::sort(items);
        subgraphs[p] = graph::CreateSubgraphOfItems(r, FrameScene(r), std::move(items), {}, scene.Prototypes[p].Name);
        UnplaceSubgraph(r, subgraphs[p]);
    }
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (scene.Nodes[n].Prototype == NoIndex) create(n);
    }
    // A light's links hold the objects of the nodes their rules are on.
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto *light = std::get_if<Light>(&scene.Nodes[n].Content);
        if (!light || objects[n] == state::Null || (light->LightLink == Link{} && light->ShadowLink == Link{})) continue;
        r.emplace<LightLinks>(objects[n], ToLinkCollection(light->LightLink, objects), ToLinkCollection(light->ShadowLink, objects));
    }
    // A point instancer places each prototype's subgraph at its points, with the points' orientations and scales.
    std::vector<state::Entity> instancer_objects;
    for (uint32_t i = 0; i < instancer_parts.size(); ++i) {
        const auto [n, p] = instancer_parts[i];
        const auto &points = std::get<PointInstancer>(scene.Nodes[n].Content).Points[p];
        const auto mesh_entity = instancer_meshes[i];
        const auto node = loader.AppendNode(mesh_entity, graph::KindOf<graph::InstanceOnPoints>);
        r.patch<graph::InstanceOnPoints>(node, [&](auto &instances) { instances.Prototype = subgraphs[points.Prototype]; });
        loader.LinkAttribute(mesh_entity, node, "Rotation", "orientations", mx::Type::Vector4, {0u, 0u, 0u, std::bit_cast<uint32_t>(1.f)});
        loader.LinkAttribute(mesh_entity, node, "Scale", "scales", mx::Type::Vector3, {std::bit_cast<uint32_t>(1.f), std::bit_cast<uint32_t>(1.f), std::bit_cast<uint32_t>(1.f)});
        // The object takes the prim names of the instancer and the prototype.
        const auto &path = scene.Nodes[n].Path;
        const auto object = AddMeshObject(r, mesh_entity, {.Name = std::format("{} {}", path.substr(path.rfind('/') + 1u), scene.Prototypes[points.Prototype].Name), .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false});
        SetParent(r, object, objects[n]);
        instancer_objects.push_back(object);
    }
    SkinMeshes(r, scene, objects);
    // An object keeps its prim's path when its parent's path and its name give another, parents first.
    std::vector<std::pair<uint32_t, uint32_t>> depths; // Of each object outside the native prototypes, with its node
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (objects[n] == state::Null || scene.Nodes[n].Path.starts_with("/__Prototype")) continue;
        uint32_t depth = 0;
        for (auto e = ParentOrNull(r, objects[n]); e != state::Null; e = ParentOrNull(r, e)) ++depth;
        depths.emplace_back(depth, n);
    }
    std::ranges::sort(depths);
    for (const auto [_, n] : depths) {
        if (PrimPathOf(r, objects[n]) != scene.Nodes[n].Path) r.emplace<PrimPath>(objects[n], scene.Nodes[n].Path);
    }
    // A native prototype's object keeps its prim's path below the prototype where its name gives another prim name.
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto &path = scene.Nodes[n].Path;
        if (objects[n] == state::Null || !path.starts_with("/__Prototype")) continue;
        if (path.substr(path.rfind('/') + 1u) != PrimName(GetName(r, objects[n]))) r.emplace<PrimPath>(objects[n], path.substr(path.find('/', 1u) + 1u));
    }
    // An invisible prim hides its descendants.
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (!scene.Nodes[n].Invisible || objects[n] == state::Null) continue;
        r.emplace<Visibility>(objects[n], 0u);
        ApplyVisibility(r, objects[n]);
    }
    const auto frames = ImportPhysics(r, scene, objects, mesh_entities);
    {
        // Objects by prim, then the instancers' point objects and the physics frames.
        const auto acting = FrameScene(r);
        auto loaded = objects;
        loaded.append_range(instancer_objects);
        loaded.append_range(frames);
        std::erase_if(loaded, [&](state::Entity e) { return e == state::Null || !InScene(r, e, acting); });
        SelectLoadedObjects(r, loaded);
    }
    ImportAudio(r, scene, objects, loader.Context);
    // Each variant of a set that changes only material bindings maps the materials of its gprims' slots.
    if (!scene.Variants.Names.empty()) {
        for (const auto &[n, slots] : scene.Variants.Slots) {
            const auto &content = scene.Nodes[n].Content;
            const auto *mesh = std::get_if<uint32_t>(&content);
            const auto mesh_entity = mesh ? mesh_entities[*mesh] : r.get<const ObjectGeometry>(objects[n]).Entity;
            if (mesh_entity == state::Null) continue;
            MaterialVariantMappings mappings;
            for (uint32_t s = 0; s < slots.size(); ++s) {
                const auto &slot = mesh ? scene.Meshes[*mesh].Slots[s] : std::get<Shape>(content).Slot;
                mappings.DefaultMaterials.push_back(loader.MaterialOf(slot).Entity);
                auto &mapping = mappings.Mappings.emplace_back();
                for (const auto &material : slots[s]) mapping.push_back(material ? std::optional{loader.MaterialOf(loader.VariantSlot(n, s, *material)).Entity} : std::nullopt);
            }
            r.emplace_or_replace<MaterialVariantMappings>(mesh_entity, std::move(mappings));
        }
        r.emplace_or_replace<MaterialVariants>(state::Document, MaterialVariants{.Names = scene.Variants.Names});
    }

    // The dome, physics scenes and collision groups keep their prims on the scene.
    std::map<std::string, KeptPrim> scene_kept(scene.Physics.Kept.begin(), scene.Physics.Kept.end());
    if (scene.DomeLight) {
        const auto &dome = *scene.DomeLight;
        const auto acting = FrameScene(r);
        ImageLight light{.Rotation = Normalize(ToQuat(dome.Environment)), .Intensity = dome.Intensity, .Source = dome.Color * dome.Intensity};
        if (!dome.File.empty()) {
            light.Source = EquirectangularImageLight{graph::ImportImage(r, loader.Context, dome.File, dome.Image).Image};
            light.Tint = dome.Color;
        } else {
            light.Intensity = 1;
        }
        r.emplace_or_replace<ImageLight>(acting, std::move(light));
        if (dome.ShadowLink == Link{}) r.remove<LightLinks>(acting);
        else r.emplace_or_replace<LightLinks>(acting, LightLinks{.Shadow = ToLinkCollection(dome.ShadowLink, objects)});
        scene_kept.insert(dome.Kept.Prims.begin(), dome.Kept.Prims.end());
        ResetImportedEnvironments(r);
        r.get_or_emplace<PendingViewSetup>(state::Document).WorldOpacity = 1.f;
    }
    if (!scene_kept.empty()) {
        const auto acting = FrameScene(r);
        if (const auto *kept = r.try_get<const KeptPrims>(acting)) scene_kept.insert(kept->Prims.begin(), kept->Prims.end());
        r.emplace_or_replace<KeptPrims>(acting, KeptPrims{std::move(scene_kept)});
    }
    KeyChannels(r, scene, objects, std::move(loader.Channels), held_name("mesheditor:animation").value_or(path.stem().string()));
    return first_camera;
}
} // namespace usd
