#include "usd/SceneImport.h"
#include "usd/AnimationImport.h"
#include "usd/AudioImport.h"
#include "usd/PhysicsImport.h"
#include "usd/Scene.h"

#include "Path.h"
#include "Profile.h"
#include "TransformMath.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "action/Object.h"
#include "armature/ArmatureSchema.h"
#include "armature/BoneConstraint.h"
#include "gpu/PBRMaterial.h"
#include "graph/Graph.h"
#include "graph/MaterialImport.h"
#include "materialx/Library.h"
#include "mesh/Mesh.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshCreate.h"
#include "mesh/MeshStore.h"
#include "object/ObjectOps.h"
#include "physics/PhysicsTypes.h"
#include "render/GpuBufferOps.h"
#include "render/LightComponents.h"
#include "render/MaterialComponents.h"
#include "render/MaterialTextureSchema.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "render/Textures.h"
#include "scene/CameraLens.h"
#include "scene/Entity.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "state/EntityReferences.h"
#include "viewport/ViewCameraOps.h"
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
CustomAttribute FloatAttribute(std::string_view name, AttributeType type, std::span<const float> values, SourceDomain domain = SourceDomain::Vertex) {
    CustomAttribute a{.Name = AttributeNameOf(name), .Type = type, .Words = std::vector<uint32_t>(values.size()), .Domain = domain};
    std::memcpy(a.Words.data(), values.data(), values.size_bytes());
    return a;
}

struct LoadedMaterial {
    state::Entity Entity{state::Null};
    std::vector<std::string> Primvars;
};

// Use retained UV names or set names through the material's last referenced set.
std::vector<std::string> PrimvarsOf(const state::Registry &r, state::Entity material) {
    if (const auto *sets = r.try_get<const MaterialUvSets>(material)) return sets->Names;
    const auto &record = GetMaterials(r)[r.get<const Material>(material).Index];
    uint32_t count = record.Anisotropy.Strength != 0.f ? 1u : 0u;
    ForEachTexture(record, [&](const TextureInfo &texture) {
        if (texture.Slot != InvalidSlot) count = std::max(count, texture.TexCoord + 1u);
    });
    return std::views::iota(0u, count) | std::views::transform(UvSetName) | std::ranges::to<std::vector>();
}

struct Loader {
    state::Registry &R;
    const Stage &S;
    const Scene &In;
    const std::filesystem::path &File;
    bool Splice{false}; // Reuse document materials for bound prims and display colors in subtree reads.
    graph::MaterialImport Context{};
    struct MaterialPrim {
        std::optional<Prim> Handle;
        std::array<bool, 2> Sides{};
        std::array<std::optional<LoadedMaterial>, 2> Loaded;
    };
    std::map<std::string, MaterialPrim> Materials{};
    std::map<std::tuple<std::array<float, 4>, bool, bool>, LoadedMaterial> DisplayMaterials{}; // By color, double-sidedness and translucency
    std::vector<std::pair<state::Entity, AnimationChannel>> Channels{};

    using PrimvarReads = std::vector<std::span<const std::string>>;

    // Build materials for each bound side and return additional UV requirements per mesh.
    std::vector<PrimvarReads> LoadMaterials() {
        // Respect recorded material order and unbound sides.
        // Build remaining materials in first-binding order because prototype paths vary across stage opens.
        std::vector<decltype(Materials)::value_type *> ordered;
        const auto find = [&](const std::string &path) -> MaterialPrim * {
            if (path.empty()) return nullptr;
            auto [entry, added] = Materials.try_emplace(path);
            auto &value = entry->second;
            if (added && (value.Handle = PrimAt(S, path))) ordered.push_back(&*entry);
            return value.Handle ? &value : nullptr;
        };
        const auto scope = Splice ? std::nullopt : PrimAt(S, "/Materials");
        const auto listed = scope ? RelationshipOf(*scope, "mesheditor:materials") : std::nullopt;
        for (const auto &path : listed ? Targets(*listed) : std::vector<std::string>{}) {
            if (auto *material = find(path)) {
                const auto unbound = TokenOf(*material->Handle, "mesheditor:unboundSides");
                auto &[single, both] = material->Sides;
                single |= unbound == "single" || unbound == "both";
                both |= unbound == "double" || unbound == "both";
            }
        }
        const auto note = [&](const std::string &path, bool double_sided) {
            auto *material = find(path);
            if (material) material->Sides[double_sided] = true;
            return material != nullptr;
        };
        const auto note_slot = [&](const MaterialSlot &slot) {
            for (const auto &path : slot.Opinions) {
                if (path) note(*path, slot.DoubleSided);
            }
        };
        for (const auto &mesh : In.Meshes)
            for (const auto &slot : mesh.Slots) note_slot(slot);

        struct Use {
            const MaterialSlot &Slot;
            const std::string &Path;
            uint32_t Mesh;
            bool Prewarm{};
        };
        std::vector<Use> uses;
        for (const auto &node : In.Nodes) {
            if (const auto *shape = std::get_if<Shape>(&node.Content)) note_slot(shape->Slot);
            const auto *mesh = std::get_if<uint32_t>(&node.Content);
            if (!mesh) continue;
            for (const auto &slot : MaterialSlotsOf(In, node)) {
                if (!node.SharedSlots.empty()) note_slot(slot);
                // On a shared mesh these reads follow the canonical slots in placement order.
                for (const auto &path : slot.Opinions | std::views::drop(1)) {
                    if (path && !path->empty()) uses.push_back({slot, *path, *mesh});
                }
                if (!node.SharedSlots.empty()) uses.push_back({slot, AllMaterialPath(slot), *mesh});
            }
        }
        const auto note_bindings = [&](const auto &bindings) {
            for (const auto &binding : bindings) {
                if (!binding.Material || binding.Material->empty()) continue;
                const auto &node = In.Nodes[binding.Node];
                const auto *mesh = std::get_if<uint32_t>(&node.Content);
                const auto &slot = MaterialSlotsOf(In, node)[binding.Slot];
                const bool exists = note(*binding.Material, slot.DoubleSided);
                if (!exists && !mesh) continue;
                uses.push_back({slot, *binding.Material, mesh ? *mesh : NoIndex, exists});
            }
        };
        for (const auto &set : In.Variants) {
            note_bindings(set.Base);
            for (const auto &[_, bindings] : set.Variants) note_bindings(bindings);
        }
        if (Splice) {
            const auto records = GetMaterials(R);
            for (const auto [e, material, path, file] : R.view<const Material, const PrimPath, const ::Path>().each()) {
                const auto found = Materials.find(path.Value);
                if (file.Value != File || found == Materials.end() || !found->second.Handle) continue;
                const bool double_sided = records[material.Index].DoubleSided != 0u;
                if (auto &loaded = found->second.Loaded[double_sided]; found->second.Sides[double_sided] && !loaded) loaded.emplace(e, PrimvarsOf(R, e));
            }
        }
        const auto builds = [](const MaterialPrim &material, bool double_sided) { return material.Sides[double_sided] && !material.Loaded[double_sided]; };
        graph::ReadNetworks(Context, ordered | std::views::filter([&](const auto *entry) { return builds(entry->second, false) || builds(entry->second, true); }) | std::views::transform([](const auto *entry) { return *entry->second.Handle; }) | std::ranges::to<std::vector>());
        for (auto *entry : ordered) {
            auto &[path, material] = *entry;
            for (const bool double_sided : {false, true}) {
                if (!builds(material, double_sided)) continue;
                // Rebuild the second side to avoid reusing the cached first side.
                Context.Materials.erase(path);
                auto imported = graph::ImportMaterial(R, *material.Handle, Context);
                if (!imported) {
                    action::Warn(R, std::format("{}, so the gprims that bind it take their display color", imported.error()));
                    break;
                }
                if (!double_sided) action::object::Apply(R, action::object::Action{action::object::UpdateMaterial<uint32_t>{imported->Material, uint16_t(offsetof(PBRMaterial, DoubleSided)), 0u}});
                for (auto &channel : imported->Channels) Channels.emplace_back(imported->Material, std::move(channel));
                // Reuse materials by prim and file except inside native prototypes with unstable paths.
                if (!path.starts_with("/__Prototype")) {
                    R.emplace<PrimPath>(imported->Material, path);
                    R.emplace<::Path>(imported->Material, File);
                }
                material.Loaded[double_sided].emplace(imported->Material, std::move(imported->Primvars));
            }
        }
        // Existing variant Material prims that fail to build take their display fallback before other placements.
        for (const auto &use : uses) {
            if (use.Prewarm) MaterialOf(use.Slot, use.Path);
        }
        std::vector<PrimvarReads> placement_reads(In.Meshes.size());
        for (const auto &use : uses) {
            if (use.Mesh == NoIndex) continue;
            const auto &primvars = MaterialOf(use.Slot, use.Path).Primvars;
            if (!primvars.empty()) placement_reads[use.Mesh].push_back(primvars);
        }
        return placement_reads;
    }

    const LoadedMaterial &MaterialOf(const MaterialSlot &slot, const std::string &path) {
        if (!path.empty()) {
            if (const auto found = Materials.find(path); found != Materials.end()) {
                if (const auto &material = found->second.Loaded[slot.DoubleSided]) return *material;
            }
        }
        const auto &c = slot.DisplayColor;
        const auto key = std::tuple{std::array{c.x, c.y, c.z, c.w}, slot.DoubleSided, slot.Translucent};
        if (const auto found = DisplayMaterials.find(key); found != DisplayMaterials.end()) return found->second;
        const auto records = GetMaterials(R);
        const auto record = DisplayColorRecord(records[0], c, c.w < 1.f || slot.Translucent ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque, slot.DoubleSided ? 1u : 0u);
        auto entity = state::Null;
        if (Splice) {
            for (const auto [e, material] : R.view<const Material>(state::Exclude<PrimPath>).each()) {
                if (entity == state::Null && material.Name == "displayColor" && std::memcmp(&records[material.Index], &record, sizeof record) == 0) entity = e;
            }
        }
        if (entity == state::Null) {
            entity = AddMaterial(R, record, "displayColor");
            R.Resources.get<RenderChanges>().Materials.emplace(entity);
        }
        return DisplayMaterials.emplace(key, LoadedMaterial{entity}).first->second;
    }

    state::Entity BindingMaterial(const MaterialSlot &slot, MaterialPurpose purpose, const std::string &path) {
        if (path.empty() && purpose != MaterialPurpose::All) return state::Null;
        return MaterialOf(slot, path).Entity;
    }

    // Fill the four V-flipped UV slots with material inputs first, then typed UV sets in name order.
    // Preserve remaining primvars as named attributes.
    void AssignTexcoords(SceneMesh &mesh, MeshSource &source, const PrimvarReads &reads) {
        std::array<std::string, MeshStore::MaxUvSets> names;
        for (const auto primvars : reads) {
            for (uint32_t set = 0; set < std::min<size_t>(primvars.size(), MeshStore::MaxUvSets); ++set) {
                const auto &name = primvars[set];
                if (name.empty()) continue;
                if (names[set].empty()) names[set] = name;
                else if (names[set] != name) action::Warn(R, std::format("The materials of the mesh {} read texture coordinate set {} from both {} and {}, and the set takes {}", mesh.Path, set, names[set], name, names[set]));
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

    state::Entity AppendNode(state::Entity mesh_entity, uint16_t kind) {
        const auto from = R.get<const graph::GeometryGraph>(mesh_entity).DisplayNode;
        action::nodes::Apply(R, action::nodes::Action{action::nodes::AddNode{mesh_entity, action::nodes::KindNode{kind}}});
        const auto node = graph::NodesOf(R, mesh_entity).back();
        action::nodes::Apply(R, action::nodes::Action{action::nodes::Link{mesh_entity, from, graph::InputCountOf(R, from), node, 0u}});
        action::nodes::Apply(R, action::nodes::Action{action::nodes::SetDisplay{mesh_entity, node}});
        return node;
    }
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
} // namespace

std::string PrimPathOf(const state::Registry &r, state::Entity object) {
    const auto *path = r.try_get<const PrimPath>(object);
    if (path && path->Value.starts_with('/')) return path->Value;
    const auto parent = ParentOrNull(r, object);
    const auto name = path ? path->Value.substr(path->Value.rfind('/') + 1u) : GetName(r, object);
    return std::format("{}/{}", parent == state::Null ? std::string{} : PrimPathOf(r, parent), PrimName(name));
}

std::vector<ObjectVariantSet> ObjectVariantSets(const state::Registry &r) {
    std::vector<ObjectVariantSet> sets;
    for (const auto [owner, materials] : r.view<const ObjectMaterialVariants>().each()) {
        for (const auto &set : materials.Sets) sets.push_back({owner, "", PrimPathOf(r, owner), set.Name, set.Selection, set.Variants | std::views::keys | std::ranges::to<std::vector>()});
    }
    for (const auto [owner, _, kept] : r.view<const ::Path, const KeptPrims>().each()) {
        for (const auto &[prim, held] : kept.Prims) {
            if (prim.starts_with("/__Prototype")) continue;
            for (const auto &[name, set] : held.VariantSets) sets.push_back({owner, prim, prim, name, set.Selection, set.Variants});
        }
    }
    return sets;
}

namespace {

std::optional<std::string> HeldName(const Stage &stage, std::string_view name) {
    const auto prim = DefaultPrim(stage);
    return prim ? Get<std::string>(*prim, name) : std::nullopt;
}

// Replacement context for a subtree import.
struct Splice {
    state::Entity Parent;
    std::vector<state::Entity> Scenes;
    std::map<std::string, state::Entity> Prototypes; // Preserve prototype subgraphs referenced outside the replaced subtree.
};

// Geometry source slot for the default binding.
MaterialSlot *SourceSlot(Scene &scene, const SceneBinding &binding) {
    auto &node = scene.Nodes[binding.Node];
    if (const auto *mesh = std::get_if<uint32_t>(&node.Content); mesh && node.SharedSlots.empty()) return &scene.Meshes[*mesh].Slots[binding.Slot];
    if (auto *shape = std::get_if<Shape>(&node.Content); shape && node.GeometrySource == node.Path) return &shape->Slot;
    return nullptr;
}

// Move overridden base bindings to the variant owner.
// With cleared_sources, use source defaults as bases and omit per-object base bindings.
void AddVariantSets(state::Registry &r, Scene &scene, std::span<const state::Entity> objects, Loader &loader, bool cleared_sources, std::map<state::Entity, ObjectMaterialVariants> &object_materials) {
    for (const auto &definition : scene.Variants) {
        const auto owner = objects[definition.Owner];
        if (owner == state::Null) continue;
        auto &data = object_materials[owner];
        const auto found = std::ranges::find(data.Sets, definition.Name, &MaterialVariantSet::Name);
        auto &set = found == data.Sets.end() ? data.Sets.emplace_back(MaterialVariantSet{.Name = definition.Name}) : *found;
        set.Selection = definition.Selection;
        const auto add = [&](MaterialBindings &out, const SceneBinding &binding, bool base) {
            const auto object = objects[binding.Node];
            const MaterialBindingSlot key{object, binding.Slot, BindingPurpose(binding.Purpose)};
            if (base) {
                if (const auto found = object_materials.find(object); found != object_materials.end()) found->second.Base.erase(key);
                if (!binding.Material && (binding.Purpose != MaterialPurpose::All || (cleared_sources && SourceSlot(scene, binding)))) return;
            }
            if (object == state::Null || !r.all_of<ObjectGeometry>(object)) return;
            const auto &slot = MaterialSlotsOf(scene, scene.Nodes[binding.Node])[binding.Slot];
            out.insert_or_assign(key, loader.BindingMaterial(slot, binding.Purpose, binding.Material.value_or("")));
        };
        for (const auto &binding : definition.Base) add(data.Base, binding, true);
        for (const auto &[name, bindings] : definition.Variants) {
            auto &out = set.Variants[name];
            for (const auto &binding : bindings) add(out, binding, false);
        }
    }
}

// Add a scene or replace the splice root and return node objects and the first camera outside prototypes.
std::pair<std::vector<state::Entity>, state::Entity> Import(state::Registry &r, const Stage &stage, Scene &scene, const std::filesystem::path &path, const Splice *splice) {
    for (auto &problem : scene.Problems) action::Warn(r, std::move(problem));

    // Use the source placement's binding with its variant set cleared.
    for (const auto &set : scene.Variants) {
        for (const auto &binding : set.Base) {
            if (binding.Purpose != MaterialPurpose::All || binding.Material) continue;
            if (auto *slot = SourceSlot(scene, binding); slot && !AllMaterialPath(*slot).empty()) slot->Opinions[0].reset();
        }
    }

    Loader loader{.R = r, .S = stage, .In = scene, .File = path, .Splice = splice != nullptr};
    const auto placement_reads = loader.LoadMaterials();

    // Batch gprims before instancer points grouped by prototype.
    std::vector<MeshSource> sources;
    std::vector<uint32_t> mesh_of_source;
    for (uint32_t m = 0; m < scene.Meshes.size(); ++m) {
        auto &mesh = scene.Meshes[m];
        if (mesh.Data.Positions.empty()) continue;
        Loader::PrimvarReads reads;
        std::vector<uint32_t> records;
        for (const auto &slot : mesh.Slots) {
            const auto &material = loader.MaterialOf(slot, AllMaterialPath(slot));
            records.push_back(MaterialIndexOf(r, material.Entity));
            if (!material.Primvars.empty()) reads.push_back(material.Primvars);
        }
        auto element_slots = mesh.Data.FaceCount() == 0 ? std::vector<uint32_t>(mesh.Data.Positions.size(), 0u) : std::move(mesh.FaceSlots);
        MeshSource source{.Data = std::move(mesh.Data), .Attrs = std::move(mesh.Attrs), .Primitives = {.ElementPrimitiveIndices = std::move(element_slots), .MaterialIndices = std::move(records)}, .FlatShaded = mesh.Faceted};
        reads.append_range(placement_reads[m]);
        loader.AssignTexcoords(mesh, source, reads);
        AttachDeform(scene, m, source);
        sources.push_back(std::move(source));
        mesh_of_source.push_back(m);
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
        if (const auto &subdivision = scene.Meshes[m].Subdivision) {
            WriteEdgeCreases(r.Resources.get<MeshStore>(), created[i].StoreId, *subdivision);
            const auto node = loader.AppendNode(e, graph::KindOf<graph::SubdivisionSurface>);
            const auto &rules = subdivision->Rules;
            r.replace<graph::SubdivisionSurface>(node, graph::SubdivisionSurface{.Levels = std::min(subdivision->Levels, uint32_t(field::SpecOf<&graph::SubdivisionSurface::Levels>.Max)), .Scheme = rules.Scheme, .Boundary = rules.Boundary, .FaceVarying = rules.FaceVarying, .Triangles = rules.Triangles});
        }
    }

    // Build nested prototype subgraphs before their instances.
    ReserveEntityNames(r, scene.Nodes.size());
    std::vector<state::Entity> objects(scene.Nodes.size(), state::Null), subgraphs(scene.Prototypes.size(), state::Null);
    state::Entity first_camera = state::Null;
    std::map<std::string, std::pair<state::Entity, uint32_t>> shape_sources;
    const auto create = [&](uint32_t n) {
        const auto &node = scene.Nodes[n];
        if (node.Dropped) return;
        const ObjectCreateInfo info{.Name = node.Name, .Transform = node.Ops.value_or(ToTransform(node.Transform)), .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false};
        const MeshObjectCreateInfo mesh_info{.Name = node.Name, .Transform = info.Transform, .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false};
        state::Entity e = state::Null;
        if (const auto *mesh = std::get_if<uint32_t>(&node.Content); mesh && mesh_entities[*mesh] != state::Null) {
            e = AddMeshObject(r, mesh_entities[*mesh], mesh_info);
        } else if (const auto *shape = std::get_if<Shape>(&node.Content)) {
            if (const auto source = shape_sources.find(node.GeometrySource); source != shape_sources.end()) {
                e = AddMeshObject(r, source->second.first, mesh_info);
            } else {
                const auto [mesh_entity, object] = AddMeshPrimitive(r, ParametersOf(*shape), mesh_info);
                e = object;
                const auto &o = shape->Orientation;
                if (o[0] != vec3{1, 0, 0} || o[1] != vec3{0, 1, 0} || o[2] != vec3{0, 0, 1}) {
                    const auto node_entity = loader.AppendNode(mesh_entity, graph::KindOf<graph::TransformElements>);
                    const mat3 rotation{o[0], o[1], o[2]};
                    r.patch<graph::TransformElements>(node_entity, [&](auto &t) { t.Delta.R = Normalize(ToQuat(rotation)); });
                }
                if (shape->Type != ShapeType::Cube && shape->Type != ShapeType::Plane) {
                    const auto shade = loader.AppendNode(mesh_entity, graph::KindOf<graph::Shade>);
                    r.patch<graph::Shade>(shade, [](auto &s) { s.Mode = graph::ShadeMode::ByAngle; });
                }
                const auto material = loader.MaterialOf(shape->Slot, AllMaterialPath(shape->Slot)).Entity;
                r.emplace_or_replace<MeshMaterialAssignment>(mesh_entity, 0u, material);
                if (!node.GeometrySource.empty()) shape_sources.emplace(node.GeometrySource, std::pair{mesh_entity, n});
            }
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
        // Retain native prototype paths relative to their unstable root.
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
    // Reuse externally referenced subgraphs during splices and build only new dependencies.
    std::vector<bool> ordered(scene.Prototypes.size(), false);
    if (splice) {
        std::vector<bool> used(scene.Prototypes.size(), false);
        const auto use = [&](this auto &&self, uint32_t n) -> void {
            std::vector<uint32_t> instanced;
            if (const auto *instance = std::get_if<Instance>(&scene.Nodes[n].Content)) instanced.push_back(instance->Prototype);
            if (const auto *instancer = std::get_if<PointInstancer>(&scene.Nodes[n].Content)) instanced.append_range(instancer->Points | std::views::transform(&InstancerPoints::Prototype));
            for (const auto p : instanced) {
                if (const auto found = splice->Prototypes.find(scene.Prototypes[p].Path); found != splice->Prototypes.end()) subgraphs[p] = found->second;
                else if (!used[p]) {
                    used[p] = true;
                    std::ranges::for_each(prototype_nodes[p], self);
                }
            }
        };
        for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
            if (scene.Nodes[n].Prototype == NoIndex && !scene.Nodes[n].Dropped) use(n);
        }
        for (uint32_t p = 0; p < scene.Prototypes.size(); ++p) ordered[p] = !used[p];
    }
    std::vector<uint32_t> prototype_order;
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
    for (uint32_t n = 0; splice && n < scene.Nodes.size(); ++n) {
        const auto parent = scene.Nodes[n].Parent;
        if (objects[n] == state::Null || scene.Nodes[n].Prototype != NoIndex || (parent != NoIndex && !scene.Nodes[parent].Dropped)) continue;
        SetParent(r, objects[n], splice->Parent);
        if (splice->Parent == state::Null) r.replace<SceneMembership>(objects[n], splice->Scenes);
    }
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto *light = std::get_if<Light>(&scene.Nodes[n].Content);
        if (!light || objects[n] == state::Null || (light->LightLink == Link{} && light->ShadowLink == Link{})) continue;
        r.emplace<LightLinks>(objects[n], ToLinkCollection(light->LightLink, objects), ToLinkCollection(light->ShadowLink, objects));
    }
    std::vector<state::Entity> instancer_objects;
    for (uint32_t i = 0; i < instancer_parts.size(); ++i) {
        const auto [n, p] = instancer_parts[i];
        const auto &points = std::get<PointInstancer>(scene.Nodes[n].Content).Points[p];
        const auto mesh_entity = instancer_meshes[i];
        const auto node = loader.AppendNode(mesh_entity, graph::KindOf<graph::InstanceOnPoints>);
        r.patch<graph::InstanceOnPoints>(node, [&](auto &instances) { instances.Subgraph = subgraphs[points.Prototype]; });
        loader.LinkAttribute(mesh_entity, node, "Rotation", "orientations", mx::Type::Vector4, {0u, 0u, 0u, std::bit_cast<uint32_t>(1.f)});
        loader.LinkAttribute(mesh_entity, node, "Scale", "scales", mx::Type::Vector3, {std::bit_cast<uint32_t>(1.f), std::bit_cast<uint32_t>(1.f), std::bit_cast<uint32_t>(1.f)});
        // Preserve both instancer and prototype prim names.
        const auto &path = scene.Nodes[n].Path;
        const auto object = AddMeshObject(r, mesh_entity, {.Name = std::format("{} {}", path.substr(path.rfind('/') + 1u), scene.Prototypes[points.Prototype].Name), .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false});
        SetParent(r, object, objects[n]);
        instancer_objects.push_back(object);
    }
    SkinMeshes(r, scene, objects);
    // Save paths that differ from parent path plus object name, processing parents first.
    std::vector<std::pair<uint32_t, uint32_t>> depths;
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
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto &path = scene.Nodes[n].Path;
        if (objects[n] == state::Null || !path.starts_with("/__Prototype")) continue;
        if (path.substr(path.rfind('/') + 1u) != PrimName(GetName(r, objects[n]))) r.emplace<PrimPath>(objects[n], path.substr(path.find('/', 1u) + 1u));
    }
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (!scene.Nodes[n].Invisible || objects[n] == state::Null) continue;
        r.emplace<Visibility>(objects[n], 0u);
        ApplyVisibility(r, objects[n]);
    }
    const auto frames = ImportPhysics(r, scene, objects, mesh_entities);
    if (!splice) {
        const auto acting = FrameScene(r);
        auto loaded = objects;
        loaded.append_range(instancer_objects);
        loaded.append_range(frames);
        std::erase_if(loaded, [&](state::Entity e) { return e == state::Null || !InScene(r, e, acting); });
        SelectLoadedObjects(r, loaded);
    }
    ImportAudio(r, scene, objects, loader.Context);
    std::map<state::Entity, ObjectMaterialVariants> object_materials;
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto &node = scene.Nodes[n];
        const auto object = objects[n];
        if (object == state::Null) continue;
        const auto slots = MaterialSlotsOf(scene, node);
        if (slots.empty()) continue;
        auto defaults = slots;
        if (const auto *mesh = std::get_if<uint32_t>(&node.Content)) defaults = scene.Meshes[*mesh].Slots;
        else if (const auto source = shape_sources.find(node.GeometrySource); source != shape_sources.end()) defaults = MaterialSlotsOf(scene, scene.Nodes[source->second.second]);

        for (uint32_t s = 0; s < slots.size(); ++s) {
            const auto &slot = slots[s], &base = defaults[s];
            const auto add = [&](MaterialPurpose purpose, const std::string &path) {
                object_materials[object].Base.emplace(MaterialBindingSlot{object, s, BindingPurpose(purpose)}, loader.BindingMaterial(slot, purpose, path));
            };
            const auto &all = AllMaterialPath(slot);
            if (all != AllMaterialPath(base) || slot.DoubleSided != base.DoubleSided || slot.DisplayColor != base.DisplayColor ||
                slot.Translucent != base.Translucent || (slot.Opinions[0] && all.empty())) add(MaterialPurpose::All, all);
            for (size_t p = 1u; p < ShadingPurposes.size(); ++p) {
                if (const auto &path = slot.Opinions[p]) add(ShadingPurposes[p], *path);
            }
        }
    }
    AddVariantSets(r, scene, objects, loader, true, object_materials);
    std::map<std::pair<state::Entity, std::string_view>, uint32_t> ranks;
    for (const auto &definition : scene.Variants) {
        if (const auto owner = objects[definition.Owner]; owner != state::Null) ranks.insert_or_assign(std::pair{owner, std::string_view{definition.Name}}, definition.Order);
    }
    for (auto &[object, materials] : object_materials) {
        if (materials.Base.empty() && materials.Sets.empty()) continue;
        // Multiple prims can share one owner, with ties in authored rank resolved by name.
        std::ranges::sort(materials.Sets, {}, [&](const MaterialVariantSet &set) {
            return std::pair{ranks.at({object, set.Name}), std::string_view{set.Name}};
        });
        r.emplace<ObjectMaterialVariants>(object, std::move(materials));
    }

    // Store retained dome, physics scene and collision group prims on the scene.
    std::map<std::string, KeptPrim> scene_kept(scene.Physics.Kept.begin(), scene.Physics.Kept.end());
    if (scene.DomeLight) {
        const auto &dome = *scene.DomeLight;
        const auto acting = FrameScene(r);
        ImageLight light{.Rotation = Normalize(ToQuat(dome.Environment)), .Intensity = dome.Intensity, .Source = dome.Color * dome.Intensity};
        if (!dome.File.empty()) {
            light.Source = EquirectangularImageLight{graph::ImportImage(r, loader.Context, dome.File, dome.Image).Image, dome.ColorSpace};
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
    KeyChannels(r, scene, objects, std::move(loader.Channels), HeldName(stage, "mesheditor:animation").value_or(path.stem().string()), splice != nullptr);
    // Keep the stage file for variant switching and share prototype sets across instances.
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (objects[n] == state::Null || scene.Nodes[n].Path.starts_with("/__Prototype")) continue;
        if (r.all_of<ObjectMaterialVariants>(objects[n]) || std::ranges::any_of(scene.Nodes[n].Kept.Prims, [](const auto &entry) { return !entry.second.VariantSets.empty() && !entry.first.starts_with("/__Prototype"); })) r.emplace<::Path>(objects[n], path);
    }
    return {std::move(objects), first_camera};
}
} // namespace

std::expected<state::Entity, std::string> LoadStage(state::Registry &r, const std::filesystem::path &path) {
    const profile::CpuScope scope{"LoadStage"};
    const auto stage = Open(path);
    if (!stage) return std::unexpected{std::string{"the stage does not open"}};
    auto read = ReadScene(*stage);
    if (!read) return std::unexpected{std::move(read.error())};
    // Create a scene for a document without one and store stage-level data there.
    if (FrameScene(r) == state::Null) {
        const auto created = r.create();
        r.emplace<::Scene>(created);
        r.emplace<Name>(created, path.stem().string());
    }
    // Apply the saved name to empty scenes.
    if (const auto scene_name = HeldName(*stage, "mesheditor:scene")) {
        const auto acting = FrameScene(r);
        if (std::ranges::none_of(r.view<const SceneMembership>(), [&](state::Entity root) { return InScene(r, root, acting); })) {
            r.emplace_or_replace<Name>(acting, *scene_name);
        }
    }
    return Import(r, *stage, *read, path, nullptr).second;
}

namespace {
template<typename... C> void Repoint(state::Registry &r, const std::map<state::Entity, state::Entity> &moved) {
    (
        [&] {
            for (const auto e : SortedEntities(r.view<const C>())) {
                auto value = r.get<const C>(e);
                bool changed = false;
                state::ForEachEntity(value, [&](state::Entity &reference) {
                    if (const auto found = moved.find(reference); found != moved.end()) reference = found->second, changed = true;
                });
                if (changed) r.replace<C>(e, std::move(value));
            }
        }(),
        ...);
}
} // namespace

std::expected<void, std::string> SelectVariant(state::Registry &r, state::Entity owner, const std::string &prim, const std::string &set, const std::string &variant) {
    const profile::CpuScope scope{"SelectVariant"};
    const auto *source = r.try_get<const ::Path>(owner);
    const KeptVariantSet *kept = nullptr;
    if (const auto *held = r.try_get<const KeptPrims>(owner)) {
        if (const auto found = held->Prims.find(prim); found != held->Prims.end() && found->second.VariantSets.contains(set)) kept = &found->second.VariantSets.at(set);
    }
    if (!source || !kept) return std::unexpected{std::string{"the object holds no such variant set"}};
    if (prim.starts_with("/__Prototype")) return std::unexpected{std::string{"the prim belongs to a prototype every instance of it shares"}};
    if (!variant.empty() && !std::ranges::contains(kept->Variants, variant)) return std::unexpected{std::format("the set has no variant {}", variant)};
    if (kept->Selection == variant) return {};
    const auto file = source->Value;

    // Apply existing selections with the new variant and use instance selections for native prototypes.
    std::vector<VariantChoice> selections;
    for (const auto &held : ObjectVariantSets(r)) {
        if (const auto *held_file = r.try_get<const ::Path>(held.Owner); held_file && held_file->Value == file) selections.push_back({held.PrimPath, held.Name, held.Selection});
    }
    const auto switched = std::ranges::find(selections, VariantChoice{prim, set, kept->Selection}) - selections.begin();
    const auto selecting = [&](const std::string &choice) {
        auto changed = selections;
        changed[switched].Variant = choice;
        return Open(file, true, changed);
    };
    const auto stage = selecting(variant);
    if (!stage) return std::unexpected{std::string{"the stage does not open"}};

    // Reread the outermost enclosing SkelRoot to preserve skin bindings.
    auto root = owner;
    for (auto e = owner; e != state::Null; e = ParentOrNull(r, e)) {
        if (const auto at = PrimAt(*stage, PrimPathOf(r, e)); at && IsSchema(*at, "SkelRoot")) root = e;
    }
    const auto root_path = PrimPathOf(r, root);
    auto read = ReadScene(*stage, root_path);
    if (!read) return std::unexpected{std::move(read.error())};
    auto &scene = *read;
    std::map<std::string, state::Entity> placed;
    const auto collect = [&](this const auto &self, state::Entity e) -> void {
        if (r.any_of<SubElementOf>(e)) return;
        placed.emplace(PrimPathOf(r, e), e);
        for (const auto child : ::Children{&r, e}) self(child);
    };
    collect(root);

    // Update binding-only variants in place except on instances that require rereading shared prototype prims.
    const auto owner_node = std::ranges::find_if(scene.Nodes, [&](const SceneNode &node) {
        const auto found = node.Kept.Prims.find(prim);
        return found != node.Kept.Prims.end() && found->second.VariantSets.contains(set);
    });
    if (owner_node != scene.Nodes.end() && !std::holds_alternative<Instance>(owner_node->Content)) {
        const auto at = PrimAt(*stage, prim);
        const auto sets = at ? VariantSets(*at) : std::vector<std::string>{};
        const auto order = uint32_t(std::ranges::find(sets, set) - sets.begin());
        if (auto material = ReadMaterialVariantSet(scene, uint32_t(owner_node - scene.Nodes.begin()), prim, order, set, kept->Variants, variant, *stage, selecting)) {
            std::vector<state::Entity> objects(scene.Nodes.size(), state::Null);
            for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
                if (const auto found = placed.find(scene.Nodes[n].Path); found != placed.end() && scene.Nodes[n].Prototype == NoIndex) objects[n] = found->second;
            }
            std::map<state::Entity, ObjectMaterialVariants> object_materials;
            const auto hold = [&](state::Entity e) {
                if (const auto *materials = r.try_get<const ObjectMaterialVariants>(e)) object_materials.emplace(e, *materials);
            };
            hold(owner);
            for (const auto &binding : material->Base) hold(objects[binding.Node]);
            scene.Variants = {std::move(*material)};
            Loader loader{.R = r, .S = *stage, .In = scene, .File = file, .Splice = true};
            loader.LoadMaterials();
            AddVariantSets(r, scene, objects, loader, false, object_materials);
            // Preserve authored set order.
            auto &owner_sets = object_materials.at(owner).Sets;
            const auto later = std::ranges::find_if(owner_sets.begin(), owner_sets.end() - 1, [&](const MaterialVariantSet &other) {
                const auto rank = uint32_t(std::ranges::find(sets, other.Name) - sets.begin());
                return rank > order && rank < sets.size();
            });
            std::rotate(later, owner_sets.end() - 1, owner_sets.end());
            for (auto &[object, materials] : object_materials) {
                if (materials.Base.empty() && materials.Sets.empty()) r.remove<ObjectMaterialVariants>(object);
                else r.emplace_or_replace<ObjectMaterialVariants>(object, std::move(materials));
            }
            r.patch<KeptPrims>(owner, [&](KeptPrims &kept_prims) {
                const auto entry = kept_prims.Prims.find(prim);
                entry->second.VariantSets.erase(set);
                if (!HoldsData(entry->second)) kept_prims.Prims.erase(entry);
            });
            // Retain object animation and key newly added materials.
            scene.Animation = {};
            KeyChannels(r, scene, objects, std::move(loader.Channels), HeldName(*stage, "mesheditor:animation").value_or(file.stem().string()), true);
            return {};
        }
    }

    if (!scene.Physics.Bodies.empty() || !scene.Physics.Colliders.empty() || !scene.Physics.Joints.empty()) return std::unexpected{std::format("the prims below {} hold UsdPhysics prims, which a variant switch leaves as they are", root_path)};
    if (std::ranges::none_of(scene.Nodes, [&](const SceneNode &node) { return node.Path == root_path; })) return std::unexpected{std::format("the stage holds no prim at {} with the selection", root_path)};
    std::map<std::string, std::pair<bool, bool>> selected;
    for (const auto &[path, e] : placed) selected.emplace(path, std::pair{r.all_of<Selected>(e), r.all_of<Active>(e)});
    Splice splice{.Parent = ParentOrNull(r, root)};
    if (splice.Parent == state::Null) splice.Scenes = r.get<const SceneMembership>(root).Scenes;
    Destroy(r, placed | std::views::values | std::ranges::to<std::vector>());
    // Remove replaced meshes and unshared prototypes first to free their names.
    ProcessObjectRemovals(r);
    CollectUnplacedSubgraphs(r);
    for (const auto [e, instance] : r.view<const ::Instance>().each()) {
        if (MembershipRoot(r, e) == state::Null) continue;
        const auto at = PrimAt(*stage, PrimPathOf(r, e));
        if (const auto prototype = at ? Prototype(*at) : std::nullopt) splice.Prototypes.try_emplace(Path(*prototype), instance.SubgraphEntity);
    }
    const auto objects = Import(r, *stage, scene, file, &splice).first;

    // Redirect external references by prim path.
    std::map<state::Entity, state::Entity> moved;
    for (uint32_t n = 0; n < objects.size(); ++n) {
        const auto found = placed.find(scene.Nodes[n].Path);
        if (objects[n] == state::Null || scene.Nodes[n].Prototype != NoIndex || found == placed.end()) continue;
        moved.emplace(found->second, objects[n]);
        const auto [is_selected, is_active] = selected.at(found->first);
        if (is_selected) r.emplace<Selected>(objects[n]);
        if (is_active) {
            r.clear<Active>();
            r.emplace<Active>(objects[n]);
        }
    }
    Repoint<LightLinks, ObjectMaterialVariants, BoneConstraints, TriggerNodes, ViewCameraState>(r, moved);
    return {};
}
} // namespace usd
