#include "usd/SceneImport.h"
#include "usd/AnimationImport.h"
#include "usd/AudioImport.h"
#include "usd/Geom.h"
#include "usd/LightFields.h"
#include "usd/PhysicsImport.h"
#include "usd/ValueClips.h"
#include "usd/VolumeLayer.h"

#include "Path.h"
#include "Profile.h"
#include "TransformMath.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "action/Object.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "armature/ArmatureComponents.h"
#include "armature/BoneConstraint.h"
#include "graph/GeometryCache.h"
#include "graph/MaterialImport.h"
#include "graph/MeshVolumes.h"
#include "graph/OpNodes.h"
#include "mesh/MeshComponents.h"
#include "object/ObjectOps.h"
#include "project/Assets.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "render/MaterialTextureSchema.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "state/EntityReferences.h"
#include "timeline/Timeline.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/ViewportEvents.h"
#include "volume/FogVoxels.h"

#include <zpp_bits.h>

namespace usd {
void RemoveMeshLight(state::Registry &r, state::Entity e) {
    if (!r.all_of<KeptPrims>(e)) return;
    for (auto &[path, prim] : r.edit<KeptPrims>(e).Prims) {
        if (prim.Type != "Mesh") continue;
        std::erase_if(prim.ApiSchemas, MeshLightSchema);
        std::erase_if(prim.Properties, [](const auto &entry) {
            const auto &name = entry.first;
            return name == "light:materialSyncMode" || name == "light:shaderId" || LightInput(name);
        });
    }
}
void DisconnectLightInput(state::Registry &r, state::Entity e, uint32_t offset) {
    if (!r.all_of<KeptPrims>(e)) return;
    const auto &light = r.get<const SceneLight>(e);
    std::string name;
    const auto match = [&]<auto M>(std::string_view input, auto...) {
        if (action::detail::FieldOffset<M>() == offset) name = input;
    };
    LightFields(light, 1, match);
    match.template operator()<&SceneLight::Profile>("inputs:shaping:ies:file");
    match.template operator()<&SceneLight::Map>("inputs:texture:file");
    match.template operator()<&SceneLight::Mapping>("inputs:texture:format");
    match.template operator()<&SceneLight::Pole>("poleAxis");
    match.template operator()<&SceneLight::Sync>("light:materialSyncMode");
    if (name.empty()) return;
    for (const auto &[path, prim] : r.get<const KeptPrims>(e).Prims) {
        if (light.Type == LightType::Mesh && prim.Type != "Mesh") continue;
        if (prim.Properties.contains(name)) {
            r.edit<KeptPrims>(e).Prims.at(path).Properties.erase(name);
            break;
        }
    }
}
MeshSource TakeMeshSource(SceneMesh &mesh) {
    auto source = mesh.Splats ? SplatCloud(*std::exchange(mesh.Splats, {})) : MeshSource{.Data = std::move(mesh.Data), .Attrs = std::move(mesh.Attrs), .Primitives = {.ElementPrimitiveIndices = std::move(mesh.FaceSlots)}, .FlatShaded = mesh.Faceted};
    if (!source.Data.FaceCount()) source.Primitives.ElementPrimitiveIndices.resize(source.Data.Positions.size());
    return source;
}

MeshSource InstanceSource(const PointInstancer &data, const InstancerPoints &part) {
    MeshSource source;
    const auto count = part.Rows.size();
    source.Data.Positions.reserve(count);
    CustomAttribute rotations{AttributeNameOf(RotationName), AttributeType::Vec4}, scales{AttributeNameOf(ScaleName), AttributeType::Vec3};
    rotations.Words.reserve(count * 4);
    scales.Words.reserve(count * 3);
    for (auto row : part.Rows) {
        const auto &[p, q, s] = data.Placements[row].Pose;
        source.Data.Positions.push_back(p);
        rotations.Words.append_range(Words(vec4{q.x, q.y, q.z, q.w}));
        scales.Words.append_range(std::bit_cast<std::array<uint32_t, 3>>(s));
    }
    source.Attrs.Custom.push_back(std::move(rotations));
    source.Attrs.Custom.push_back(std::move(scales));
    for (const auto &a : data.Attributes) {
        const size_t width = AttributeComponents(a.Type);
        auto &out = source.Attrs.Custom.emplace_back(a.Name, a.Type, std::vector<uint32_t>(count * width), a.Domain, a.Interpolation);
        auto dest = out.Words.begin();
        for (auto row : part.Rows) {
            const auto i = a.Interpolation == SurfaceInterpolation::Constant ? 0u : row;
            dest = std::copy_n(a.Words.begin() + i * width, width, dest);
        }
    }
    return source;
}

namespace {
// Distinguish shader edits at the same instance-relative material path.
uint64_t PrototypeMaterialHash(Prim material, const std::string &prototype) {
    std::vector<std::byte> bytes;
    zpp::bits::out archive{bytes};
    const auto add = [&](Prim prim) {
        auto data = ComposedPrim(prim);
        data.MakeTargetsRelative(prototype + "/");
        archive(Path(prim).substr(prototype.size()), data.Type, data.Properties).or_throw();
    };
    add(material);
    for (const auto child : Descendants(material)) add(child);
    return store::HashBytes(bytes).A;
}

// A mesh-specific preview can reference one listed material. Share it only while the composed
// MaterialX connections, inputs, samples and metadata still agree with the source.
bool SharesMaterialX(const Stage &stage, const std::string &path, const std::string &source) {
    std::set<std::string> seen;
    const auto read = [&](const std::string &root, const std::string &suffix) -> std::optional<KeptPrim> {
        const auto prim = PrimAt(stage, root + suffix);
        if (!prim) return {};
        auto data = ComposedPrim(*prim);
        if (suffix.empty()) {
            if (!data.Properties.contains("outputs:mtlx:surface")) return {};
            data.Properties.erase("outputs:surface");
            data.Properties.erase("outputs:displacement");
            data.Properties.erase("outputs:volume");
        }
        data.MakeTargetsRelative(root + "/");
        return data;
    };
    const auto same = [&](this auto &self, const std::string &suffix) -> bool {
        if (!seen.insert(suffix).second) return true;
        const auto data = read(path, suffix);
        if (!data || data != read(source, suffix)) return false;
        for (const auto &[_, property] : data->Properties)
            for (const auto &target : property.Targets)
                if (!target.starts_with('/') && !self("/" + target.substr(0, target.find('.')))) return false;
        return true;
    };
    return same("");
}

struct Loader {
    state::Registry &R;
    const Stage &S;
    const Scene &In;
    const std::filesystem::path &File;
    bool Splice{false}; // Reuse document materials for bound prims and display colors in subtree reads.
    graph::MaterialImport Context{.MetersPerUnit = float(MetersPerUnit(S))};
    struct MaterialPrim {
        std::optional<Prim> Handle;
        PrimPath Source{};
        std::array<bool, 2> Sides{};
        uint8_t HeldDisplay{}; // Display primvars of the gprims that bind it
        std::array<std::optional<state::Entity>, 2> Loaded;
    };
    std::map<std::string, MaterialPrim> Materials{};
    std::map<std::string, std::string> PreviewSources{};
    const std::string &MaterialPath(const std::string &path) const {
        const auto ref = PreviewSources.find(path);
        return ref == PreviewSources.end() ? path : ref->second;
    }
    std::map<decltype(MaterialSlot{}.DisplayKey()), state::Entity> DisplayMaterials{};
    std::vector<std::pair<state::Entity, AnimationChannel>> Channels{};

    // Build materials for each bound side.
    void LoadMaterials() {
        // Respect recorded material order and unbound sides.
        // Build remaining materials in first-binding order because prototype paths vary across stage opens.
        std::vector<decltype(Materials)::value_type *> ordered;
        const auto find = [&](const std::string &path) -> MaterialPrim * {
            if (path.empty()) return nullptr;
            auto [entry, added] = Materials.try_emplace(path);
            auto &value = entry->second;
            if (added && (value.Handle = PrimAt(S, path))) {
                ordered.push_back(&*entry);
                value.Source.Value = path;
                if (path.starts_with("/__Prototype")) {
                    for (const auto &prototype : In.Prototypes) {
                        if (prototype.InstancePath.empty() || !path.starts_with(prototype.Path + "/")) continue;
                        value.Source = {prototype.InstancePath + path.substr(prototype.Path.size()), PrototypeMaterialHash(*value.Handle, prototype.Path)};
                        break;
                    }
                }
            }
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
        const auto note = [&](const std::string &path, const MaterialSlot &slot) {
            if (listed && !path.empty() && !Materials.contains(path) && !PreviewSources.contains(path)) {
                const auto source = GeometrySource(S, path);
                if (!source.empty() && Materials.contains(source) && SharesMaterialX(S, path, source)) PreviewSources.emplace(path, source);
            }
            auto *material = find(MaterialPath(path));
            if (material) {
                material->Sides[slot.DoubleSided] = true;
                material->HeldDisplay |= slot.HeldDisplay;
            }
            return material != nullptr;
        };
        const auto note_slot = [&](const MaterialSlot &slot) {
            for (const auto &path : slot.Opinions) {
                if (path) note(*path, slot);
            }
        };
        for (const auto &[_, opinions] : In.Bindings)
            for (const auto &op : opinions)
                if (!op.Material.empty()) note(op.Material, MaterialSlot{});
        for (const auto &mesh : In.Meshes)
            for (const auto &slot : mesh.Slots) note_slot(slot);

        // Bindings of existing variant Material prims.
        std::vector<std::pair<const MaterialSlot *, const std::string *>> variants;
        for (const auto &node : In.Nodes) {
            if (const auto *shape = std::get_if<Shape>(&node.Content)) note_slot(shape->Slot);
            if (!std::holds_alternative<uint32_t>(node.Content) || node.SharedSlots.empty()) continue;
            for (const auto &slot : MaterialSlotsOf(In, node)) note_slot(slot);
        }
        const auto note_bindings = [&](const auto &bindings) {
            for (const auto &binding : bindings) {
                if (!binding.Material || binding.Material->empty()) continue;
                const auto &slot = MaterialSlotsOf(In, In.Nodes[binding.Node])[binding.Slot];
                if (note(*binding.Material, slot)) variants.emplace_back(&slot, &*binding.Material);
            }
        };
        for (const auto &set : In.Variants) {
            note_bindings(set.Base);
            for (const auto &[_, bindings] : set.Variants) note_bindings(bindings);
        }
        if (Splice) {
            const auto records = GetMaterials(R);
            std::map<std::pair<std::string, uint64_t>, MaterialPrim *> sources;
            for (auto *entry : ordered) {
                auto &material = entry->second;
                sources.emplace(std::pair{material.Source.Value, material.Source.PrototypeMaterialHash}, &material);
            }
            for (const auto [e, material, path, file] : R.view<const Material, const PrimPath, const ::Path>().each()) {
                if (file.Value != File) continue;
                const auto found = sources.find({path.Value, path.PrototypeMaterialHash});
                if (found == sources.end()) continue;
                const bool double_sided = records[material.Index].DoubleSided != 0u;
                if (auto &loaded = found->second->Loaded[double_sided]; found->second->Sides[double_sided] && !loaded) loaded = e;
            }
        }
        const auto builds = [](const MaterialPrim &material, bool double_sided) { return material.Sides[double_sided] && !material.Loaded[double_sided]; };
        graph::ReadNetworks(Context, ordered | std::views::filter([&](const auto *entry) { return builds(entry->second, false) || builds(entry->second, true); }) | std::views::transform([](const auto *entry) { return *entry->second.Handle; }) | std::ranges::to<std::vector>());
        for (auto *entry : ordered) {
            auto &[path, material] = *entry;
            for (const bool double_sided : {false, true}) {
                if (!builds(material, double_sided)) continue;
                auto imported = graph::ImportMaterial(R, *material.Handle, Context, material.HeldDisplay, !double_sided && builds(material, true));
                if (!imported) {
                    action::Warn(R, std::format("{}, so the gprims that bind it take their display color", imported.error()));
                    break;
                }
                if (!double_sided) action::object::Apply(R, action::object::Action{action::object::UpdateMaterial<uint32_t>{imported->Material, uint16_t(offsetof(PBRMaterial, DoubleSided)), 0u}});
                Channels.append_range(imported->Channels | std::views::as_rvalue);
                if (!material.Source.Value.starts_with("/__Prototype")) {
                    R.emplace<PrimPath>(imported->Material, material.Source);
                    R.emplace<::Path>(imported->Material, File);
                }
                material.Loaded[double_sided] = imported->Material;
            }
        }
        // Existing variant Material prims that fail to build take their display fallback before other placements.
        for (const auto &[slot, path] : variants) MaterialOf(*slot, *path);
    }

    // The coefficients of an unbound volume are per unit of the stage, and a material's are per metre.
    state::Entity StageUnitVolume(bool emission) {
        const auto name = emission ? "emissive volume" : "volume";
        if (Splice) {
            for (const auto [e, material] : R.view<const Material>(state::Exclude<PrimPath>).each())
                if (material.Name == name && R.all_of<graph::MaterialGraph>(e)) return e;
        }
        const auto entity = AddMaterial(R, GetMaterials(R)[0], name);
        action::nodes::Apply(R, action::nodes::Action{action::nodes::AddMaterialVolume{entity}});
        const auto volume = graph::InputOf(R, graph::SurfaceNodeOf(R, entity), graph::detail::VolumeSocket).FromNode;
        const auto set = [&](std::string input, mx::Type type, std::initializer_list<float> values) {
            auto words = values | std::views::transform([](float v) { return std::bit_cast<uint32_t>(v); }) | std::ranges::to<std::vector>();
            action::nodes::Apply(R, action::nodes::Action{action::nodes::SetOpInput{volume, std::move(input), std::make_unique<action::nodes::OpInputValue>(action::nodes::OpLiteral{type, std::move(words)})}});
        };
        const auto scale = 1.f / Context.MetersPerUnit;
        set("density", mx::Type::Float, {scale});
        set("color", mx::Type::Color3, {.18f, .18f, .18f});
        if (emission) {
            set("emission", mx::Type::Float, {scale});
            action::nodes::Apply(R, action::nodes::Action{action::nodes::SetOpInput{volume, "emission_field", std::make_unique<action::nodes::OpInputValue>(std::string{"emission"})}});
        }
        R.Resources.get<RenderChanges>().Materials.emplace(entity);
        return entity;
    }

    state::Entity MaterialOf(const MaterialSlot &slot, const std::string &path) {
        if (!path.empty()) {
            if (const auto found = Materials.find(MaterialPath(path)); found != Materials.end()) {
                if (const auto &material = found->second.Loaded[slot.DoubleSided]) return *material;
            }
        }
        const auto &c = slot.DisplayColor;
        const auto key = slot.DisplayKey(path.empty());
        if (const auto found = DisplayMaterials.find(key); found != DisplayMaterials.end()) return found->second;
        if (slot.Volume && Context.MetersPerUnit != 1.f) return DisplayMaterials.emplace(key, StageUnitVolume(slot.Emission)).first->second;
        const auto records = GetMaterials(R);
        const auto held = slot.HeldDisplay | slot.InstanceReads;
        // Preview unbound faces with the USD display primvars.
        auto record = records[0];
        record.BaseColorFactor = c;
        record.MetallicFactor = 0;
        record.RoughnessFactor = .5f;
        record.DoubleSided = slot.DoubleSided;
        record.AlphaMode = c.w < 1.f || slot.Translucent || (slot.InstanceReads & DisplayOpacityBit) ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
        record.MeshColor = !(held & DisplayColorBit);
        record.MeshOpacity = !(held & DisplayOpacityBit);
        record.DisplayFallback = path.empty();
        auto entity = state::Null;
        if (Splice && !slot.InstanceReads) {
            for (const auto [e, material] : R.view<const Material>(state::Exclude<PrimPath, graph::MaterialGraph>).each()) {
                if (entity == state::Null && std::memcmp(&records[material.Index], &record, sizeof record) == 0) entity = e;
            }
        }
        if (entity == state::Null) {
            entity = AddMaterial(R, record, "displayColor");
            if (slot.InstanceReads) {
                action::nodes::Apply(R, action::nodes::Action{action::nodes::AddMaterialGraph{entity}});
                const auto surface = graph::SurfaceNodeOf(R, entity);
                if (slot.InstanceReads & DisplayColorBit) LinkAttribute(entity, surface, "base_color", ColorName, mx::Type::Color3, {std::bit_cast<uint32_t>(c.x), std::bit_cast<uint32_t>(c.y), std::bit_cast<uint32_t>(c.z)});
                if (slot.InstanceReads & DisplayOpacityBit) LinkAttribute(entity, surface, "alpha", OpacityName, mx::Type::Float, {std::bit_cast<uint32_t>(c.w)});
                // These generated attribute reads still represent an unbound face.
                R.Resources.get<MaterialRecords>().GetMutableSpan<PBRMaterial>({R.get<const Material>(entity).Index, 1}).front().DisplayFallback = record.DisplayFallback;
            }
            R.Resources.get<RenderChanges>().Materials.emplace(entity);
        }
        return DisplayMaterials.emplace(key, entity).first->second;
    }

    state::Entity BindingMaterial(const MaterialSlot &slot, MaterialPurpose purpose, const std::string &path) {
        if (path.empty() && purpose != MaterialPurpose::All) return state::Null;
        return MaterialOf(slot, path);
    }

    state::Entity AppendNode(state::Entity mesh_entity, uint16_t kind) {
        const auto from = R.get<const graph::GeometryGraph>(mesh_entity).DisplayNode;
        action::nodes::Apply(R, action::nodes::Action{action::nodes::AddNode{mesh_entity, action::nodes::KindNode{kind}}});
        const auto node = graph::NodesOf(R, mesh_entity).back();
        action::nodes::Apply(R, action::nodes::Action{action::nodes::Link{mesh_entity, from, graph::InputCountOf(R, from), node, 0u}});
        action::nodes::Apply(R, action::nodes::Action{action::nodes::SetDisplay{mesh_entity, node}});
        return node;
    }
    state::Entity AddOp(state::Entity owner, std::string name, std::string input, mx::Type type, std::vector<uint32_t> words) {
        action::nodes::Apply(R, action::nodes::Action{action::nodes::AddNode{owner, action::nodes::OpNode{std::move(name)}}});
        const auto op = graph::NodesOf(R, owner).back();
        action::nodes::Apply(R, action::nodes::Action{action::nodes::SetOpInput{op, std::move(input), std::make_unique<action::nodes::OpInputValue>(action::nodes::OpLiteral{type, std::move(words)})}});
        return op;
    }
    void LinkAttribute(state::Entity mesh_entity, state::Entity to, std::string_view input, std::string_view attribute, mx::Type type, std::vector<uint32_t> fallback) {
        const auto op = AddOp(mesh_entity, "geompropvalue", "default", type, std::move(fallback));
        action::nodes::Apply(R, action::nodes::Action{action::nodes::SetOpInput{op, "geomprop", std::make_unique<action::nodes::OpInputValue>(std::string{attribute})}});
        const auto sockets = graph::SocketsOf(R, to);
        const auto socket = uint16_t(std::ranges::find_if(sockets, [&](const graph::Socket &s) { return s.Name && std::string_view{s.Name} == input; }) - sockets.begin());
        action::nodes::Apply(R, action::nodes::Action{action::nodes::Link{mesh_entity, op, graph::InputCountOf(R, op), to, socket}});
    }
};

const std::string &SitePath(const SceneNode &node) {
    return node.GprimPath.empty() ? node.Path : node.GprimPath;
}

std::span<const std::string> Subsets(const Scene &scene, const SceneNode &node) {
    const auto *mesh = std::get_if<uint32_t>(&node.Content);
    return mesh ? std::span<const std::string>{scene.Meshes[*mesh].SubsetNames} : std::span<const std::string>{};
}

// A resolved collection winner cannot become the mesh's permanent fallback.
// Keep competing opinions on their original owners, including local direct opinions that currently lose.
void PrepareSiteBindings(const Stage &stage, Scene &scene) {
    if (scene.Bindings.empty()) return;
    const auto read = [&](const std::string &path) {
        if (const auto it = scene.Bindings.find(path); it != scene.Bindings.end()) return &it->second;
        if (auto prim = PrimAt(stage, path)) {
            auto direct = SiteBindingsOf(*prim);
            if (!direct.empty()) return &scene.Bindings.emplace(path, std::move(direct)).first->second;
        }
        return static_cast<std::vector<SiteBinding> *>(nullptr);
    };
    std::vector<bool> scoped(scene.Nodes.size());
    std::set<uint32_t> ancestors;
    for (uint32_t i = 0; i < scene.Nodes.size(); ++i) {
        auto &node = scene.Nodes[i];
        const auto &path = SitePath(node);
        const auto subsets = Subsets(scene, node);
        if (scene.Bindings.contains(path) || std::ranges::any_of(subsets, [&](const auto &name) { return scene.Bindings.contains(path + "/" + name); })) {
            for (auto parent = node.Parent; parent != NoIndex; parent = scene.Nodes[parent].Parent)
                if (!ancestors.insert(parent).second) break;
        } else if (node.Parent == NoIndex || !scoped[node.Parent]) continue;
        scoped[i] = true;
        const auto *site = read(path);
        auto slots = MaterialSlotsOf<MaterialSlot>(scene, node);
        for (size_t s = 0; s < slots.size(); ++s) {
            auto &base = slots[s].Opinions;
            base = {};
            const auto *opinions = s ? read(path + "/" + subsets[s - 1]) : site;
            if (opinions)
                for (const auto &binding : *opinions)
                    if (binding.Collection.empty() && binding.Purpose == MaterialPurpose::All) base[0] = binding.Material;
        }
    }
    for (auto i : ancestors) read(scene.Nodes[i].Path);
}

struct RetainedCollections {
    std::map<std::string, CollectionKey, std::less<>> Keys;
    std::map<std::string, Collection> Rules;
};

auto ImportCollections(state::Registry &r, const Scene &scene, std::span<const state::Entity> objects, std::span<const state::Entity> filters, RetainedCollections *retained) {
    auto keys = retained ? std::move(retained->Keys) : decltype(retained->Keys){};
    if (scene.Collections.empty()) return keys;
    std::map<std::string, uint32_t, std::less<>> indices;
    for (uint32_t n = 0; n < objects.size(); ++n) {
        if (objects[n] == state::Null) continue;
        const auto &node = scene.Nodes[n];
        indices.emplace(node.Path, n);
        if (!node.GprimPath.empty()) indices.emplace(node.GprimPath, n);
        for (const auto &name : Subsets(scene, node)) indices.emplace(SitePath(node) + "/" + name, n);
    }
    // Allocate all named identities before following any reference, including forward references.
    for (auto id : filters) {
        const auto &filter = r.get<const CollisionFilter>(id);
        if (!filter.GroupPath.empty()) keys.emplace(filter.GroupPath + ".collection:colliders", CollectionKey{id, CollectionRole::Colliders});
    }
    for (const auto [id, pass, out] : r.view<const PassCollections, const OutputDefinition>().each())
        for (auto role : PassRoles) keys.insert_or_assign(CollectionPath(r, {id, role}), CollectionKey{id, role});
    // Allocate a stable identity even for a definition first seen through another variant.
    const auto define = [&](const std::string &path) {
        const auto site = path.substr(0, path.find('.'));
        const auto it = indices.find(site);
        const auto owner = it == indices.end() ? state::Null : objects[it->second];
        const auto suffix = owner == state::Null ? site : site.substr(scene.Nodes[it->second].Path.size());
        const auto name = CollectionName(path);
        auto [entry, added] = keys.try_emplace(path);
        auto &key = entry->second;
        if (added && owner != state::Null && r.all_of<SceneLight>(owner)) key = {owner, LightLinkRole(name)};
        if (key.Role != CollectionRole::Named) return key;
        if (added) {
            key.Owner = r.create();
            SceneCollection set{.Owner = owner, .Site = suffix, .Name = std::string{name}, .Dormant = true};
            if (auto it = scene.Collections.find(path); it != scene.Collections.end()) set.DisplayName = it->second.DisplayName;
            r.emplace<SceneCollection>(key.Owner, std::move(set));
        } else if (owner != state::Null && r.get<const SceneCollection>(key.Owner).Dormant)
            r.patch<SceneCollection>(key.Owner, [&](auto &set) { set.Owner = owner; set.Site = suffix; });
        return key;
    };
    for (const auto &path : scene.Collections | std::views::keys) define(path);
    std::optional<std::map<std::string, state::Entity, std::less<>>> external;
    const auto target = [&](const std::string &path) -> CollectionTarget {
        std::vector<state::Entity> route;
        std::string current = path;
        const auto name = CollectionName(path);
        const bool collection = !name.empty() && ValidCollectionName(name);
        while (route.size() <= scene.Prototypes.size()) {
            if (const auto it = keys.find(current); it != keys.end()) return {std::move(route), it->second};
            const auto prim = std::string_view(current).substr(0, current.find('.'));
            if (const auto it = indices.find(prim); it != indices.end()) {
                if (collection) return {std::move(route), define(current)};
                const auto &node = scene.Nodes[it->second];
                route.push_back(objects[it->second]);
                return {std::move(route), {}, current.substr(prim == node.Path ? prim.size() : SitePath(node).size())};
            }
            // Translate the innermost represented instance to its prototype, then look up the remaining path there.
            const auto depth = route.size();
            for (auto end = prim.rfind('/'); end != 0 && end != prim.npos; end = prim.rfind('/', end - 1)) {
                const auto at = indices.find(prim.substr(0, end));
                if (at == indices.end()) continue;
                const auto *instance = std::get_if<Instance>(&scene.Nodes[at->second].Content);
                if (!instance || instance->Prototype == NoIndex) continue;
                route.push_back(objects[at->second]);
                current.replace(0, end, scene.Prototypes[instance->Prototype].Path);
                break;
            }
            if (route.size() == depth) break;
        }
        // A subtree can still target the surrounding scene.
        if (retained) {
            if (!external) {
                external.emplace();
                const auto active = FrameScene(r);
                for (auto e : r.view<const ObjectKind>(state::Documents, state::Exclude<SubElementOf>))
                    if (InScene(r, e, active)) external->emplace(PrimPathOf(r, e), e);
            }
            const auto prim = std::string_view(path).substr(0, path.find('.'));
            if (const auto it = external->find(prim); it != external->end()) {
                if (LightLinkRole(name) != CollectionRole::Named && r.all_of<SceneLight>(it->second)) return {.Set = {it->second, LightLinkRole(name)}};
                return {{it->second}, {}, path.substr(prim.size())};
            }
        }
        return collection ? CollectionTarget{.Set = define(path)} : CollectionTarget{.Path = path};
    };
    for (const auto &[path, fields] : scene.Collections) {
        const auto key = keys.at(path);
        if (retained && retained->Rules.contains(path)) StoreCollection(r, key, std::move(retained->Rules.at(path)));
        else StoreCollection(r, key, fields.Transform(target));
    }
    return keys;
}
} // namespace

static std::string ObjectPath(const state::Registry &r, state::Entity object, const std::string &prefix = {}, bool rebase = false) {
    const auto *path = r.try_get<const PrimPath>(object);
    if (path && path->Value.starts_with('/')) return rebase ? prefix + path->Value.substr(path->Value.rfind('/')) : path->Value;
    const auto name = PrimName(path ? path->Value.substr(path->Value.rfind('/') + 1u) : GetName(r, object));
    if (!prefix.empty()) return prefix + "/" + name;
    const auto parent = ParentOrNull(r, object);
    return parent == state::Null ? "/" + name : ObjectPath(r, parent) + "/" + name;
}
std::string PrimPathOf(const state::Registry &r, state::Entity object) { return ObjectPath(r, object); }

static auto PlacedPaths(const state::Registry &r, state::Entity root, const std::string &clipRoot = {}) {
    std::map<std::string, state::Entity> placed;
    const auto collect = [&](this const auto &self, state::Entity e, const std::string &path) -> void {
        placed.emplace(path, e);
        for (auto child : ::Children{&r, e})
            if (!r.any_of<SubElementOf>(child)) self(child, ObjectPath(r, child, path, !clipRoot.empty()));
    };
    collect(root, clipRoot.empty() ? PrimPathOf(r, root) : clipRoot);
    return placed;
}

std::pair<std::map<std::string, state::Entity>, std::vector<state::Entity>> MatchObjects(const state::Registry &r, const Scene &scene, state::Entity root, const std::string &clipRoot) {
    auto placed = PlacedPaths(r, root, clipRoot);
    std::vector<state::Entity> objects(scene.Nodes.size(), state::Null);
    for (auto [object, node] : std::views::zip(objects, scene.Nodes))
        if (!node.Dropped && node.Prototype == NoIndex)
            if (auto at = placed.find(node.Path); at != placed.end()) object = at->second;
    return {std::move(placed), std::move(objects)};
}

std::vector<ObjectVariantSet> ObjectVariantSets(const state::Registry &r, state::Entity owner) {
    std::vector<ObjectVariantSet> sets;
    const auto append = [&](const auto &data, VariantKind kind) {
        if (!data || data->Sets.empty()) return;
        const auto path = PrimPathOf(r, owner);
        for (const auto &set : data->Sets) sets.push_back({owner, "", path, set.Name, set.Selection, set.Variants | std::views::keys | std::ranges::to<std::vector>(), kind});
    };
    append(r.try_get<const ::Instance>(owner), VariantKind::Subgraph);
    append(r.try_get<const ObjectMaterialVariants>(owner), VariantKind::Material);
    if (const auto *kept = r.try_get<const KeptPrims>(owner); kept && r.all_of<::Path>(owner)) {
        const auto path = PrimPathOf(r, owner);
        for (const auto &[prim, held] : kept->Prims) {
            const auto instance = r.all_of<::Instance>(owner) && prim.starts_with(path + "/") ? path : std::string{};
            for (const auto &[name, set] : held.VariantSets) sets.push_back({owner, prim, prim, name, set.Selection, set.Variants | std::views::keys | std::ranges::to<std::vector>(), VariantKind::Composed, set.Source(set.Selection), instance});
        }
    }
    return sets;
}

std::vector<ObjectVariantSet> ObjectVariantSets(const state::Registry &r) {
    std::vector<state::Entity> owners;
    for (const auto [e, instance] : r.view<const ::Instance>().each())
        if (!instance.Sets.empty()) owners.push_back(e);
    for (const auto [e, materials] : r.view<const ObjectMaterialVariants>().each())
        if (!materials.Sets.empty()) owners.push_back(e);
    std::set<state::Entity> inactive;
    for (const auto [e, _, saved] : r.view<const ::Path, const KeptPrims>().each()) {
        if (std::ranges::any_of(saved.Prims, [](const auto &p) { return !p.second.VariantSets.empty(); })) owners.push_back(e);
        saved.ForEachBranch([&](const auto &, const VariantBranch &branch) {
            for (const auto &[at, graph] : branch.Subgraphs)
                if (r.valid(graph)) inactive.insert_range(SubgraphObjects(r, graph));
        });
    }
    SortUnique(owners);
    std::vector<ObjectVariantSet> sets;
    for (const auto e : owners)
        if (!inactive.contains(e)) sets.append_range(ObjectVariantSets(r, e));
    return sets;
}

std::vector<VariantChoice> SourceSelections(const state::Registry &r, std::span<const ObjectVariantSet> sets, const ObjectVariantSet &target) {
    const auto &file = r.get<const ::Path>(target.Owner).Value;
    std::vector<VariantChoice> choices;
    for (const auto &set : sets) {
        if (&set == &target) continue;
        const auto *source = r.try_get<const ::Path>(set.Owner);
        if (source && source->Value == file) choices.push_back({set.PrimPath, set.Name, set.Prim.empty() ? set.Selection : set.SourceSelection, set.Instance});
    }
    choices.push_back({target.Prim, target.Name, "", target.Instance});
    return choices;
}

namespace {

std::optional<std::string> HeldName(const Stage &stage, std::string_view name) {
    const auto prim = DefaultPrim(stage);
    return prim ? Get<std::string>(*prim, name) : std::nullopt;
}

// Replacement context for a subtree import.
struct Splice {
    state::Entity Parent;
    state::Entity Existing{state::Null};
    RetainedCollections Collections;
    std::map<std::string, OutputDefinition> Outputs;
    uint32_t Root{NoIndex};
    std::vector<state::Entity> Scenes;
    std::map<uint32_t, state::Entity> Meshes, Shapes;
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
std::pair<std::vector<state::Entity>, state::Entity> Import(state::Registry &r, const Stage &stage, Scene &scene, const std::filesystem::path &path, Splice *splice, std::span<const VariantChoice> choices = {}) {
    for (auto &problem : scene.Problems) action::Warn(r, std::move(problem));

    PrepareSiteBindings(stage, scene);
    // Use the source placement's binding with its variant set cleared.
    for (const auto &set : scene.Variants) {
        for (const auto &binding : set.Base) {
            if (binding.Purpose != MaterialPurpose::All || binding.Material) continue;
            if (auto *slot = SourceSlot(scene, binding); slot && !AllMaterialPath(*slot).empty()) slot->Opinions[0].reset();
        }
    }

    std::vector<state::Entity> subgraphs(scene.Prototypes.size(), state::Null);
    std::vector<std::vector<uint32_t>> prototype_nodes(scene.Prototypes.size());
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (const auto p = scene.Nodes[n].Prototype; p != NoIndex) prototype_nodes[p].push_back(n);
    }
    // Visit each dependency once. A splice only needs reachable prototypes that are not already placed.
    const auto dependencies = [](const SceneNode &node, auto &&visit) {
        if (const auto *instance = std::get_if<Instance>(&node.Content)) {
            if (instance->Sets.empty()) visit(instance->Prototype);
            for (const auto &set : instance->Sets)
                for (const auto &[_, branch] : set.Variants) visit(branch);
        } else if (const auto *instancer = std::get_if<PointInstancer>(&node.Content)) {
            for (const auto &points : instancer->Points) visit(points.Prototype);
        }
    };
    std::vector<uint32_t> prototype_order;
    std::vector<bool> ordered(scene.Prototypes.size(), false);
    const auto order = [&](this auto &&self, uint32_t p) -> void {
        if (ordered[p]) return;
        ordered[p] = true;
        if (splice) {
            if (const auto found = splice->Prototypes.find(scene.Prototypes[p].Path); found != splice->Prototypes.end()) {
                subgraphs[p] = found->second;
                return;
            }
        }
        for (const auto n : prototype_nodes[p]) dependencies(scene.Nodes[n], self);
        prototype_order.push_back(p);
    };
    if (splice) {
        for (const auto &node : scene.Nodes)
            if (node.Prototype == NoIndex && !node.Dropped) dependencies(node, order);
    } else {
        for (uint32_t p = 0; p < scene.Prototypes.size(); ++p) order(p);
    }

    // Union the display channels supplied by all placements, then propagate them through nested prototypes.
    std::vector<uint8_t> display(scene.Prototypes.size());
    for (const auto &node : scene.Nodes) {
        const auto *instancer = std::get_if<PointInstancer>(&node.Content);
        if (!instancer) continue;
        uint8_t reads = 0;
        for (const auto &a : instancer->Attributes) {
            if (a.Type == AttributeType::Vec3 && a.Name == AttributeNameOf(ColorName)) reads |= DisplayColorBit;
            if (a.Type == AttributeType::Float && a.Name == AttributeNameOf(OpacityName)) reads |= DisplayOpacityBit;
        }
        for (const auto &part : instancer->Points) display[part.Prototype] |= reads;
    }
    for (auto p : prototype_order | std::views::reverse) {
        for (auto n : prototype_nodes[p]) {
            auto &node = scene.Nodes[n];
            dependencies(node, [&](auto child) { display[child] |= display[p]; });
            for (auto &slot : MaterialSlotsOf<MaterialSlot>(scene, node)) slot.InstanceReads &= display[p];
        }
    }

    Loader loader{.R = r, .S = stage, .In = scene, .File = path, .Splice = splice != nullptr};
    loader.LoadMaterials();

    // Batch gprims before instancer points grouped by prototype.
    std::vector<MeshSource> sources;
    std::vector<uint32_t> mesh_of_source;
    for (uint32_t m = 0; m < scene.Meshes.size(); ++m) {
        auto &mesh = scene.Meshes[m];
        if ((mesh.Kind == MeshKind::Polygons && mesh.Data.Positions.empty() && mesh.Samples.Times.empty()) || (splice && splice->Meshes.contains(m))) continue;
        auto records = mesh.Slots | std::views::transform([&](const auto &slot) { return MaterialIndexOf(r, loader.MaterialOf(slot, AllMaterialPath(slot))); }) | std::ranges::to<std::vector>();
        auto source = TakeMeshSource(mesh);
        source.Primitives.MaterialIndices = std::move(records);
        AttachDeform(scene, m, source);
        std::vector<std::string> problems;
        source.Grids = graph::ReadFields(r, mesh.Fields, problems);
        for (auto &problem : problems) action::Warn(r, std::format("The volume {} leaves out {}", mesh.Path, problem));
        sources.push_back(std::move(source));
        mesh_of_source.push_back(m);
    }
    struct InstancerPart {
        uint32_t Node, Points;
        state::Entity Mesh;
    };
    std::vector<InstancerPart> instancer_parts;
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        auto *instancer = std::get_if<PointInstancer>(&scene.Nodes[n].Content);
        if (!instancer) continue;
        for (uint32_t p = 0; p < instancer->Points.size(); ++p) {
            sources.push_back(InstanceSource(*instancer, instancer->Points[p]));
            instancer_parts.push_back({n, p});
        }
    }
    auto created = CreateMeshes(r, sources);
    graph::DrawLevelSets(r, created | std::views::transform([](auto &mesh) { return &mesh.StoreId; }) | std::ranges::to<std::vector>());
    std::vector<state::Entity> mesh_entities(scene.Meshes.size(), state::Null);
    if (splice)
        for (const auto &[index, mesh] : splice->Meshes) mesh_entities[index] = mesh;
    std::map<uint32_t, state::Entity> controllers;
    std::map<std::string, store::Hash128> revision;
    const auto add_source = [&](uint32_t i) {
        const bool instancing = i >= mesh_of_source.size();
        const auto part = instancing ? instancer_parts[i - mesh_of_source.size()] : InstancerPart{};
        const auto *instancer = instancing ? &std::get<PointInstancer>(scene.Nodes[part.Node].Content) : nullptr;
        const auto *mesh = instancer ? nullptr : &scene.Meshes[mesh_of_source[i]];
        const auto &samples = instancer ? instancer->Samples : mesh->Samples;
        if (samples.Prim.empty()) return AddMeshData(r, created[i].StoreId);
        const auto node = graph::CreateNode(r, graph::KindOf<graph::GeometryCache>);
        const auto e = r.create();
        graph::RootGraph(r, e, node, graph::KindOf<graph::GeometryCache>);
        r.emplace<EvaluatedMesh>(e, created[i].StoreId, std::vector{node});
        if (revision.empty()) revision = graph::CacheRevision(r, stage, scene);
        graph::CacheLink link{.File = project::AssetReference(r, path).string(), .Prim = samples.Prim, .Choices = {choices.begin(), choices.end()}, .Revision = revision};
        if (instancer) {
            if (samples.Times.empty()) r.patch<graph::GeometryCache>(node, [](auto &p) { p.Speed = 0; });
            link.Slot = instancer->Points[part.Points].Slot;
            link.PrototypePath = scene.Prototypes[instancer->Points[part.Points].Prototype].Path;
            const auto [it, first] = controllers.try_emplace(part.Node, node);
            if (!first) link.Controller = it->second;
        }
        link.Refresh({samples.Prim, samples, mesh, instancer}, scene.Animation.Time);
        r.emplace<graph::CacheLink>(node, std::move(link));
        return e;
    };
    for (uint32_t i = 0; i < created.size(); ++i) {
        const auto e = add_source(i);
        if (!created[i].AuthoredCornerNormals.empty() || sources[i].Attrs.Shading) r.emplace<AuthoredCornerNormals>(e, std::move(created[i].AuthoredCornerNormals), std::move(created[i].HeldCornerNormals));
        if (i >= mesh_of_source.size()) {
            instancer_parts[i - mesh_of_source.size()].Mesh = e;
            continue;
        }
        const auto m = mesh_of_source[i];
        mesh_entities[m] = e;
        if (const auto &names = scene.Meshes[m].SubsetNames; !names.empty()) {
            auto &paths = r.get_or_emplace<MaterialSubsets>(e).Paths;
            paths.resize(names.size());
            for (size_t slot = 0; slot < names.size(); ++slot) paths[slot] = "/" + names[slot];
        }
        if (const auto &subdivision = scene.Meshes[m].Subdivision) {
            const auto node = loader.AppendNode(e, graph::KindOf<graph::SubdivisionSurface>);
            const auto &rules = subdivision->Rules;
            r.replace<graph::SubdivisionSurface>(node, graph::SubdivisionSurface{.Levels = subdivision->Levels, .RenderLevels = subdivision->RenderLevels, .Limit = subdivision->Limit, .EditCage = subdivision->EditCage, .CacheRules = subdivision->AnimatedRules, .Scheme = rules.Scheme, .Boundary = rules.Boundary, .FaceVarying = rules.FaceVarying, .Triangles = rules.Triangles});
        }
    }

    // Build nested prototype subgraphs before their instances.
    ReserveEntityNames(r, scene.Nodes.size());
    std::vector<state::Entity> objects(scene.Nodes.size(), state::Null);
    state::Entity first_camera = state::Null;
    std::map<std::string, std::pair<state::Entity, uint32_t>> shape_sources;
    std::map<std::string_view, state::Entity> cameras;
    const auto create = [&](uint32_t n) {
        auto &node = scene.Nodes[n];
        if (node.Dropped) return;
        if (splice && n == splice->Root) {
            const auto e = objects[n] = splice->Existing;
            r.replace<KeptPrims>(e, node.Kept);
            r.remove<SceneLight, LightLinks, LightAssets>(e);
            if (const auto *instance = std::get_if<Instance>(&node.Content))
                r.patch<::Instance>(e, [&](auto &held) { held.Primary().Subgraph = subgraphs[instance->Prototype]; });
            r.remove<TransformStack, StackPose, PosedLocal, UnkeyedPose, ResetTransform, AnimationClips, ValueClips>(e);
            r.emplace_or_replace<Transform>(e, node.Local.Base);
            return;
        }
        const ObjectCreateInfo info{.Name = node.Name, .Transform = node.Local.Base, .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false};
        const MeshObjectCreateInfo mesh_info{.Name = node.Name, .Transform = info.Transform, .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false};
        state::Entity e = state::Null;
        if (const auto *mesh = std::get_if<uint32_t>(&node.Content); mesh && mesh_entities[*mesh] != state::Null) {
            e = AddMeshObject(r, mesh_entities[*mesh], mesh_info);
        } else if (auto *shape = std::get_if<Shape>(&node.Content)) {
            if (splice && splice->Shapes.contains(n)) {
                e = AddMeshObject(r, splice->Shapes.at(n), mesh_info);
                if (!node.GeometrySource.empty()) shape_sources.try_emplace(node.GeometrySource, splice->Shapes.at(n), n);
            } else if (const auto source = shape_sources.find(node.GeometrySource); source != shape_sources.end()) {
                e = AddMeshObject(r, source->second.first, mesh_info);
            } else {
                const auto [mesh_entity, object] = AddMeshPrimitive(r, shape->Parameters, mesh_info);
                e = object;
                if (!shape->Tracks.empty()) {
                    const auto generator = graph::NodesOf(r, mesh_entity).front();
                    for (auto &channel : shape->Tracks) loader.Channels.emplace_back(generator, std::move(channel));
                }
                const auto &o = shape->Orientation;
                if (o[0] != vec3{1, 0, 0} || o[1] != vec3{0, 1, 0} || o[2] != vec3{0, 0, 1}) {
                    const auto node_entity = loader.AppendNode(mesh_entity, graph::KindOf<graph::TransformElements>);
                    const mat3 rotation{o[0], o[1], o[2]};
                    r.patch<graph::TransformElements>(node_entity, [&](auto &t) { t.Delta.R = Normalize(ToQuat(rotation)); });
                }
                if (!std::holds_alternative<primitive::Cube>(shape->Parameters) && !std::holds_alternative<primitive::Plane>(shape->Parameters)) {
                    const auto shade = loader.AppendNode(mesh_entity, graph::KindOf<graph::Shade>);
                    r.patch<graph::Shade>(shade, [](auto &s) { s.Mode = graph::ShadeMode::ByAngle; });
                }
                for (auto &a : shape->Attributes) {
                    const auto value = loader.AddOp(mesh_entity, "constant", "value", graph::ValueTypeOf(graph::DataTypeOf(a.Type)), std::move(a.Words));
                    const auto store = loader.AppendNode(mesh_entity, graph::KindOf<graph::StoreNamedAttribute>);
                    r.patch<graph::StoreNamedAttribute>(store, [&](auto &p) { p.Name = a.Name; });
                    action::nodes::Apply(r, action::nodes::Action{action::nodes::Link{mesh_entity, value, graph::InputCountOf(r, value), store, 1u}});
                }
                const auto material = loader.MaterialOf(shape->Slot, AllMaterialPath(shape->Slot));
                r.emplace_or_replace<MeshMaterialAssignment>(mesh_entity, 0u, material);
                if (!node.GeometrySource.empty()) shape_sources.emplace(node.GeometrySource, std::pair{mesh_entity, n});
            }
        } else if (auto *camera = std::get_if<SceneCamera>(&node.Content)) {
            e = AddCamera(r, info, camera->Optics);
            cameras.emplace(node.Path, e);
            if (camera->Planes) r.store<CameraPlanes>(e, std::move(*camera->Planes));
            if (first_camera == state::Null && node.Prototype == NoIndex) first_camera = e;
        } else if (const auto *light = scene.LightOf(node); light && light->Value.Type != LightType::Mesh) {
            e = AddLight(r, info, light->Value);
        } else if (const auto *instance = std::get_if<Instance>(&node.Content)) {
            ::Instance held;
            if (instance->Sets.empty()) held.Base.Subgraph = subgraphs[instance->Prototype];
            for (const auto &set : instance->Sets) {
                auto &entry = held.Sets.emplace_back(set.Name, set.Selection);
                for (const auto &[name, p] : set.Variants) entry.Variants.emplace(name, InstanceBranch{subgraphs[p]});
            }
            e = AddInstance(r, std::move(held), info);
        } else if (const auto *skeleton = std::get_if<Skeleton>(&node.Content)) {
            e = AddSkeleton(r, scene.Animation, skeleton->Index, info, std::string_view{node.Path}.substr(node.Path.rfind('/') + 1u));
        } else {
            e = AddEmpty(r, info);
        }
        objects[n] = e;
        if (node.Parent != NoIndex) {
            const auto bone = node.ParentJoint == NoIndex ? state::Null : JointBone(r, objects[node.Parent], node.ParentJoint);
            SetParent(r, e, bone == state::Null ? objects[node.Parent] : bone);
        }
        if (node.Kept.Prims.empty()) return;
        if (node.Prototype == NoIndex || scene.Prototypes[node.Prototype].InstancePath.empty()) {
            r.emplace<KeptPrims>(e, node.Kept);
            return;
        }
        // Retain native prototype paths relative to their unstable root.
        const auto prefix = scene.Prototypes[node.Prototype].Path + "/";
        KeptPrims kept;
        for (const auto &[path, prim] : node.Kept.Prims) {
            auto &relative = kept.Prims[path.starts_with(prefix) ? path.substr(prefix.size()) : path] = prim;
            relative.MakeTargetsRelative(prefix);
        }
        r.emplace<KeptPrims>(e, std::move(kept));
    };
    // Place the points before closing their owning subgraph so nested instances participate in the same block.
    const auto create_parts = [&](uint32_t n, std::vector<state::Entity> &items) {
        const auto *instancer = std::get_if<PointInstancer>(&scene.Nodes[n].Content);
        if (!instancer || objects[n] == state::Null) return;
        for (const auto &part : std::ranges::equal_range(instancer_parts, n, {}, &InstancerPart::Node)) {
            const auto &points = instancer->Points[part.Points];
            const auto mesh_entity = part.Mesh;
            const auto node = loader.AppendNode(mesh_entity, graph::KindOf<graph::InstanceOnPoints>);
            r.patch<graph::InstanceOnPoints>(node, [&](auto &instances) { instances.Subgraph = subgraphs[points.Prototype]; });
            loader.LinkAttribute(mesh_entity, node, "Rotation", RotationName, mx::Type::Vector4, {0u, 0u, 0u, std::bit_cast<uint32_t>(1.f)});
            loader.LinkAttribute(mesh_entity, node, "Scale", ScaleName, mx::Type::Vector3, {std::bit_cast<uint32_t>(1.f), std::bit_cast<uint32_t>(1.f), std::bit_cast<uint32_t>(1.f)});
            // Preserve both instancer and prototype prim names.
            const auto &path = scene.Nodes[n].Path;
            const auto object = AddMeshObject(r, mesh_entity, {.Name = std::format("{} {}", path.substr(path.rfind('/') + 1u), scene.Prototypes[points.Prototype].Name), .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false});
            SetParent(r, object, objects[n]);
            items.push_back(object);
        }
    };
    for (const auto p : prototype_order) {
        std::vector<state::Entity> items;
        for (const auto n : prototype_nodes[p]) {
            create(n);
            items.push_back(objects[n]);
            create_parts(n, items);
        }
        std::ranges::sort(items);
        subgraphs[p] = graph::CreateSubgraphOfItems(r, FrameScene(r), std::move(items), {}, scene.Prototypes[p].Name);
        UnplaceSubgraph(r, subgraphs[p]);
    }
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (scene.Nodes[n].Prototype == NoIndex) create(n);
    }
    for (uint32_t n = 0; splice && n < scene.Nodes.size(); ++n) {
        if (n == splice->Root) continue;
        const auto parent = scene.Nodes[n].Parent;
        if (objects[n] == state::Null || scene.Nodes[n].Prototype != NoIndex || (parent != NoIndex && !scene.Nodes[parent].Dropped)) continue;
        SetParent(r, objects[n], splice->Parent);
        if (splice->Parent == state::Null) r.replace<SceneMembership>(objects[n], splice->Scenes);
    }
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto *light = scene.LightOf(scene.Nodes[n]);
        const auto e = objects[n];
        if (!light || e == state::Null || (light->Value.Type == LightType::Mesh && r.get<const ObjectKind>(e).Value != ObjectType::Mesh)) continue;
        if (!r.all_of<SceneLight>(e)) r.store<SceneLight>(e, light->Value);
        if (light->Value.Type == LightType::Dome) r.get_or_emplace<PendingViewSetup>(state::Document).WorldOpacity = 1.f;
        if (!light->Images.empty() || !light->Profiles.empty()) {
            LightAssets assets;
            for (const auto &path : light->Images)
                assets.Images.emplace_back(graph::ImportImage(r, loader.Context, path, light->Image).Image, light->ColorSpace);
            for (const auto &path : light->Profiles) assets.Profiles.push_back(project::AssetReference(r, path).string());
            r.emplace<LightAssets>(e, std::move(assets));
        }
    }
    std::vector<state::Entity> instancer_objects;
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n)
        if (scene.Nodes[n].Prototype == NoIndex) create_parts(n, instancer_objects);
    SkinMeshes(r, scene, objects);
    // Save paths that differ from parent path plus object name, processing parents first.
    const auto native = [&](const SceneNode &node) { return node.Prototype != NoIndex && !scene.Prototypes[node.Prototype].InstancePath.empty(); };
    std::vector<std::pair<uint32_t, uint32_t>> depths;
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (objects[n] == state::Null || native(scene.Nodes[n])) continue;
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
        if (objects[n] == state::Null || !native(scene.Nodes[n])) continue;
        if (path.substr(path.rfind('/') + 1u) != PrimName(GetName(r, objects[n]))) r.emplace<PrimPath>(objects[n], path.substr(scene.Prototypes[scene.Nodes[n].Prototype].Path.size() + 1u));
    }
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto e = objects[n];
        if (e == state::Null) continue;
        if (const auto size = scene.Nodes[n].FogVoxelSize; size > 0) r.emplace_or_replace<FogVoxels>(e, size);
        if (const auto visible = scene.Nodes[n].Visible) r.store<Visibility>(e, Visibility{*visible});
        else if (splice && n == splice->Root) r.remove<Visibility>(e);
    }
    std::vector<state::Entity> filters;
    const auto frames = ImportPhysics(r, scene, objects, mesh_entities, filters);

    if (!splice) {
        const auto acting = FrameScene(r);
        auto loaded = objects;
        loaded.append_range(instancer_objects);
        loaded.append_range(frames);
        std::erase_if(loaded, [&](state::Entity e) { return e == state::Null || !InScene(r, e, acting); });
        SelectLoadedObjects(r, loaded);
    }
    ImportAudio(r, scene, objects, loader.Context);
    const auto active = MetadataToken(Root(stage), "renderSettingsPrimPath").value_or("");
    if (!scene.Outputs.empty() || (!splice && !active.empty())) {
        auto &outputs = r.get_or_emplace<RenderOutputs>(state::Document);
        std::map<std::string, state::Entity> sites;
        for (const auto [e, def] : r.view<const OutputDefinition>().each()) sites.emplace(def.Path, e);
        std::map<std::string, std::string> rename;
        for (const auto &[path, kept] : scene.Outputs) {
            auto site = path;
            if (!splice)
                for (unsigned n = 2; sites.contains(site) || (site != path && scene.Outputs.contains(site)); ++n)
                    site = path + "_" + std::to_string(n);
            if (!sites.contains(site)) sites.emplace(site, r.create());
            if (path != site) rename.emplace(path, site);
        }
        const auto remap = [&](std::string path) {
            const auto dot = path.find('.');
            if (auto it = rename.find(path.substr(0, dot)); it != rename.end()) path.replace(0, dot, it->second);
            return path;
        };
        if (!splice && outputs.Active.empty()) outputs.Active = remap(active);
        if (!rename.empty()) {
            decltype(scene.Collections) moved;
            for (auto &[path, value] : scene.Collections) moved.emplace(remap(path), std::move(value));
            scene.Collections = std::move(moved);
        }
        for (auto &[path, kept] : scene.Outputs) {
            const auto p = *PrimAt(stage, path);
            const auto site = remap(path);
            const auto e = sites.at(site);
            OutputDefinition out{.Path = site, .Kind = OutputKind(std::ranges::find(OutputTypes, kept.Type) - OutputTypes)};
            auto &properties = kept.Properties;
            const auto consume = [&](const char *key) {
                auto it = properties.find(key);
                if (it == properties.end()) return;
                auto &v = it->second;
                if (v.Metadata.empty() && (v.TypeName.empty() || v.Targets.empty())) properties.erase(it);
                else {
                    v.Default.reset();
                    v.Samples.clear();
                    if (v.TypeName.empty()) v.Targets.clear();
                }
            };
            const auto read = [&]<class T>(const char *key) -> std::optional<T> {
                auto a = AttributeOf(p, key);
                if (!a || !HasDefault(*a)) return {};
                auto value = Get<T>(*a);
                if (!value) out.Blocks.emplace_back(key, TypeName(*a));
                consume(key);
                return value;
            };
            const auto token = [&](const char *key) -> std::optional<std::string> {
                if (auto x = read.template operator()<Token>(key)) return x->Text;
                return {};
            };
            const auto targets = [&](const char *key) -> OutputDefinition::Relationship {
                auto rel = RelationshipOf(p, key);
                if (!rel || !HasTargets(*rel)) return {};
                auto paths = Targets(*rel);
                for (auto &t : paths) t = remap(std::move(t));
                consume(key);
                return paths;
            };
            if (auto key = out.LinkName()) out.Links = targets(key);
            if (out.Kind == OutputKind::Settings || out.Kind == OutputKind::Product) {
                auto &fields = out.Fields;
                fields.Resolution = read.template operator()<Int2>("resolution");
                fields.PixelAspect = read.template operator()<float>("pixelAspectRatio");
                if (auto window = read.template operator()<Float4>("dataWindowNDC")) fields.Window = vec4{(*window)[0], (*window)[1], (*window)[2], (*window)[3]};
                if (auto policy = token("aspectRatioConformPolicy"))
                    for (size_t k = 0; k < ConformNames.size(); ++k)
                        if (ConformNames[k] == *policy) fields.Policy = Conform(k);
                fields.DisableDof = read.template operator()<bool>("disableDepthOfField");
                auto motion = read.template operator()<bool>("disableMotionBlur");
                out.Instantaneous = read.template operator()<bool>("instantaneousShutter");
                if (motion) fields.Shutter = *motion ? ShutterMode::Current : ShutterMode::Camera;
                out.Camera = targets("camera");
                if (auto rel = RelationshipOf(p, "camera")) {
                    auto paths = ForwardedTargets(*rel);
                    if (paths.size() == 1) {
                        if (auto c = cameras.find(paths.front()); c != cameras.end()) fields.Camera = c->second;
                        else
                            for (auto camera : r.view<const CameraOptics>(state::Documents))
                                if (PrimPathOf(r, camera) == paths.front()) fields.Camera = camera;
                    }
                }
                if (out.Kind == OutputKind::Product) {
                    out.ProductType = token("productType");
                    out.ProductName = token("productName");
                    if (auto a = AttributeOf(p, "productName")) {
                        for (double time : TimeSamples(*a)) {
                            auto key = Get<Token>(*a, time);
                            out.Names.emplace_back(TimeOf(stage).Seconds(time), key ? std::optional{key->Text} : std::nullopt);
                        }
                        if (!out.Names.empty()) consume("productName");
                    }
                }
            } else if (out.Kind == OutputKind::Variable) {
                out.SourceName = read.template operator()<std::string>("sourceName");
                out.SourceType = token("sourceType");
                out.DataType = token("dataType");
            } else {
                out.Source = targets("renderSource");
                out.PassType = token("passType");
                if (auto file = read.template operator()<AssetPath>("fileName"))
                    out.File = file->Resolved.empty() ? file->Authored : project::AssetReference(r, file->Resolved).string();
                if (auto a = AttributeOf(p, "command"); a && HasDefault(*a)) {
                    out.Command = GetArray<std::string>(*a);
                    if (!out.Command) out.Blocks.emplace_back("command", "string[]");
                    consume("command");
                }
                r.emplace_or_replace<PassCollections>(e);
            }
            if (splice)
                if (auto old = splice->Outputs.extract(site)) {
                    auto &edited = old.mapped();
                    if (edited.Camera == out.Camera && !r.valid(edited.Fields.Camera)) edited.Fields.Camera = out.Fields.Camera;
                    out = std::move(edited);
                }
            if (out.Kind != OutputKind::Pass) r.remove<PassCollections>(e);
            r.emplace_or_replace<OutputDefinition>(e, std::move(out));
            r.emplace_or_replace<KeptPrims>(e, KeptPrims{{{site, std::move(kept)}}});
        }
        r.patch<RenderOutputs>(state::Document);
    }
    const auto collections = ImportCollections(r, scene, objects, filters, splice ? &splice->Collections : nullptr);
    std::map<state::Entity, ObjectMaterialVariants> object_materials;
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto &node = scene.Nodes[n];
        const auto object = objects[n];
        if (object == state::Null) continue;
        const auto &site = SitePath(node);
        const auto loadSite = [&](const std::string &path, uint32_t slot) {
            const auto found = scene.Bindings.find(path);
            if (found == scene.Bindings.end()) return;
            for (const auto &binding : found->second) {
                state::Entity set = state::Null;
                if (!binding.Collection.empty()) {
                    const auto key = collections.find(binding.Collection);
                    if (key == collections.end() || key->second.Role != CollectionRole::Named) {
                        action::Warn(r, "Cannot resolve bound collection " + binding.Collection);
                        continue;
                    }
                    set = key->second.Owner;
                }
                const auto material = binding.Material.empty() ? state::Null : loader.MaterialOf(MaterialSlot{}, binding.Material);
                object_materials[object].Site.push_back({set, material, BindingPurpose(binding.Purpose), binding.Strong, binding.Name, slot});
            }
        };
        if (!scene.Bindings.empty()) {
            loadSite(site, 0);
            uint32_t slot = 0;
            for (const auto &name : Subsets(scene, node)) loadSite(site + "/" + name, ++slot);
        }
        const auto slots = MaterialSlotsOf(scene, node);
        if (slots.empty()) continue;
        auto defaults = slots;
        if (const auto *mesh = std::get_if<uint32_t>(&node.Content)) defaults = scene.Meshes[*mesh].Slots;
        else if (const auto source = shape_sources.find(node.GeometrySource); source != shape_sources.end()) defaults = MaterialSlotsOf(scene, scene.Nodes[source->second.second]);

        // A retained mesh still carries the previous choice's materials.
        // Compare the new bindings with the live slots before overriding them on this object.
        std::span<const uint32_t> retained;
        if (splice) {
            const auto *mesh = std::get_if<uint32_t>(&node.Content);
            if (mesh ? splice->Meshes.contains(*mesh) : splice->Shapes.contains(n)) {
                const auto &store = r.Resources.get<const MeshStore>();
                if (const auto id = DrawnStoreId(r, r.get<const ObjectGeometry>(object).Entity))
                    retained = store.Arenas().PrimitiveMaterials.Get(store.Get(*id).PrimitiveMaterials);
            }
        }
        for (uint32_t s = 0; s < slots.size(); ++s) {
            const auto &slot = slots[s], &base = defaults[s];
            const auto add = [&](MaterialPurpose purpose, const std::string &path) {
                object_materials[object].Base.emplace(MaterialBindingSlot{object, s, BindingPurpose(purpose)}, loader.BindingMaterial(slot, purpose, path));
            };
            const auto &all = AllMaterialPath(slot);
            if ((s < retained.size() && retained[s] != MaterialIndexOf(r, loader.MaterialOf(slot, all))) ||
                all != AllMaterialPath(base) || slot.DisplayKey() != base.DisplayKey() || (slot.Opinions[0] && all.empty())) add(MaterialPurpose::All, all);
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
        if (materials.Empty()) continue;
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
        ImageLight light{.Rotation = Normalize(ToQuat(dome.Environment)), .Intensity = dome.Intensity, .Tint = dome.Color};
        if (!dome.File.empty()) light.Source = LightTexture{graph::ImportImage(r, loader.Context, dome.File, dome.Image).Image, dome.ColorSpace};
        r.emplace_or_replace<ImageLight>(acting, std::move(light));
        scene_kept.insert(dome.Kept.Prims.begin(), dome.Kept.Prims.end());
        r.get_or_emplace<PendingViewSetup>(state::Document).WorldOpacity = 1.f;
    }
    if (!scene_kept.empty()) {
        const auto acting = FrameScene(r);
        if (const auto *kept = r.try_get<const KeptPrims>(acting)) scene_kept.insert(kept->Prims.begin(), kept->Prims.end());
        r.emplace_or_replace<KeptPrims>(acting, KeptPrims{std::move(scene_kept)});
    }
    KeyChannels(r, scene, objects, std::move(loader.Channels), HeldName(stage, "mesheditor:animation").value_or(path.stem().string()), splice != nullptr);
    // The default prim holds the images that nothing in the stage reads.
    if (const auto prim = splice ? std::nullopt : DefaultPrim(stage)) {
        for (uint32_t i = 0;; ++i) {
            const auto prefix = std::format("image{}:", i);
            const auto file = Get<AssetPath>(*prim, std::format("mesheditor:{}file", prefix));
            if (!file) break;
            if (!file->Resolved.empty()) graph::ImportImage(r, loader.Context, file->Resolved, HeldImageOf(*prim, prefix));
        }
    }
    if (!scene.Clips.empty()) ImportValueClips(r, scene, objects, path, choices);
    // Resolve source choices at the owning instance or object path.
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (objects[n] == state::Null || native(scene.Nodes[n]) || (splice && n == splice->Root)) continue;
        if (r.all_of<ObjectMaterialVariants>(objects[n]) || std::ranges::any_of(scene.Nodes[n].Kept.Prims, [](const auto &entry) { return !entry.second.VariantSets.empty(); })) r.emplace<::Path>(objects[n], path);
    }
    return {std::move(objects), first_camera};
}
} // namespace

std::expected<state::Entity, std::string> LoadStage(state::Registry &r, const std::filesystem::path &path) {
    const profile::CpuScope scope{"LoadStage"};
    std::vector<std::string> problems;
    const auto stage = OpenAsset(project::ResolveAsset(r, path), r.get<const TimelineRange>(state::Document).Fps, {}, &problems);
    if (!stage) return std::unexpected{std::string{"the stage does not open"}};
    auto read = ReadScene(*stage);
    if (!read) return std::unexpected{std::move(read.error())};
    read->Problems.append_range(std::move(problems));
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
                if constexpr (std::same_as<C, CollisionExclusions> || std::same_as<C, TriggerNodes>) {
                    changed |= std::erase_if(value.Nodes, [&](auto node) { return !r.valid(node); }) != 0;
                }
                if (changed) r.replace<C>(e, std::move(value));
            }
        }(),
        ...);
}
} // namespace

std::expected<state::Entity, std::string> SelectVariant(state::Registry &r, state::Entity owner, const std::string &prim, const std::string &set, const std::string &variant) {
    const profile::CpuScope scope{"SelectVariant"};
    const auto *source = r.try_get<const ::Path>(owner);
    const auto *held = r.try_get<const KeptPrims>(owner);
    const auto *kept = held ? held->FindSet(prim, set) : nullptr;
    if (!source || !kept) return std::unexpected{std::string{"the object holds no such variant set"}};
    if (!variant.empty() && !kept->Variants.contains(variant)) return std::unexpected{std::format("the set has no variant {}", variant)};
    if (kept->Selection == variant) return owner;
    const auto file = source->Value;
    const auto resolved = project::ResolveAsset(r, file);

    const auto all = ObjectVariantSets(r);
    const auto target = std::ranges::find_if(all, [&](const auto &s) { return s.Owner == owner && s.Prim == prim && s.Name == set; });
    if (target == all.end()) return std::unexpected{std::string{"the variant set has no source selection"}};
    auto selections = SourceSelections(r, all, *target);
    selections.back().Variant = kept->Source(variant);
    const auto selecting = [&](const std::string &choice) {
        auto alternate = selections;
        alternate.back().Variant = kept->Source(choice);
        return Open(resolved, true, alternate);
    };
    const auto stage = Open(resolved, true, selections);
    if (!stage) return std::unexpected{std::string{"the stage does not open"}};

    if (auto it = kept->Inactive.find(kept->Source(variant)); it != kept->Inactive.end())
        for (const auto &[path, clips] : it->second.Clips)
            if (!SetClips(*stage, path, ResolveClips(r, clips.Sets))) return std::unexpected{std::format("Cannot restore clips on {}", path)};

    // Reread the outermost enclosing SkelRoot to preserve skin bindings.
    auto root = owner;
    for (auto e = owner; e != state::Null; e = ParentOrNull(r, e)) {
        if (const auto at = PrimAt(*stage, PrimPathOf(r, e)); at && IsSchema(*at, "SkelRoot")) root = e;
    }
    const auto root_path = PrimPathOf(r, root);
    auto read = ReadScene(*stage, root_path);
    if (!read) return std::unexpected{std::move(read.error())};
    auto &scene = *read;
    for (const auto &property : kept->RemovedCollections) scene.Collections.erase(property);
    auto [placed, existing] = MatchObjects(r, scene, root);

    // Update binding-only variants in place except on instances that require rereading shared prototype prims.
    const auto owner_node = std::ranges::find_if(scene.Nodes, [&](const SceneNode &node) { return node.Kept.FindSet(prim, set); });
    if (owner_node != scene.Nodes.end() && !std::holds_alternative<Instance>(owner_node->Content)) {
        const auto at = PrimAt(*stage, prim);
        const auto sets = at ? VariantSets(*at) : std::vector<std::string>{};
        const auto order = uint32_t(std::ranges::find(sets, set) - sets.begin());
        if (auto material = ReadMaterialVariantSet(scene, uint32_t(owner_node - scene.Nodes.begin()), prim, order, set, target->Variants, variant, *stage, selecting)) {
            std::map<state::Entity, ObjectMaterialVariants> object_materials;
            const auto hold = [&](state::Entity e) {
                if (const auto *materials = r.try_get<const ObjectMaterialVariants>(e)) object_materials.emplace(e, *materials);
            };
            hold(owner);
            for (const auto &binding : material->Base) hold(existing[binding.Node]);
            scene.Variants = {std::move(*material)};
            Loader loader{.R = r, .S = *stage, .In = scene, .File = file, .Splice = true};
            loader.LoadMaterials();
            AddVariantSets(r, scene, existing, loader, false, object_materials);
            // Preserve authored set order.
            auto &owner_sets = object_materials.at(owner).Sets;
            const auto later = std::ranges::find_if(owner_sets.begin(), owner_sets.end() - 1, [&](const MaterialVariantSet &other) {
                const auto rank = uint32_t(std::ranges::find(sets, other.Name) - sets.begin());
                return rank > order && rank < sets.size();
            });
            std::rotate(later, owner_sets.end() - 1, owner_sets.end());
            for (auto &[object, materials] : object_materials) {
                if (materials.Empty()) r.remove<ObjectMaterialVariants>(object);
                else r.emplace_or_replace<ObjectMaterialVariants>(object, std::move(materials));
            }
            r.patch<KeptPrims>(owner, [&](KeptPrims &kept_prims) {
                const auto entry = kept_prims.Prims.find(prim);
                entry->second.VariantSets.erase(set);
                if (!HoldsData(entry->second)) kept_prims.Prims.erase(entry);
            });
            // Retain object animation and key newly added materials.
            scene.Animation = {};
            scene.Nodes.clear();
            KeyChannels(r, scene, existing, std::move(loader.Channels), HeldName(*stage, "mesheditor:animation").value_or(file.stem().string()), true);
            return owner;
        }
    }

    if (!std::ranges::contains(scene.Nodes, root_path, &SceneNode::Path)) return std::unexpected{std::format("the stage holds no prim at {} with the selection", root_path)};
    const auto previous = selecting(kept->Selection);
    if (!previous) return std::unexpected{std::string{"the previous selection does not open"}};
    // Preserve entity identities, graphs and local edits when only static placement or visibility changes.
    const auto before = PrimAt(*previous, root_path);
    const auto after = PrimAt(*stage, root_path);
    const auto pose_only = [&] {
        if (r.all_of<::Instance>(owner) || !before || !after || Prototype(*before) || Prototype(*after)) return false;
        const auto same = [&](Prim a, Prim b) {
            if (Path(a) != Path(b) || IsActive(a) != IsActive(b) || Prototype(a) || Prototype(b) || VariantSets(a) != VariantSets(b)) return false;
            // Equal composed samples can still come from different clip sources.
            if (ClipSetsOf(a) != ClipSetsOf(b)) return false;
            auto left = ComposedPrim(a), right = ComposedPrim(b);
            const auto pose = [](const auto &entry) { return entry.second.Samples.empty() && (entry.first.starts_with("xformOp") || entry.first == "visibility"); };
            if (placed.contains(Path(a))) {
                std::erase_if(left.Properties, pose);
                std::erase_if(right.Properties, pose);
            }
            return left == right;
        };
        return same(*before, *after) && std::ranges::equal(Descendants(*before), Descendants(*after), same);
    };
    const bool in_place = pose_only();
    const bool same_root = root == owner && owner_node != scene.Nodes.end() && owner_node->Path == root_path;
    const auto *instance = same_root ? std::get_if<Instance>(&owner_node->Content) : nullptr;
    const bool swap_prototype = instance && r.all_of<::Instance>(owner);
    Splice splice{.Parent = ParentOrNull(r, root)};
    if (splice.Parent == state::Null) splice.Scenes = r.get<const SceneMembership>(root).Scenes;

    // Carry edits with their choice. Properties shared across choices keep their current document value.
    auto updated = *kept;
    const auto original = std::exchange(updated.Selection, variant);
    auto &outgoing = updated.Inactive[kept->Source(original)];
    VariantBranch incoming;
    if (auto found = updated.Inactive.extract(kept->Source(variant))) incoming = std::move(found.mapped());
    // Keep each edited graph with its choice when the same path resolves to different geometry.
    std::map<std::string, state::Entity> varying;
    const auto geometry_of = [](Prim prim) {
        auto data = ComposedPrim(prim);
        std::erase_if(data.Properties, [](const auto &p) { return !GeometryProperty(p.first); });
        return data;
    };
    struct Prior {
        bool Selected, Active;
    };
    std::vector<Prior> prior(scene.Nodes.size());
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        auto &node = scene.Nodes[n];
        const auto e = existing[n];
        if (e == state::Null) continue;
        if (!in_place)
            if (auto *clips = r.try_get<const ValueClips>(e)) outgoing.Clips.emplace(node.Path, *clips);
        if (in_place) existing[n] = state::Null; // Only reinstall animation on nodes whose transform changed.
        if (const auto *data = r.try_get<const KeptPrims>(e); !in_place && data) {
            for (auto &[path, held] : node.Kept.Prims)
                for (auto &[name, choice] : held.VariantSets)
                    if (const auto *saved = data->FindSet(path, name); saved && saved != kept) choice = *saved;
        }
        const auto *v = r.try_get<const Visibility>(e);
        prior[n] = {r.all_of<Selected>(e), r.all_of<Active>(e)};
        const auto old = PrimAt(*previous, node.Path), next = PrimAt(*stage, node.Path);
        if (!old || !next) continue;
        const auto changed = [&] {
            const auto a = GetArray<Token>(*old, "xformOpOrder"), b = GetArray<Token>(*next, "xformOpOrder");
            if (a != b) return true;
            if (!a) return false;
            for (auto &token : EffectiveOrder(*a)) {
                const auto key = OpProperty(token);
                auto x = AttributeOf(*old, key), y = AttributeOf(*next, key);
                if (bool(x) != bool(y)) return true;
                if (!x) continue;
                if (TypeName(*x) != TypeName(*y) || !ValuesEqual(*x, *y)) return true;
                const auto times = TimeSamples(*x);
                if (times != TimeSamples(*y) || std::ranges::any_of(times, [&](double t) { return !ValuesEqual(*x, *y, t); })) return true;
            }
            return false;
        };
        const bool moved = changed();
        const auto visibility = AuthoredToken(*old, "visibility");
        const bool toggled = visibility != AuthoredToken(*next, "visibility");
        if (moved || !in_place) {
            LocalTransformData local;
            if (auto *stack = r.try_get<const TransformStack>(e)) local.Stack = *stack;
            local.Base = r.get<const Transform>(e);
            local.Reset = r.all_of<ResetTransform>(e);
            if (auto *clips = r.try_get<const AnimationClips>(e))
                for (auto &clip : clips->Clips) {
                    AnimationClip saved{.Animation = clip.Animation};
                    for (auto &ch : clip.Channels)
                        if (ch.Target.Component == state::Key<PosedLocal>()) saved.Channels.push_back(ch);
                    if (!saved.Channels.empty()) local.Clips.push_back(std::move(saved));
                }
            if (moved) outgoing.Transforms.emplace(node.Path, std::move(local));
            auto saved = incoming.Transforms.find(node.Path);
            if (!moved || saved != incoming.Transforms.end()) {
                node.Local = std::move(moved ? saved->second : local);
                std::erase_if(node.Tracks, [](const auto &ch) { return ch.Target.Component == state::Key<PosedLocal>(); });
            }
        }
        // Only carry static edits. A playback sample would override the source choice's default and animation.
        const bool edited = v && (!visibility || v->Visible != (*visibility != "invisible")) && !animation::ActiveChannel(r, e, animation::Target<&Visibility::Visible>());
        if (toggled) {
            if (edited) outgoing.Visibility.emplace(node.Path, v->Visible);
            if (const auto vis = incoming.Visibility.find(node.Path); vis != incoming.Visibility.end()) node.Visible = vis->second;
        } else if (edited) node.Visible = v->Visible;
        if (in_place) {
            if (moved) {
                r.remove<TransformStack, StackPose, PosedLocal, UnkeyedPose, ResetTransform>(e);
                animation::RemoveTransformChannels(r, e);
                r.emplace_or_replace<Transform>(e, node.Local.Base);
                existing[n] = e;
            }
            if (toggled) {
                if (node.Visible) r.store<Visibility>(e, Visibility{*node.Visible});
                else r.remove<Visibility>(e);
            }
            continue;
        }
        if (swap_prototype || !node.GprimPath.empty()) continue;
        const auto *geometry = r.try_get<const ObjectGeometry>(e);
        if (!geometry || r.any_of<ArmatureModifier>(e)) continue;
        const auto mesh = std::get_if<uint32_t>(&node.Content);
        if (!mesh && !std::holds_alternative<Shape>(node.Content)) continue;
        if (mesh && (scene.Meshes[*mesh].Skin != NoIndex || scene.Meshes[*mesh].BlendShapes != NoIndex)) continue;
        if (!Children(*old).empty() || !Children(*next).empty()) continue;
        auto source = geometry->Entity;
        if (geometry_of(*old) != geometry_of(*next) || ClipSetsOf(*old) != ClipSetsOf(*next)) {
            varying.emplace(node.Path, source);
            const auto saved = incoming.Subgraphs.find(node.Path);
            if (saved == incoming.Subgraphs.end()) continue;
            const auto parked = SubgraphObjects(r, saved->second);
            if (parked.size() != 1 || !r.all_of<ObjectGeometry>(parked.front())) continue;
            source = r.get<const ObjectGeometry>(parked.front()).Entity;
            incoming.Subgraphs.erase(saved);
        }
        if (mesh) splice.Meshes.try_emplace(*mesh, source);
        else splice.Shapes.emplace(n, source);
    }
    if (in_place) {
        scene.Animation = {};
        KeyChannels(r, scene, existing, {}, HeldName(*stage, "mesheditor:animation").value_or(file.stem().string()), true);
        r.patch<KeptPrims>(owner, [&](auto &data) { data.Prims.at(prim).VariantSets.at(set) = std::move(updated); });
        return owner;
    }
    // Keep the public key stable. Shared rules follow edits across choices, varying ones stay with their branch.
    auto &collections = splice.Collections;
    collections.Rules = std::move(incoming.Collections);
    std::map<std::string, std::map<std::string, CollectionFields>> previousRules;
    const auto keepRules = [&](const std::string &path, CollectionKey key) {
        const auto site = path.substr(0, path.find('.'));
        if (!HasPrefix(site, root_path)) return;
        const auto *rules = DefinitionOf(r, key);
        if (!rules) return;
        auto it = previousRules.find(site);
        if (it == previousRules.end()) {
            const auto prev = PrimAt(*previous, site);
            if (!prev) return;
            it = previousRules.emplace(site, CollectionsOf(*prev)).first;
        }
        const auto &old = it->second;
        const auto before = old.find(path);
        const auto after = scene.Collections.find(path);
        const bool named = key.Role == CollectionRole::Named;
        if (before == old.end() && named) return;
        const bool differs = (before == old.end()) != (after == scene.Collections.end()) ||
            (before != old.end() && before->second != after->second);
        if (differs) {
            outgoing.Collections.emplace(path, *rules);
            if (named && after == scene.Collections.end()) r.patch<SceneCollection>(key.Owner, [](auto &set) {
                set.Dormant = true;
                set.Rules = {};
            });
        } else collections.Rules.try_emplace(path, *rules);
        if (!named && collections.Rules.contains(path)) scene.Collections.try_emplace(path);
    };
    for (const auto id : r.view<const SceneCollection>()) {
        const auto path = CollectionPath(r, {id}, true);
        collections.Keys.emplace(path, CollectionKey{id});
        keepRules(path, {id});
    }
    splice.Outputs = std::move(incoming.Outputs);
    std::vector<state::Entity> removed_outputs;
    for (const auto &[id, out] : r.view<const OutputDefinition>().each()) {
        if (!HasPrefix(out.Path, root_path)) continue;
        const auto before = PrimAt(*previous, out.Path);
        if (!before) continue;
        const auto after = PrimAt(*stage, out.Path);
        if (out.Kind == OutputKind::Pass)
            for (auto role : PassRoles) keepRules(CollectionPath(r, {id, role}), {id, role});
        if (after && ComposedPrim(*before) == ComposedPrim(*after)) splice.Outputs.try_emplace(out.Path, out);
        else outgoing.Outputs.emplace(out.Path, out);
        if (!scene.Outputs.contains(out.Path)) removed_outputs.push_back(id);
    }
    for (auto id : removed_outputs) r.destroy(id);
    if (!removed_outputs.empty()) r.patch<RenderOutputs>(state::Document);
    for (const auto &[path, e] : placed) {
        if (!r.all_of<SceneLight>(e)) continue;
        for (auto role : {CollectionRole::Receivers, CollectionRole::Casters}) {
            const CollectionKey key{e, role};
            const auto property = CollectionPath(r, key);
            if (r.all_of<LightLinks>(e) || scene.Collections.contains(property) || collections.Rules.contains(property)) keepRules(property, key);
        }
    }
    // Preserve the owning object when only its prototype or children change.
    const bool assembly = same_root && std::holds_alternative<std::monostate>(owner_node->Content) && r.get<const ObjectKind>(owner).Value == ObjectType::Empty &&
        !r.any_of<::Instance, PhysicsMotion, ColliderShape, PhysicsJoint, TriggerNodes, ObjectMaterialVariants>(owner);
    if (swap_prototype || assembly) {
        splice.Root = uint32_t(owner_node - scene.Nodes.begin());
        splice.Existing = owner;
    }
    const auto carry = [&] { owner_node->Kept.Prims.at(prim).VariantSets.at(set) = std::move(updated); };
    if (swap_prototype) {
        outgoing.Prototype = r.get<const ::Instance>(owner).Primary().Subgraph;
        if (r.valid(incoming.Prototype)) splice.Prototypes.emplace(scene.Prototypes[instance->Prototype].Path, incoming.Prototype);
        carry();
        Import(r, *stage, scene, file, &splice, selections);
        return owner;
    }
    const auto sibling = r.get<const SceneChildren>(root).NextSibling;
    auto removed = placed | std::views::values | std::ranges::to<std::vector>();
    // A joint can own a scene-root frame at the world end. Recreate both frames
    // for joints in this branch. Keep external joints attached to surviving bodies.
    std::vector<std::pair<state::Entity, state::Entity>> retained;
    std::set<state::Entity> descriptions;
    for (const auto [frame, joint] : r.view<const PhysicsJoint>().each()) {
        const auto *data = r.try_get<const KeptPrims>(frame);
        const bool local = data && std::ranges::any_of(data->Prims, [&](const auto &p) { return HasPrefix(p.first, root_path); });
        if (local && (std::ranges::contains(removed, frame) || std::ranges::contains(removed, joint.ConnectedNode))) {
            removed.push_back(frame);
            removed.push_back(joint.ConnectedNode);
            descriptions.insert(joint.JointDescriptionEntity);
        } else {
            for (const auto end : {frame, joint.ConnectedNode}) {
                if (!r.valid(end) || !std::ranges::contains(removed, end)) continue;
                const auto parent = ParentOrNull(r, end);
                if (parent == state::Null || !std::ranges::any_of(scene.Nodes, [&](const SceneNode &node) { return !node.Dropped && node.Prototype == NoIndex && node.Path == PrimPathOf(r, parent); }))
                    return std::unexpected{std::string{"the selection removes a body used by an external joint"}};
                retained.emplace_back(end, parent);
                std::erase(removed, end);
            }
        }
    }
    if (splice.Existing != state::Null) std::erase(removed, splice.Existing);
    // Park objects exclusive to the outgoing choice in an unplaced subgraph. Keep locally
    // added children attached to their surviving parent, even when it is reimported.
    std::map<std::string, state::Entity> reattach;
    std::set<state::Entity> parked;
    const auto park = [&](const std::string &path, std::vector<state::Entity> items) {
        const auto graph = graph::CreateSubgraphOfItems(r, state::Document, std::move(items), {}, original);
        UnplaceSubgraph(r, graph);
        outgoing.Subgraphs.emplace(path, graph);
    };
    for (const auto &[path, e] : placed) {
        if (e == root || parked.contains(e)) continue;
        const auto parent = ParentOrNull(r, e);
        if (parent == state::Null || r.any_of<PhysicsJoint>(e)) continue;
        const auto old = PrimAt(*previous, path), next = PrimAt(*stage, path);
        if (next && IsActive(*next)) continue;
        const auto closure = ObjectClosure(r, e);
        if (std::ranges::any_of(closure, [&](auto child) { return r.any_of<PhysicsJoint>(child); })) continue;
        parked.insert_range(closure);
        if (!old) {
            reattach.emplace(path, e);
            SetParent(r, e, state::Null);
            continue;
        }
        park(path, closure);
    }
    for (const auto &[path, mesh] : varying) {
        if (parked.contains(placed.at(path))) continue;
        const auto held = AddMeshObject(r, mesh, {.Name = path.substr(path.rfind('/') + 1u), .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false});
        park(path, {held});
    }
    std::erase_if(removed, [&](auto e) { return parked.contains(e); });
    if (owner_node != scene.Nodes.end()) carry();
    SortUnique(removed);
    std::set<state::Entity> materials, filters, systems;
    for (const auto e : removed) {
        if (const auto *binding = r.try_get<const ColliderMaterial>(e)) {
            materials.insert(binding->PhysicsMaterialEntity);
            filters.insert(binding->CollisionFilterEntity);
        }
        if (const auto *trigger = r.try_get<const TriggerNodes>(e)) filters.insert(trigger->CollisionFilterEntity);
    }
    Destroy(r, removed, existing);
    // Retire only resources the replaced objects owned exclusively.
    for (const auto [_, binding] : r.view<const ColliderMaterial>().each()) {
        materials.erase(binding.PhysicsMaterialEntity);
        filters.erase(binding.CollisionFilterEntity);
    }
    for (const auto [_, trigger] : r.view<const TriggerNodes>().each()) filters.erase(trigger.CollisionFilterEntity);
    for (const auto e : materials)
        if (r.valid(e)) r.destroy(e);
    for (const auto e : filters) {
        if (!r.valid(e)) continue;
        const auto &filter = r.get<const CollisionFilter>(e);
        systems.insert_range(filter.Systems);
        systems.insert_range(filter.CollideSystems);
        r.destroy(e);
    }
    for (const auto [_, filter] : r.view<const CollisionFilter>().each()) {
        for (const auto system : filter.Systems) systems.erase(system);
        for (const auto system : filter.CollideSystems) systems.erase(system);
    }
    for (const auto e : systems)
        if (r.valid(e)) r.destroy(e);
    for (const auto [_, joint] : r.view<const PhysicsJoint>().each()) descriptions.erase(joint.JointDescriptionEntity);
    for (const auto e : descriptions)
        if (r.valid(e)) r.destroy(e);
    const bool reuses_geometry = !splice.Meshes.empty() || !splice.Shapes.empty();
    if (!reuses_geometry) ProcessObjectRemovals(r);
    // Collect unused subgraphs after the replacement owns its retained branches.
    for (const auto [e, instance] : r.view<const ::Instance>().each()) {
        if (MembershipRoot(r, e) == state::Null) continue;
        const auto at = PrimAt(*stage, PrimPathOf(r, e));
        if (const auto prototype = at ? Prototype(*at) : std::nullopt) splice.Prototypes.try_emplace(Path(*prototype), instance.Primary().Subgraph);
    }
    const auto objects = Import(r, *stage, scene, file, &splice, selections).first;
    std::map<std::string, state::Entity> imported;
    for (uint32_t n = 0; n < objects.size(); ++n)
        if (objects[n] != state::Null && scene.Nodes[n].Prototype == NoIndex) imported.emplace(scene.Nodes[n].Path, objects[n]);
    for (const auto &[path, graph] : incoming.Subgraphs) {
        if (!r.valid(graph)) continue;
        const auto roots = SubgraphObjects(r, graph);
        const auto top = std::ranges::find_if(roots, [&](auto e) { return ParentOrNull(r, e) == state::Null; });
        if (top == roots.end()) continue;
        reattach.emplace(path, *top);
        r.destroy(graph);
    }
    std::map<state::Entity, state::Entity> moved;
    for (const auto &[path, e] : reattach) {
        const auto parent = imported.find(path.substr(0, path.rfind('/')));
        if (parent == imported.end()) continue;
        SetParent(r, e, parent->second);
        if (const auto fresh = imported.find(path); fresh != imported.end()) {
            MoveBefore(r, e, fresh->second);
            std::vector<state::Entity> replaced;
            for (const auto &[child, saved] : PlacedPaths(r, e, path))
                if (const auto it = imported.find(child); it != imported.end()) {
                    moved.emplace(it->second, saved);
                    replaced.push_back(it->second);
                }
            Destroy(r, ObjectClosure(r, fresh->second), replaced);
        }
    }
    if (reuses_geometry) ProcessObjectRemovals(r);

    // Redirect external references by prim path.
    for (uint32_t n = 0; n < objects.size(); ++n) {
        if (!r.valid(objects[n]) || existing[n] == state::Null) continue;
        moved.emplace(existing[n], objects[n]);
        if (existing[n] == root && n != splice.Root && r.valid(sibling)) MoveBefore(r, objects[n], sibling);
        const auto [is_selected, is_active] = prior[n];
        if (n == splice.Root) continue;
        if (is_selected) r.emplace<Selected>(objects[n]);
        if (is_active) {
            r.clear<Active>();
            r.emplace<Active>(objects[n]);
        }
    }
    for (const auto &[frame, parent] : retained) {
        if (const auto to = moved.find(parent); to != moved.end()) SetParent(r, frame, to->second);
    }
    Repoint<CameraOptics, OutputDefinition, PassCollections, LightAssets, LightLinks, KeptPrims, SceneCollection, ObjectMaterialVariants, CollisionFilter, BoneConstraints, TriggerNodes, CollisionExclusions, PhysicsJoint, ViewCameraState>(r, moved);
    const auto current = moved.find(owner);
    return current == moved.end() ? state::Null : current->second;
}
} // namespace usd
