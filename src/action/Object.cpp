#include "action/Object.h"
#include "Profile.h"
#include "TransformMath.h"
#include "action/Dispatch.h"
#include "action/Errors.h"
#include "animation/Keying.h"
#include "animation/MorphWeights.h"
#include "armature/Armature.h"
#include "audio/AudioClip.h"
#include "gltf/GltfScene.h"
#include "graph/Graph.h"
#include "graph/MaterialImport.h"
#include "graph/ModelResults.h"
#include "mesh/MeshClone.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshCreate.h"
#include "mesh/MeshStores.h"
#include "ml/Models.h"
#include "object/ObjectOps.h"
#include "physics/PhysicsTypes.h"
#include "project/Assets.h"
#include "render/GpuBufferOps.h"
#include "render/GpuSceneState.h"
#include "render/MaterialComponents.h"
#include "render/MeshletBuildGpu.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "scene/Defaults.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "scene/TransformStack.h"
#include "scene/WorldTransform.h"
#include "selection/SelectionState.h"
#include "state/EntityReferences.h"
#include "usd/Kept.h"
#include "usd/LightFields.h"
#include "usd/SceneImport.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewCameraOps.h"

namespace {
// Bind joint j to the rest of bone `bone_of[j]`, and return the skin's slot.
uint32_t AddSkin(Armature &armature, std::span<const uint32_t> bone_of, std::string name, const mat4 &geometry_bind = I4) {
    uint32_t next{};
    for (const auto &bone : armature.Bones) {
        if (bone.JointNodeIndex) next = std::max(next, *bone.JointNodeIndex + 1u);
    }
    for (const auto &skin : armature.Skins) {
        for (const auto number : skin.OrderedJointNodeIndices) next = std::max(next, number + 1u);
    }
    const auto slot = uint32_t(armature.Skins.size());
    ArmatureImportedSkin skin{.SkinIndex = slot, .Name = std::move(name), .GeometryBind = geometry_bind};
    for (const auto bone : bone_of) {
        auto &number = armature.Bones[bone].JointNodeIndex;
        if (!number) number = next++;
        skin.OrderedJointNodeIndices.push_back(*number);
    }
    armature.Skins.push_back(std::move(skin));
    armature.Dirty = true;
    armature.FinalizeStructure();
    for (const auto bone : bone_of) armature.Skins[slot].InverseBindMatrices.push_back(armature.Bones[bone].InvRestWorld);
    return slot;
}
// Bones draw along their Y axis, so point it toward the mean of the children, or along the parent's at a leaf.
Armature RigArmature(const ml::Rig &rig) {
    const uint32_t count = rig.Names.size();
    std::vector<Transform> worlds(count);
    for (uint32_t j = 0u; j < count; ++j) worlds[j].P = {rig.Joints[j * 3u], rig.Joints[j * 3u + 1u], rig.Joints[j * 3u + 2u]};
    std::vector<uint32_t> bone_of(count, InvalidBoneIndex);
    Armature armature;
    const auto add = [&](this const auto &self, uint32_t j) -> void {
        if (bone_of[j] != InvalidBoneIndex) return;
        const auto parent = rig.ParentOf(j);
        if (parent) self(*parent);
        vec3 toward{};
        for (uint32_t child = 0u; child < count; ++child) {
            if (rig.ParentOf(child) == j) toward += worlds[child].P - worlds[j].P;
        }
        if (Dot(toward, toward) > 1e-12f) worlds[j].R = ToQuat(BoneVecRollToMat3(toward, 0.f));
        else if (parent) worlds[j].R = worlds[*parent].R;
        bone_of[j] = armature.Bones.size();
        if (parent) armature.AddBone(rig.Names[j], armature.Bones[bone_of[*parent]].Id, AbsoluteToDelta(worlds[*parent], worlds[j]));
        else armature.AddBone(rig.Names[j], {}, worlds[j]);
    };
    for (uint32_t j = 0u; j < count; ++j) add(j);
    AddSkin(armature, bone_of, "Rig");
    return armature;
}
bool AppendSkin(state::Registry &r, state::Entity mesh, const std::filesystem::path &skin, const Affine &frame = {}) {
    const auto node = action::nodes::AppendNode(r, mesh, graph::KindOf<graph::Skin>);
    if (node == state::Null) return false;
    r.replace<graph::Skin>(node, graph::Skin{frame});
    r.emplace_or_replace<graph::HeldResult>(node, graph::HeldResult{.Path = skin});
    return true;
}
void Bind(state::Registry &r, state::Entity object, state::Entity data, state::Entity armature, uint32_t slot) {
    r.remove<TransformStack, StackPose, PosedLocal, UnkeyedPose, ResetTransform>(object);
    animation::RemoveTransformChannels(r, object);
    r.emplace_or_replace<Transform>(object, Transform{});
    ::SetParent(r, object, armature);
    r.emplace<ArmatureModifier>(object, data, armature, slot);
}

struct MeshCopy {
    state::Entity Mesh;
    uint32_t Clone;
    state::Entity Copy{state::Null};
};

// Duplicate graph meshes with their graphs and convert owned mesh clones to Source nodes.
state::Entity DuplicateOne(state::Registry &r, state::Entity e, MeshCopy *copy, std::span<const uint32_t> clones) {
    const ObjectCreateInfo create_info{
        .Name = std::string{NameStem(GetName(r, e))},
        .Transform = ToTransform(*WorldTransformOf(r, e)),
        .Select = r.all_of<Selected>(e) ? MeshObjectCreateInfo::SelectBehavior::Additive : MeshObjectCreateInfo::SelectBehavior::None,
    };

    if (!r.all_of<ObjectGeometry>(e)) {
        if (const auto object_type = r.all_of<ObjectKind>(e) ? r.get<const ObjectKind>(e).Value : ObjectType::Empty; object_type == ObjectType::Armature) {
            const auto copy_entity = ::AddArmature(r, state::Null, create_info);
            if (const auto *src_armature = r.try_get<ArmatureObject>(e)) {
                r.edit<Armature>(r.get<const ArmatureObject>(copy_entity).Entity) = r.get<const Armature>(src_armature->Entity);
            }
            return copy_entity;
        }
        return ::AddEmpty(r, create_info);
    }

    // Duplicate joints and bone entities only with their bone.

    // Camera, Empty and Light objects generate independent wireframes despite sharing ObjectGeometry.
    if (r.all_of<ObjectExtrasTag>(r.get<ObjectGeometry>(e).Entity)) {
        if (r.all_of<CameraOptics>(e)) {
            const auto copy = ::AddCamera(r, create_info, r.get<const CameraOptics>(e));
            if (auto *planes = r.try_get<const CameraPlanes>(e)) r.store<CameraPlanes>(copy, *planes);
            return copy;
        }
        if (const auto *light = r.try_get<const SceneLight>(e)) {
            return ::AddLight(r, create_info, *light);
        }
        return ::AddEmpty(r, create_info);
    }

    const MeshObjectCreateInfo info{.Name = create_info.Name, .Transform = create_info.Transform, .Select = create_info.Select};
    if (copy->Copy == state::Null) {
        const auto clone = clones[copy->Clone];
        copy->Copy = HasMesh(r, copy->Mesh) ? action::nodes::CopyGraph(r, copy->Mesh, clone) : ::AddMeshData(r, clone);
    }
    const auto duplicate = ::AddMeshObject(r, copy->Copy, info);
    if (const auto *armature_modifier = r.try_get<ArmatureModifier>(e)) r.emplace<ArmatureModifier>(duplicate, *armature_modifier);
    if (const auto *bone_attachment = r.try_get<BoneAttachment>(e)) r.emplace<BoneAttachment>(duplicate, *bone_attachment);
    if (const auto *weights = r.try_get<const MorphWeightRange>(e)) r.emplace<MorphWeightRange>(duplicate, r.Resources.get<GpuBuffers>().MorphWeightBuffer.Clone(weights->Weights), weights->Channels);
    return duplicate;
}

// Batch store and render copies after creating entities.
void FinishClones(state::Registry &r, CloneCopies &copies, std::span<const uint32_t> clones) {
    if (clones.empty()) return;
    auto &meshes = r.Resources.get<MeshStore>();
    mtl::ComputeChain chain{meshes.BufferContext()};
    copies.Encode(chain, GetMeshPipelines(r));
    chain.Submit();
    meshes.RebuildSelectionIndex(clones);
    for (const auto id : clones) {
        RefreshMeshBinding(r, id);
        const auto &record = meshes.Get(id);
        const auto entity = MeshEntityOf(r, id);
        if (entity == state::Null || record.RenderTopologies == 0u) continue;
        if (meshes.HasDirtyPositions(record)) r.emplace_or_replace<MeshletPositionsDirty>(entity);
        if (meshes.HasDirtyGroups(record)) r.emplace_or_replace<ClusterLodDirty>(entity);
        if (!record.GroupData.Count) r.emplace_or_replace<ClusterLodDemand>(entity);
    }
}

state::Entity DuplicateLinkedOne(state::Registry &r, state::Entity e) {
    if (!r.all_of<ObjectGeometry>(e)) {
        const auto select_behavior = r.all_of<Selected>(e) ? MeshObjectCreateInfo::SelectBehavior::Additive : MeshObjectCreateInfo::SelectBehavior::None;

        if (const auto *armature = r.try_get<ArmatureObject>(e)) {
            return ::AddArmature(r, armature->Entity, {.Name = std::string{NameStem(GetName(r, e))}, .Transform = ToTransform(*WorldTransformOf(r, e)), .Select = select_behavior});
        }
        return ::AddEmpty(r, {.Name = std::string{NameStem(GetName(r, e))}, .Transform = ToTransform(*WorldTransformOf(r, e)), .Select = select_behavior});
    }

    const auto mesh_entity = r.get<ObjectGeometry>(e).Entity;
    const auto e_new = r.create();
    EmplaceUniqueName(r, e_new, NameStem(GetName(r, e)));
    r.emplace<ObjectGeometry>(e_new, mesh_entity);
    EmplaceObject(r, e_new, ObjectType::Mesh);
    const Transform t_new{ToTransform(*WorldTransformOf(r, e))};
    r.emplace_or_replace<Transform>(e_new, t_new);
    if (const auto *armature_modifier = r.try_get<ArmatureModifier>(e)) r.emplace<ArmatureModifier>(e_new, *armature_modifier);
    if (const auto *bone_attachment = r.try_get<BoneAttachment>(e)) r.emplace<BoneAttachment>(e_new, *bone_attachment);
    if (const auto *weights = r.try_get<const MorphWeightRange>(e)) r.emplace<MorphWeightRange>(e_new, r.Resources.get<GpuBuffers>().MorphWeightBuffer.Clone(weights->Weights), weights->Channels);

    r.emplace<Selected>(e_new);

    return e_new;
}
} // namespace

namespace action::object {
state::Entity CopyGeometry(state::Registry &r, state::Entity geometry) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto id = DrawnStoreId(r, geometry);
    if (!id) return geometry;
    meshes.PlanClone(Mesh{meshes, *id});
    meshes.CommitReserves();
    CloneCopies copies;
    const auto clones = meshes.CloneMeshes(copies, std::vector{*id}, true);
    const auto copy = HasMesh(r, geometry) ? nodes::CopyGraph(r, geometry, clones.front()) : ::AddMeshData(r, clones.front());
    FinishClones(r, copies, clones);
    return copy;
}
state::Entity GraphMeshOf(const state::Registry &r, state::Entity object) {
    const auto *geometry = r.valid(object) && !state::IsDerived(object) ? r.try_get<const ObjectGeometry>(object) : nullptr;
    return geometry && !r.any_of<SubElementOf, BoneIndex>(object) && HasMesh(r, geometry->Entity) ? geometry->Entity : state::Null;
}

void GivePaintedTextures(state::Registry &r, std::span<const state::Entity> meshes, const std::filesystem::path &painted, const std::filesystem::path &before) {
    if (meshes.empty()) return;
    auto images = gltf::ReadMaterialImages(project::ResolveAsset(r, painted));
    if (!images) return Fail(r, "The painted mesh does not read");
    if (const auto last = before.empty() ? std::nullopt : gltf::ReadMaterialImages(project::ResolveAsset(r, before))) {
        std::vector<state::Entity> gone;
        uint32_t color = InvalidSlot, surface = InvalidSlot;
        for (const auto e : SortedEntities(r.view<const Image>())) {
            const auto &image = r.get<const Image>(e);
            const auto *bytes = std::get_if<std::vector<std::byte>>(&image.Source);
            if (!bytes) continue;
            if (*bytes == last->BaseColor) color = image.Slot, gone.push_back(e);
            else if (*bytes == last->MetallicRoughness) surface = image.Slot, gone.push_back(e);
        }
        const auto materials = GetMaterials(r);
        for (const auto e : SortedEntities(r.view<const Material>())) {
            const auto &value = materials[r.get<const Material>(e).Index];
            if (color != InvalidSlot && value.BaseColorTexture.Slot == color && value.MetallicTexture.Texture.Slot == surface) gone.push_back(e);
        }
        if (!gone.empty()) nodes::Apply(r, nodes::DeleteItems{std::move(gone)});
    }
    const auto drawing = ObjectsDrawing(r, std::array{meshes.front()});
    const auto named = std::ranges::find_if(drawing, [&](state::Entity object) { return !r.all_of<SubElementOf>(object); });
    const std::string stem{named != drawing.end() ? NameStem(GetName(r, *named)) : "Painted"};
    const auto add = [&](std::vector<std::byte> bytes, std::string_view name) { return r.get<const Image>(::AddImage(r, std::move(bytes), MimeType::PNG, std::format("{} {}", stem, name))).Slot; };
    PBRMaterial value{GetMaterials(r)[0]};
    value.BaseColorTexture = {.Slot = add(std::move(images->BaseColor), "Base Color"), .TexCoord = 0u, .Sampling = DefaultColorSampling};
    const TextureInfo surface{.Slot = add(std::move(images->MetallicRoughness), "Metallic Roughness"), .TexCoord = 0u};
    value.MetallicTexture = {.Texture = surface, .Channel = ColorChannel::Blue};
    value.RoughnessTexture = {.Texture = surface, .Channel = ColorChannel::Green};
    value.MetallicFactor = value.RoughnessFactor = 1.f;
    // Draw both sides because a model's mesh has some inward-facing faces.
    value.DoubleSided = 1u;
    const auto material = ::AddMaterial(r, value, stem + " Material");
    r.Resources.get<RenderChanges>().Materials.emplace(material);
    for (const auto mesh : meshes) {
        r.emplace_or_replace<MeshMaterialAssignment>(mesh, 0u, material);
    }
}

void Apply(state::Registry &r, const Action &action) {
    auto &meshes = r.Resources.get<MeshStore>();
    auto begin_translate = [&] { r.emplace_or_replace<StartScreenTransform>(state::Document, TransformGizmo::TransformType::Translate); };
    const auto duplicate = [&](bool linked, bool visibleOnly) {
        if (!CanDuplicate(r, visibleOnly) || (linked && IsBoneEditMode(r))) return;
        const profile::CpuScope scope{linked ? "DuplicateLinked" : "Duplicate"};
        auto entities = SelectedIn(r, visibleOnly);
        std::erase_if(entities, [&](state::Entity e) { return r.all_of<SubElementOf>(e); });
        if (entities.empty()) return;
        const auto has_instance = [&](state::Entity e) { return r.all_of<Instance>(e); };
        // Duplicate selected descendants under their copied parents.
        // Duplicate instances individually with the same subgraph.
        const auto joins_parent = [&](state::Entity e) {
            const auto parent = ParentOrNull(r, e);
            return parent != state::Null && !has_instance(parent) && std::ranges::contains(entities, parent);
        };
        std::vector<std::vector<state::Entity>> groups;
        for (const auto e : entities)
            if (!joins_parent(e)) groups.push_back({e});
        for (const auto e : entities) {
            if (!joins_parent(e)) continue;
            auto root = e;
            while (joins_parent(root)) root = ParentOrNull(r, root);
            std::ranges::find(groups, root, [](const auto &group) { return group.front(); })->push_back(e);
        }
        const auto copied = [&](const std::vector<state::Entity> &group) {
            const auto root = group.front();
            if (has_instance(root)) return false;
            if (group.size() > 1u || r.all_of<usd::ValueClips>(root)) return true;
            if (linked && r.all_of<ArmatureObject>(root)) return false;
            return r.all_of<ObjectKind>(root) && r.get<const ObjectKind>(root).Value != ObjectType::Mesh;
        };
        std::vector<uint32_t> sources, copy_of(groups.size(), InvalidOffset);
        std::vector<MeshCopy> copies_of;
        if (!linked) {
            std::unordered_map<state::Entity, uint32_t> mesh_copies;
            for (uint32_t i = 0u; i < groups.size(); ++i) {
                const auto e = groups[i].front();
                if (has_instance(e) || copied(groups[i]) || !r.all_of<ObjectGeometry>(e)) continue;
                const auto mesh_entity = r.get<ObjectGeometry>(e).Entity;
                if (r.all_of<ObjectExtrasTag>(mesh_entity) || !DrawsMesh(r, mesh_entity)) continue;
                const auto [copy, added] = mesh_copies.try_emplace(mesh_entity, uint32_t(copies_of.size()));
                if (added) {
                    const auto id = *DrawnStoreId(r, mesh_entity);
                    copies_of.push_back({mesh_entity, uint32_t(sources.size())});
                    meshes.PlanClone(Mesh{meshes, id});
                    sources.push_back(id);
                }
                copy_of[i] = copy->second;
            }
            meshes.CommitReserves();
        }
        CloneCopies copies;
        const auto clones = meshes.CloneMeshes(copies, sources, true);
        // Duplicate individual mesh objects before batching other groups.
        std::vector<std::vector<state::Entity>> duplicates(groups.size()), together;
        for (uint32_t i = 0u; i < groups.size(); ++i) {
            const auto src = groups[i].front();
            if (has_instance(src)) {
                duplicates[i] = {AddInstance(r, r.get<const Instance>(src), {.Name = std::string{NameStem(GetName(r, src))}, .Transform = ToTransform(*WorldTransformOf(r, src)), .Select = MeshObjectCreateInfo::SelectBehavior::None})};
            } else if (copied(groups[i])) together.push_back(groups[i]);
            else duplicates[i] = {linked ? DuplicateLinkedOne(r, src) : DuplicateOne(r, src, copy_of[i] == InvalidOffset ? nullptr : &copies_of[copy_of[i]], clones)};
        }
        auto made = DuplicateObjects(r, together, linked);
        auto next = made.begin();
        const bool remap_links = !r.view<const SceneCollection>().empty() || std::ranges::any_of(entities, [&](auto e) { return r.all_of<LightLinks>(e); });
        std::unordered_map<state::Entity, state::Entity> copied_objects;
        for (uint32_t i = 0u; i < groups.size(); ++i) {
            const bool selects = has_instance(groups[i].front()) || copied(groups[i]);
            if (copied(groups[i])) duplicates[i] = std::move(*next++);
            for (size_t m = 0; m < groups[i].size(); ++m) {
                const auto src = groups[i][m], duplicate = duplicates[i][m];
                if (remap_links) copied_objects.emplace(src, duplicate);
                // Preserve parent, local transform and containing subgraph.
                if (const auto parent = ParentOrNull(r, src); m == 0u && parent != state::Null) {
                    ::SetParent(r, duplicate, parent);
                }
                if (!copied(groups[i])) {
                    r.replace<Transform>(duplicate, r.get<const Transform>(src));
                    if (auto *s = r.try_get<const TransformStack>(src)) r.emplace<TransformStack>(duplicate, *s);
                    if (r.all_of<ResetTransform>(src)) r.emplace<ResetTransform>(duplicate);
                    if (const auto *voxels = r.try_get<const FogVoxels>(src)) r.emplace<FogVoxels>(duplicate, *voxels);
                    if (const auto *light = r.try_get<const SceneLight>(src)) {
                        if (light->Type == LightType::Mesh) r.store<SceneLight>(duplicate, *light);
                        if (const auto *assets = r.try_get<const LightAssets>(src)) r.store<LightAssets>(duplicate, *assets);
                        if (const auto *links = r.try_get<const LightLinks>(src)) r.store<LightLinks>(duplicate, *links);
                    }
                    if (const auto *materials = r.try_get<const ObjectMaterialVariants>(src); materials && !materials->Site.empty())
                        r.get_or_emplace<ObjectMaterialVariants>(duplicate).Site = materials->Site;
                    if (auto *sound = r.try_get<const AudioEmitter>(src)) r.emplace_or_replace<AudioEmitter>(duplicate, *sound);
                    if (const auto *v = r.try_get<const Visibility>(src)) r.store<Visibility>(duplicate, *v);
                    if (auto *clips = r.try_get<const AnimationClips>(src)) r.emplace_or_replace<AnimationClips>(duplicate, *clips);
                    if (auto *edit = r.try_get<const UnkeyedPose>(src)) r.emplace_or_replace<UnkeyedPose>(duplicate, *edit);
                }
                if (const auto holder = SubgraphHolding(r, src); holder != state::Null) graph::PlaceInGraph(r, holder, duplicate);
                if (selects) r.emplace_or_replace<Selected>(duplicate);
                if (r.all_of<Active>(src)) {
                    r.remove<Active>(src);
                    r.emplace<Active>(duplicate);
                }
                r.remove<Selected>(src);
            }
        }
        // Remap local sets and their users together. External collections stay shared.
        const auto remap = [&](state::Entity &reference) {
            if (const auto it = copied_objects.find(reference); it != copied_objects.end()) reference = it->second;
        };
        for (const auto src : SortedEntities(r.view<const SceneCollection>())) {
            const auto &set = r.get<const SceneCollection>(src);
            if (!copied_objects.contains(set.Owner)) continue;
            const auto id = r.create();
            copied_objects.emplace(src, id);
            r.emplace<SceneCollection>(id, set);
        }
        for (const auto &[src, duplicate] : copied_objects) {
            if (r.stores<LightLinks>(duplicate)) state::ForEachEntity(r.edit<LightLinks>(duplicate), remap);
            if (r.stores<ObjectMaterialVariants>(duplicate)) state::ForEachEntity(r.edit<ObjectMaterialVariants>(duplicate).Site, remap);
            if (r.stores<SceneCollection>(duplicate)) state::ForEachEntity(r.edit<SceneCollection>(duplicate), remap);
        }
        FinishClones(r, copies, clones);
        begin_translate();
    };
    auto for_each_mesh_target = [&](const Target &target, auto &&fn) {
        ForEachTarget(
            target,
            [&] { return GetActiveMeshEntity(r); },
            [&](auto &&f) {
                // Alt-edit in Properties includes explicitly selected hidden objects.
                auto meshes = SelectedIn(r);
                for (auto &e : meshes) e = GetMeshEntity(r, e);
                SortUnique(meshes);
                for (auto mesh : meshes)
                    if (mesh != state::Null) f(mesh);
            },
            fn
        );
    };
    const auto edit_selection_meshes = [&](Element element) {
        return r.get<const EditMode>(state::Document).Value == element ? mesh::SelectedEditMeshes(r) : std::vector<state::Entity>{};
    };
    const auto append = [&]<typename N>(std::span<const state::Entity> mesh_entities, const N &parameters) {
        for (const auto e : mesh_entities) {
            const auto node = nodes::AppendNode(r, e, graph::KindOf<N>);
            if (node == state::Null) break;
            r.replace<N>(node, parameters);
        }
    };
    const bool valid_creation = std::visit([&](const auto &a) {
        if constexpr (requires { a.Info; }) {
            if (!a.Info || (a.Info->Scene != state::Null && !r.all_of<Scene>(a.Info->Scene))) return false;
            return a.Info->Graph == state::Null || (r.all_of<graph::SubgraphItems>(a.Info->Graph) && graph::GraphRoot(r, a.Info->Graph) == (a.Info->Scene == state::Null ? FrameScene(r) : a.Info->Scene));
        } else return true;
    },
                                           action);
    if (!valid_creation) return action::Fail(r, "The creation scene does not exist");
    std::visit(
        overloaded{
            [&](Delete a) {
                if (!CanDuplicate(r, a.VisibleOnly)) return;
                auto removed = SelectedIn(r, a.VisibleOnly) | std::views::filter([&](state::Entity e) { return !r.all_of<SubElementOf>(e); }) | std::ranges::to<std::vector>();
                SortUnique(removed);
                Destroy(r, removed);
            },
            [&](Duplicate a) { duplicate(false, a.VisibleOnly); },
            [&](DuplicateLinked a) { duplicate(true, a.VisibleOnly); },
            [&](const Instantiate &a) {
                if (!IsSceneSubgraph(r, a.Subgraph)) return Fail(r, "Choose a scene subgraph to instance");
                AddInstance(r, {.Base = {a.Subgraph}}, {.Name = std::string{NameStem(GetName(r, a.Subgraph))}});
            },
            [&](const SetVisible &a) {
                ForEachObjectTarget(r, a.Target, [&](state::Entity e) {
                    if (!r.all_of<ObjectKind>(e) || r.all_of<SubElementOf>(e)) return;
                    if (a.Visible != LocallyVisible(r, e)) r.store<Visibility>(e, Visibility{a.Visible});
                });
            },
            [&](const ShadeSelected &a) { append(r.get<const SelectionFlags>(state::Document).Meshes, graph::Shade{a.Mode, a.Angle}); },
            [&](const SetSelectedSharp &a) { append(edit_selection_meshes(a.Element), graph::MarkSharp{a.Sharp}); },
            [&](ParentToActive) {
                const auto active = FindActiveEntity(r);
                if (!VisibleInViewport(r, active)) return;
                std::vector<state::Entity> targets;
                for (const auto e : SelectedIn(r, true)) {
                    if (e == active) continue;
                    if (ParentCycle(r, e, active)) return Fail(r, "Loop in parents");
                    targets.push_back(e);
                }
                SortUnique(targets);
                const auto owned = r.view<const BodyPoseCache>() | std::ranges::to<std::vector>();
                if (SetParentKeepWorld(r, targets, active, owned)) return Fail(r, "Cannot preserve world transforms under a collapsed parent");
            },
            [&](const ClearParent &a) {
                std::vector<state::Entity> targets;
                ForEachObjectTarget(r, a.Target, [&](state::Entity e) {
                    if (r.valid(e) && ParentOrNull(r, e) != state::Null) targets.push_back(e); }, true);
                SortUnique(targets);
                for (const auto e : targets) ::SetParent(r, e, state::Null);
            },
            [&](const SetParent &a) {
                if (!r.all_of<ObjectKind>(a.Entity) || !r.all_of<ObjectKind>(a.Parent) || r.any_of<SubElementOf, BoneIndex>(a.Entity) || r.any_of<SubElementOf, BoneIndex>(a.Parent)) return action::Fail(r, "Parenting requires two scene objects");
                if (ParentCycle(r, a.Entity, a.Parent)) return Fail(r, "Loop in parents");
                if (SetParentKeepWorld(r, std::array{a.Entity}, a.Parent, r.view<const BodyPoseCache>() | std::ranges::to<std::vector>())) return Fail(r, "Cannot preserve world transform under a collapsed parent");
            },
            [&](RequestRig) { graph::RequestRig(r, FindActiveEntity(r)); },
            [&](RequestSkin) {
                const auto armature = FindActiveEntity(r);
                if (armature != state::Null)
                    for (const auto object : SelectedIn(r)) graph::RequestRig(r, object, armature);
            },
            [&](const ApplyRig &a) {
                if (!graph::TakesRig(r, a.Object)) return Fail(r, "Rigging takes a mesh object that has no armature");
                const auto rig = gltf::ReadRig(project::ResolveAsset(r, a.Path));
                if (!rig || rig->Names.empty()) return Fail(r, "The rig does not read");
                const auto mesh = GraphMeshOf(r, a.Object);
                if (!AppendSkin(r, mesh, a.Path)) return;

                const auto owned = r.view<const BodyPoseCache>() | std::ranges::to<std::vector>();
                const auto world = ComposeTransform(r, a.Object, state::Null, owned);
                const auto parent = ParentOrNull(r, a.Object);
                const auto data = r.create();
                r.emplace<Armature>(data, RigArmature(*rig));
                const auto armature = ::AddArmature(r, data, ObjectCreateInfo{.Name = std::format("{} Armature", NameStem(GetName(r, a.Object))), .Select = MeshObjectCreateInfo::SelectBehavior::None});
                OffsetLocal(r, armature, world);
                if (const auto *membership = r.try_get<const SceneMembership>(a.Object)) r.replace<SceneMembership>(armature, SceneMembership{*membership});
                if (parent != state::Null) SetParentKeepWorld(r, std::array{armature}, parent, owned);
                Bind(r, a.Object, data, armature, 0u);
            },
            [&](const ApplySkin &a) {
                if (!graph::TakesSkin(r, a.Object, a.Armature)) return Fail(r, "Skinning takes a mesh object that has no armature, and an armature");
                const auto rig = gltf::ReadRig(project::ResolveAsset(r, a.Path));
                const auto mesh = GraphMeshOf(r, a.Object);
                const auto data = r.get<const ArmatureObject>(a.Armature).Entity;
                const auto bones = r.get<const Armature>(data).Bones.size();
                if (!rig || rig->Names.size() != bones) return Fail(r, "The skin's joints are not the armature's bones");
                std::vector<uint32_t> bone_of(bones);
                for (uint32_t bone = 0u; bone < bones; ++bone) {
                    const auto joint = std::ranges::find(rig->Names, std::to_string(bone));
                    if (joint == rig->Names.end()) return Fail(r, "The skin's joints are not the armature's bones");
                    bone_of[size_t(joint - rig->Names.begin())] = bone;
                }
                if (!AppendSkin(r, mesh, a.Path, *a.Bind)) return;
                uint32_t slot{};
                r.patch<Armature>(data, [&](Armature &armature) { slot = AddSkin(armature, bone_of, std::format("{} Skin", NameStem(GetName(r, a.Object))), ToMatrix(*a.Bind)); });
                Bind(r, a.Object, data, a.Armature, slot);
            },
            [&](const PaintFromImage &a) {
                const auto mesh = GraphMeshOf(r, a.Object);
                if (mesh == state::Null) return Fail(r, "A mesh object is painted");
                const auto added = AddImageFile(r, a.Path);
                if (!added) return Fail(r, added.error());
                const auto owner = nodes::DisplayedGraph(r, mesh);
                if (owner == state::Null) return;
                nodes::Apply(r, nodes::AddNode{owner, nodes::OpNode{"documentimage"}});
                const auto image = r.get<const graph::GraphNodes>(owner).Last;
                nodes::Apply(r, nodes::SetOpInput{image, "in", std::make_unique<nodes::OpInputValue>(ImageRead{*added, true})});
                const auto drawn = DrawnStoreId(r, mesh);
                if (drawn && r.Resources.get<const MeshStore>().FindTexcoords(*drawn, UvSetName(0)) == InvalidOffset) nodes::AppendNode(r, mesh, graph::KindOf<graph::Unwrap>);
                const auto paint = nodes::AppendNode(r, mesh, graph::KindOf<graph::MeshToTexture>);
                if (paint == state::Null) return;
                nodes::Apply(r, nodes::Link{owner, image, graph::InputCountOf(r, image), paint, 1u});
            },
            [&](const AddEmpty &a) {
                auto info = *a.Info;
                if (a.Sound && info.Name.empty()) info.Name = "Sound";
                const auto e = ::AddEmpty(r, info);
                if (a.Sound) r.emplace<AudioEmitter>(e, AudioEmitter{.Start = animation::CurrentSeconds(r)});
                if (info.BeginTranslate) begin_translate();
            },
            [&](const AddArmature &a) {
                const auto entity = ::AddArmature(r, state::Null, *a.Info);
                graph::PlaceInGraph(r, a.Info->Graph, entity);
                if (a.Info->BeginTranslate) begin_translate();
            },
            [&](const AddCamera &a) { ::AddCamera(r, *a.Info, Defaults::Camera); if (a.Info->BeginTranslate) begin_translate(); },
            [&](const AddLight &a) { if (a.Type == LightType::Mesh) return; ::AddLight(r, *a.Info, Defaults::MakeLight(a.Type)); if (a.Info->BeginTranslate) begin_translate(); },
            [&](const AddMeshPrimitive &a) {
                ::AddMeshPrimitive(r, a.Parameters, *a.Info);
                if (a.Info->BeginTranslate) begin_translate();
            },
            [&](const AddVolumeBox &a) {
                ::AddVolumeBox(r, *a.Info);
                if (a.Info->BeginTranslate) begin_translate();
            },
            [&](const ImportMesh &a) { RequestImportMesh(r, a.Path, *a.Info); },
            [&]<typename T>(const UpdateMaterial<T> &a) {
                const auto *material = r.valid(a.Material) ? r.try_get<const Material>(a.Material) : nullptr;
                if (!material) return Fail(r, "The material does not exist");
                auto &records = r.Resources.get<MaterialRecords>();
                records.GetMutableSpan<PBRMaterial>({material->Index, 1}).front().DisplayFallback = 0;
                records.Update(std::as_bytes(std::span{&a.Value, 1}), uint64_t(material->Index) * sizeof(PBRMaterial) + a.Offset);
                if constexpr (std::same_as<T, SurfaceModel>) r.Resources.get<graph::GraphChanges>().Pages.emplace(a.Material);
                r.Resources.get<RenderChanges>().Materials.emplace(a.Material);
                // Present unsigned texture slot fields as references on the document page.
                if constexpr (std::same_as<T, uint32_t>) r.Resources.get<graph::GraphChanges>().Pages.emplace(state::Document);
            },
            [&](const SetTextureUv &a) { Apply(r, UpdateMaterial<uint16_t>{a.Material, a.Offset, uint16_t(InternTextureUv(r, a.Name))}); },
            [&](const AddMaterial &a) {
                const auto entity = ::AddMaterial(r, PBRMaterial{GetMaterials(r)[0]}, std::format("Material {}", r.view<const Material>().size() + 1u));
                r.Resources.get<RenderChanges>().Materials.emplace(entity);
                if (!a.PrimitiveIndex) return ::Select(r, entity);
                for_each_mesh_target(a.Target, [&](state::Entity e) { r.emplace_or_replace<MeshMaterialAssignment>(e, *a.PrimitiveIndex, entity); });
            },
            [&](const AddImage &a) {
                if (a.Sequence) {
                    auto pattern = graph::SequencePattern(a.Path, a.Tiled);
                    if (!pattern) return Fail(r, pattern.error());
                    const auto name = pattern->filename().string();
                    auto ref = project::AssetReference(r, *pattern).string();
                    if (a.Replace != state::Null) {
                        if (!r.valid(a.Replace) || !r.all_of<Image>(a.Replace)) return;
                        r.patch<Image>(a.Replace, [&](Image &image) {image.Source=std::move(ref);image.Name=name; });
                        return;
                    }
                    return ::Select(r, ::AddImage(r, std::move(ref), MimeType::None, name));
                }
                const auto image = AddImageFile(r, a.Path);
                if (!image) return Fail(r, image.error());
                ::Select(r, *image);
            },
            [&](const SetUdim &a) {
                const auto *set = r.try_get<const Udim>(a.Set);
                if (a.Set != state::Null && (!set || !r.valid(a.Set))) return;
                if (a.Tile && (!set || !set->Tiles.contains(a.Tile))) return;
                const auto image = a.Tile ? AddImageFile(r, a.Path, true) : graph::LinkUdim(r, a.Path, a.Set);
                if (!image) return Fail(r, image.error());
                if (a.Tile) {
                    const auto old = set->Tiles.at(a.Tile);
                    r.patch<Udim>(a.Set, [&](Udim &edited) { edited.Tiles.at(a.Tile) = *image; });
                    return r.destroy(old);
                }
                if (a.Set == state::Null) ::Select(r, *image);
            },
            [&](const SetMaterialSlotSelection &a) {
                for_each_mesh_target(a.Target, [&](state::Entity e) { r.emplace_or_replace<MeshMaterialSlotSelection>(e, a.PrimitiveIndex); });
            },
            [&](const SetMaterialAssignment &a) {
                for_each_mesh_target(a.Target, [&](state::Entity e) { r.emplace_or_replace<MeshMaterialAssignment>(e, a.PrimitiveIndex, a.Material); });
            },
            [&](const EditPlanes &a) {
                const auto time = animation::CurrentSeconds(r);
                const auto *current = r.try_get<const CameraPlanes>(a.Camera);
                if ((a.Operation == EditPlanes::Set || a.Operation == EditPlanes::Remove) && (!current || a.Index >= current->At(time).A.size())) return;
                auto *local = r.try_edit<CameraPlanes>(a.Camera);
                auto &planes = local ? *local : r.store<CameraPlanes>(a.Camera, current ? *current : CameraPlanes{});
                if (a.Operation == EditPlanes::ToggleKey) {
                    if (auto key = planes.Keys.find(time); key != planes.Keys.end()) {
                        if (planes.Keys.size() == 1) planes.Default = std::move(key->second);
                        planes.Keys.erase(key);
                    } else planes.Key(time);
                } else {
                    auto &list = planes.Keys.empty() ? planes.Default : planes.Key(time);
                    if (a.Operation == EditPlanes::Add) list.push_back({0, 1, 0, 0});
                    else if (a.Operation == EditPlanes::Remove) list.erase(list.begin() + a.Index);
                    else list[a.Index] = a.Value;
                }
                if (planes.Default.empty() && planes.Keys.empty() && r.BaseOf(a.Camera) == state::Null) r.remove<CameraPlanes>(a.Camera);
                else if (local) r.patch<CameraPlanes>(a.Camera);
            },
            [&](const AddOutput &a) {
                const auto parent = OutputId(r, a.Parent);
                const auto kind = a.Kind;
                if (size_t(kind) >= std::size(OutputTypes) || a.Channel >= OutputChannel::Count) return Fail(r, "Invalid output kind or source");
                if (parent != state::Null) {
                    const auto actual = r.get<const OutputDefinition>(parent).Kind;
                    const auto expected = kind == OutputKind::Variable ? OutputKind::Product : OutputKind::Settings;
                    if (kind == OutputKind::Settings || actual != expected) return Fail(r, "Invalid output parent " + a.Parent);
                }
                if (!a.Parent.empty() && parent == state::Null) return Fail(r, "Missing output " + a.Parent);
                OutputDefinition out{.Kind = kind};
                std::string leaf{OutputTypes[size_t(kind)].substr(6)};
                if (kind == OutputKind::Variable) {
                    const auto &preset = RenderVarPresets[size_t(a.Channel)];
                    leaf = preset.Leaf;
                    if (a.Channel == OutputChannel::Primvar) out.SourceType = "primvar";
                    out.SourceName = preset.Source;
                    out.DataType = preset.Type;
                }
                if (kind == OutputKind::Pass && parent != state::Null) out.Source = std::vector{a.Parent};
                if (a.Copy != state::Null) {
                    const auto *copy = r.valid(a.Copy) ? r.try_get<const OutputDefinition>(a.Copy) : nullptr;
                    if (!copy || copy->Kind != kind) return Fail(r, "Invalid copy source");
                    out = *copy;
                    leaf = copy->Path.substr(copy->Path.rfind('/') + 1);
                }
                std::set<std::string> used;
                for (auto [_, item] : r.view<const OutputDefinition>().each()) used.insert(item.Path);
                for (auto [_, kept] : r.view<const usd::KeptPrims>().each())
                    for (const auto &[path, prim] : kept.Prims) used.insert(path);
                for (auto e : r.view<const ObjectKind>(state::Documents, state::Exclude<SubElementOf>)) used.insert(usd::PrimPathOf(r, e));
                const auto base = "/Render/" + leaf;
                out.Path = base;
                for (unsigned i = 2; used.contains(out.Path); ++i) out.Path = base + std::to_string(i);
                const auto id = r.create();
                r.emplace<OutputDefinition>(id, out);
                if (kind == OutputKind::Pass) r.emplace<PassCollections>(id);
                else if (parent != state::Null) {
                    auto links = OutputTargets(r, r.get<const OutputDefinition>(parent).Links);
                    if (a.Copy == state::Null) links.push_back(out.Path);
                    else std::ranges::replace(links, r.get<const OutputDefinition>(a.Copy).Path, out.Path);
                    r.patch<OutputDefinition>(parent, [&](auto &p) { p.Links = std::move(links); });
                }
                r.get_or_emplace<RenderOutputs>(state::Document);
                r.patch<RenderOutputs>(state::Document);
            },
            [&](const EditOutput &a) {
                const auto e = OutputId(r, a.Path);
                if (e == state::Null) return Fail(r, "Missing output " + a.Path);
                const auto &old = r.get<const OutputDefinition>(e);
                const auto &path = a.Value ? a.Value->Path : a.Path;
                if (a.Value && old.Kind != a.Value->Kind) return Fail(r, "Cannot change the type of " + a.Path);
                const bool redraw = !a.Value || old.Fields != a.Value->Fields || old.Instantaneous != a.Value->Instantaneous || old.Source != a.Value->Source || old.Links != a.Value->Links || old.Camera != a.Value->Camera || old.Field() != a.Value->Field();
                auto replacement = a.Value ? *a.Value : OutputDefinition{};
                if (!a.Value || path != a.Path) {
                    if (a.Value && (path.substr(0, path.rfind('/')) != a.Path.substr(0, a.Path.rfind('/')) || path.ends_with('/') || usd::PrimName(path.substr(path.rfind('/') + 1)) != path.substr(path.rfind('/') + 1) || OutputAt(r, path))) return Fail(r, "Invalid or duplicate output name");
                    const auto targets = [&](const std::string &p) { return p == a.Path || p.starts_with(a.Path + ".") || p.starts_with(a.Path + "/"); };
                    const auto references = [&](const auto &links) { return links && std::ranges::any_of(*links, targets); };
                    const auto refers = [&](const OutputDefinition &def) {
                        return references(def.Source) || references(def.Links) || references(def.Camera);
                    };
                    const auto redirect = [&](OutputDefinition &def) {
                        for (auto *links : {&def.Source, &def.Camera, &def.Links})
                            if (*links)
                                for (auto &target : **links)
                                    if (targets(target)) target.replace(0, a.Path.size(), path);
                    };
                    const bool active = r.get<const RenderOutputs>(state::Document).Active == a.Path;
                    bool used = active;
                    std::vector<state::Entity> users, retained;
                    for (auto [id, def] : r.view<const OutputDefinition>().each()) {
                        if (id != e && def.Path.starts_with(a.Path + "/")) return Fail(r, "Output has children");
                        if (id != e && refers(def)) users.push_back(id);
                    }
                    for (auto object : r.view<const ObjectKind>(state::Documents, state::Exclude<SubElementOf>)) {
                        const auto site = usd::PrimPathOf(r, object);
                        if (site == path || site.starts_with(a.Path + "/")) return Fail(r, "A scene object occupies this site");
                    }
                    if (r.all_of<PassCollections>(e))
                        for (auto role : PassRoles) used |= CollectionUsers(r, {e, role}).Count() != 0;
                    for (auto [id, kept] : r.view<const usd::KeptPrims>().each()) {
                        bool edit = false;
                        for (const auto &[p, prim] : kept.Prims) {
                            if ((a.Value && p == path) || p.starts_with(a.Path + "/")) return Fail(r, "A retained prim occupies this site");
                            for (const auto &[_, prop] : prim.Properties)
                                if (std::ranges::any_of(prop.Targets, targets)) used = edit = true;
                        }
                        bool dormant = false;
                        kept.ForEachBranch([&](const auto &, const usd::VariantBranch &branch) {
                            for (const auto &[site, def] : branch.Outputs) {
                                dormant |= site == a.Path || site == path;
                                if (refers(def)) used = edit = true;
                            }
                        });
                        if (dormant) return Fail(r, "This output is shared by inactive variants");
                        if (edit || e == id) retained.push_back(id);
                    }
                    if (!a.Value && (used || !users.empty())) return Fail(r, "Unlink " + path + " from all users before deleting it");
                    if (a.Value) {
                        redirect(replacement);
                        for (auto id : users) r.patch<OutputDefinition>(id, redirect);
                        for (auto id : retained) r.patch<usd::KeptPrims>(id, [&](auto &data) {
                            if (auto node = data.Prims.extract(a.Path); node) {
                                node.key() = path;
                                data.Prims.insert(std::move(node));
                            }
                            for (auto &[_, prim] : data.Prims)
                                for (auto &[key, prop] : prim.Properties)
                                    for (auto &target : prop.Targets)
                                        if (targets(target)) target.replace(0, a.Path.size(), path);
                            data.ForEachBranch([&](const auto &, usd::VariantBranch &branch) {
                                for (auto &[site, def] : branch.Outputs) redirect(def);
                            });
                        });
                        if (active) r.patch<RenderOutputs>(state::Document, [&](auto &outputs) { outputs.Active = path; });
                    }
                    for (auto [id, set] : r.view<const SceneCollection>().each())
                        if (set.Site == a.Path) {
                            if (!a.Value) return Fail(r, "Remove collections on " + path + " first");
                            r.patch<SceneCollection>(id, [&](auto &s) { s.Site = path; });
                        }
                }
                if (a.Value) r.replace<OutputDefinition>(e, std::move(replacement));
                else r.destroy(e);
                if (redraw) r.patch<RenderOutputs>(state::Document);
            },
            [&](const SetActiveOutput &a) {
                const auto *out = OutputAt(r, a.Path);
                if (!a.Path.empty() && (!out || out->Kind != OutputKind::Settings)) return Fail(r, "Missing settings " + a.Path);
                if (r.all_of<RenderOutputs>(state::Document)) r.patch<RenderOutputs>(state::Document, [&](auto &outputs) { outputs.Active = a.Path; });
            },
            [&](const PatchFields<FogVoxels, float> &a) {
                if (r.valid(a.Entity)) r.emplace_or_replace<FogVoxels>(a.Entity, a.Value);
            },
            [&](const SetProjection &a) {
                ForEachObjectTarget(r, a.Target, [&](state::Entity e) {
                    if (!r.all_of<CameraOptics>(e)) return;
                    auto c = r.get<const CameraOptics>(e);
                    if (bool(c.Parallel) == a.Orthographic) return;
                    const auto *clips = r.try_get<const AnimationClips>(e);
                    const bool keyed = clips && std::ranges::any_of(clips->Clips, [](const auto &clip) {
                                           return std::ranges::any_of(clip.Channels, [](const auto &ch) { return ch.Target.Component == state::Key<CameraOptics>() && ch.Target.Offset < offsetof(CameraOptics, NearClip); });
                                       });
                    if (!keyed && !r.get<const Animations>(state::Document).Record) {
                        const float distance = std::max(Length(WorldTransformOf(r, e)->P), 1.f);
                        const float f = std::max(c.FocalLength(), 1.e-8f);
                        const float factor = a.Orthographic ? distance / f : f / distance;
                        c.HalfHeight *= factor;
                        if (c.Angular) c.Lens = 2.f * std::atan(c.HalfHeight / f);
                        else c.Horizontal *= factor;
                        c.ShiftX *= factor;
                        c.ShiftY *= factor;
                    }
                    c.Parallel = a.Orthographic;
                    r.store<CameraOptics>(e, c);
                });
            },
            [&](const SetMeshLight &a) {
                ForEachObjectTarget(r, a.Target, [&](auto e) {
                    const auto *kind = r.try_get<const ObjectKind>(e);
                    if (!kind || kind->Value != ObjectType::Mesh || r.BaseOf(e) != state::Null || r.all_of<SceneLight>(e) == a.Enabled) return;
                    if (a.Enabled) {
                        const auto *geometry = r.try_get<const ObjectGeometry>(e);
                        if (!geometry || !HasMesh(r, geometry->Entity) || !GetMesh(r, geometry->Entity).FaceCount()) return;
                        r.store<SceneLight>(e, SceneLight{.Type = LightType::Mesh, .Normalize = 0});
                    } else {
                        if (CollectionUsers(r, {e, CollectionRole::Receivers}).Count() || CollectionUsers(r, {e, CollectionRole::Casters}).Count())
                            return Fail(r, "Remove references to this mesh light’s receiver and shadow collections first.");
                        animation::RemoveLightChannels(r, e);
                        usd::RemoveMeshLight(r, e);
                        r.remove<SceneLight, LightAssets, LightLinks>(e);
                    }
                });
            },
            [&](const SetLightType &a) {
                if (a.Type == LightType::Mesh) return;
                ForEachComponentTarget<SceneLight>(r, a.Target, [&](auto e) {
                    if (r.get<const SceneLight>(e).Type == LightType::Mesh) return;
                    r.patch<SceneLight>(e, [&](auto &light) { Defaults::SetLightType(light, a.Type); });
                });
            },
        },
        action
    );
}
} // namespace action::object
