#include "ProcessEvents.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "mesh/Neighborhood.h"
#include "mesh/SelectedChains.h"
#include "metal/Gpu.h"
#include "physics/ColliderUpdate.h"
#include "render/RenderStores.h"
#include "render/SceneUpdates.h"

#include "Profile.h"
#include "TransformMath.h"
#include "animation/AnimationChanges.h"
#include "animation/Clips.h"
#include "animation/Evaluate.h"
#include "animation/Keying.h"
#include "animation/MorphWeights.h"
#include "armature/Armature.h"
#include "armature/ArmatureChanges.h"
#include "armature/ArmatureComponents.h"
#include "audio/AudioSamples.h"
#include "audio/SoundVertexChanges.h"
#include "audio/SoundVertices.h"
#include "editor/AudioIntegration.h"
#include "graph/AudioGraphs.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "graph/MeshVolumes.h"
#include "graph/ModelResults.h"
#include "mesh/MeshChanges.h"
#include "mesh/Primitives.h"
#include "numeric/Angles.h"
#include "object/ObjectOps.h"
#include "physics/PhysicsChanges.h"
#include "physics/PhysicsSystem.h"
#include "physics/PhysicsTypes.h"
#include "render/ClusterLodRepair.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/MaterialComponents.h"
#include "render/MeshletBoundsRefit.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "render/Textures.h"
#include "scene/Instance.h"
#include "scene/SceneChanges.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionChanges.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "timeline/Timeline.h"
#include "usd/Kept.h"
#include "viewport/FrameState.h"
#include "viewport/InteractionComponents.h"
#include "viewport/RenderExtent.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportChanges.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportEvents.h"
#include "volume/FogVoxels.h"

using state::On;

using std::ranges::to;
using std::views::iota;

namespace {
using namespace he;

vec3 ComputeElementWorldPosition(const state::Registry &r, state::Entity object_entity, Element element, uint32_t handle, bool canonical) {
    const auto mesh = GetMesh(r, r.get<ObjectGeometry>(object_entity).Entity);
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &pipelines = GetMeshPipelines(r);
    const auto id = mesh.GetStoreId();
    std::vector<uint32_t> vertices;
    if (element == Element::Vertex) {
        vertices.push_back(canonical ? handle : *mesh.VertexAt(handle));
    } else if (element == Element::Edge) {
        const std::array edge{canonical ? handle : *mesh.EdgeAt(handle)};
        const auto ends = SelectedEdgeFacts(meshes, pipelines, id, edge, {}).front();
        vertices = {ends.From, ends.To};
    } else {
        const std::array face{canonical ? handle : *mesh.FaceAt(handle)};
        for (const auto &corner : FaceCorners(meshes, pipelines, id, face).Items) vertices.push_back(corner.Vertex);
    }
    vec3 center{};
    for (const auto &position : VertexPositions(meshes, id, vertices)) center += position;
    return TransformPoint(*WorldTransformOf(r, object_entity), vertices.empty() ? center : center / float(vertices.size()));
}

void SetEditMode(state::Registry &r, Element mode) {
    const auto current_mode = r.get<const EditMode>(state::Document).Value;
    if (current_mode == mode) return;

    std::vector<state::Entity> editing;
    if (r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit) {
        for (const auto mesh_entity : r.get<const SelectionFlags>(state::Document).Meshes) {
            if (r.all_of<MeshElementSelection>(mesh_entity)) editing.emplace_back(mesh_entity);
        }
    }
    r.patch<EditMode>(state::Document, [mode](auto &edit_mode) { edit_mode.Value = mode; });
    ConvertElementSelections(r, editing, mode);
    for (const auto mesh_entity : editing) action::nodes::CaptureActiveSelection(r, mesh_entity);
}

// Mode switches and box selection record the resulting selection in the node under edit.
void ApplyPendingRequests(state::Registry &r) {
    if (const auto *pending = r.try_get<const PendingSetEditMode>(state::Document)) {
        const auto mode = pending->Mode;
        r.remove<PendingSetEditMode>(state::Document);
        SetEditMode(r, mode);
    }
    if (const auto *pending = r.try_get<PendingImportMesh>(state::Document)) {
        const auto path = pending->Path;
        const auto info = pending->Info;
        r.remove<PendingImportMesh>(state::Document);
        if (const auto imported = ImportMesh(r, path, info); !imported) action::Fail(r, imported.error());
    }
    if (const auto *pending = r.try_get<const PendingBoxSelect>(state::Document)) {
        const auto viewport = pending->Viewport;
        PrepareSelectionViewport(r, viewport);
        const auto extent = RenderExtentPx(r, viewport);
        const auto box_px = std::pair{SelectionPixel(vec2{extent.x, extent.y}, pending->Box.first), SelectionPixel(vec2{extent.x, extent.y}, pending->Box.second)};
        const bool additive = pending->Additive;
        r.remove<PendingBoxSelect>(state::Document);

        const auto &interaction = r.get<const Interaction>(state::Document);
        const bool element_mode = interaction.Mode == InteractionMode::Edit && !IsBoneEditMode(r);
        if (additive && !r.all_of<AdditiveBoxSelectBaseline>(state::Document)) {
            auto &baseline = r.emplace<AdditiveBoxSelectBaseline>(state::Document);
            if (interaction.Mode == InteractionMode::Pose || IsBoneEditMode(r)) {
                for (const auto e : r.view<BoneSelection>()) baseline.BoneSelections.emplace_back(e, r.get<BoneSelection>(e));
            } else if (!element_mode) {
                for (const auto e : r.view<Selected>()) baseline.SelectedEntities.emplace_back(e);
                for (const auto [e, selection] : r.view<const PlacementSelection>().each()) baseline.Placements.emplace(e, selection.Placements);
            }
        }
        if (element_mode) {
            const auto ranges = GetElementRangesForSelected(r);
            if (!additive) {
                for (const auto &range : ranges) r.remove<MeshActiveElement>(range.MeshEntity);
            }
            RunBoxSelectElements(r, viewport, ranges, r.get<const EditMode>(state::Document).Value, box_px, additive);
            for (const auto &range : ranges) action::nodes::CaptureActiveSelection(r, range.MeshEntity);
        } else {
            const bool bone_mode = interaction.Mode == InteractionMode::Pose || IsBoneEditMode(r);
            const auto hits = ResolveHits(r, RunBoxSelect(r, viewport, box_px), bone_mode, true);
            const auto *baseline = additive ? r.try_get<const AdditiveBoxSelectBaseline>(state::Document) : nullptr;
            std::unordered_map<state::Entity, uint32_t> target;
            if (bone_mode) {
                std::vector<std::pair<state::Entity, BoneSelection>> parts;
                if (baseline) {
                    for (const auto &[e, sel] : baseline->BoneSelections) {
                        if (!r.valid(e) || !target.emplace(e, uint32_t(parts.size())).second) continue;
                        parts.emplace_back(e, sel);
                    }
                }
                for (const auto &hit : hits) {
                    const auto sel = BoneSelection::From(std::get<BoneHit>(hit).Part);
                    if (const auto [at, added] = target.emplace(HitEntity(hit), uint32_t(parts.size())); !added) {
                        auto &part = parts[at->second].second;
                        part = additive ? part | sel : sel;
                    } else {
                        parts.emplace_back(HitEntity(hit), sel);
                    }
                }
                std::vector<state::Entity> deselected;
                for (const auto e : r.view<const BoneSelection>()) {
                    if (!target.contains(e)) deselected.emplace_back(e);
                }
                for (const auto e : deselected) r.remove<BoneSelection>(e);
                for (const auto &[e, sel] : parts) {
                    const auto *current = r.try_get<const BoneSelection>(e);
                    if (!current) r.emplace<BoneSelection>(e, sel);
                    else if (*current != sel) r.replace<BoneSelection>(e, sel);
                }
            } else {
                // GPU box results arrive after Apply and update selection directly.
                // Preserve the active placement when replacing the placement selection.
                std::map<state::Entity, std::set<uint32_t>> placements;
                std::vector<state::Entity> targets;
                const auto add = [&](state::Entity e) {
                    if (target.emplace(e, uint32_t(targets.size())).second) targets.push_back(e);
                };
                if (baseline) {
                    for (const auto e : baseline->SelectedEntities) {
                        if (r.valid(e)) add(e);
                    }
                    for (const auto &[e, selected] : baseline->Placements) {
                        if (r.valid(e)) placements.emplace(e, selected);
                    }
                }
                for (const auto &hit : hits) {
                    if (const auto *placement = std::get_if<PlacementHit>(&hit)) placements[placement->Entity.Value].insert(placement->Placement);
                    else add(HitEntity(hit));
                }
                std::vector<state::Entity> deselected;
                for (const auto e : r.view<const Selected>()) {
                    if (!target.contains(e)) deselected.emplace_back(e);
                }
                for (const auto e : deselected) r.remove<Selected>(e);
                for (const auto e : targets) {
                    if (!r.all_of<Selected>(e)) r.emplace<Selected>(e);
                }
                for (const auto e : r.view<const PlacementSelection>()) placements.try_emplace(e);
                for (auto &[e, selected] : placements) {
                    const auto *current = r.try_get<const PlacementSelection>(e);
                    const auto active = current ? current->Active : InvalidOffset;
                    if (selected.empty() && active == InvalidOffset) r.remove<PlacementSelection>(e);
                    else if (!current) r.emplace<PlacementSelection>(e, std::move(selected), active);
                    else if (current->Placements != selected) r.replace<PlacementSelection>(e, std::move(selected), active);
                }
            }
        }
    }
}

// Bone constraints require world transforms.
bool HasBoneConstraint(const state::Registry &r, const ArmatureObject &arm_obj) {
    return std::ranges::any_of(arm_obj.BoneEntities, [&](state::Entity b) {
        const auto *constraints = r.try_get<const BoneConstraints>(b);
        return constraints && !constraints->Stack.empty();
    });
}

// Return the bones' armature objects in sorted order.
// A restore can change a base's kind before republication and temporarily leave a placed bone without an armature.
std::vector<state::Entity> ArmaturesOf(const state::Registry &r, const state::DirtySet &bones) {
    std::vector<state::Entity> armatures;
    for (const auto b : bones) {
        if (const auto *armature = r.try_get<const SubElementOf>(b); armature && r.all_of<BoneIndex>(b)) armatures.push_back(armature->Parent);
    }
    SortUnique(armatures);
    return armatures;
}

// Return the armature objects for which this call created missing pose state.
std::vector<state::Entity> CreatePoseStates(state::Registry &r) {
    std::vector<state::Entity> created;
    for (const auto [arm_obj_entity, arm_obj] : r.view<const ArmatureObject>().each()) {
        const auto *armature = r.try_get<const Armature>(arm_obj.Entity);
        if (!armature || armature->Bones.empty() || r.all_of<ArmaturePoseState>(arm_obj_entity)) continue;
        r.emplace<ArmaturePoseState>(arm_obj_entity, ArmaturePoseState{.BonePoseWorld = std::vector<mat4>(armature->Bones.size(), I4)});
        created.emplace_back(arm_obj_entity);
    }
    return created;
}

// Derive poses from rest, applying deltas and constraints outside Edit mode.
// Return true if any bone's world pose changed.
bool PoseBones(state::Registry &r, state::Entity arm_obj_entity, bool edit_mode) {
    const auto &arm_obj = r.get<const ArmatureObject>(arm_obj_entity);
    const auto &armature = r.get<const Armature>(arm_obj.Entity);
    auto &pose_state = r.edit<ArmaturePoseState>(arm_obj_entity);
    const mat4 armature_world_inv = HasBoneConstraint(r, arm_obj) ? Inverse(ToMatrix(*WorldTransformOf(r, arm_obj_entity))) : I4;
    pose_state.BonePoseWorld.resize(armature.Bones.size(), I4);
    bool changed = false;
    for (uint32_t i = 0; i < arm_obj.BoneEntities.size(); ++i) {
        const auto b = arm_obj.BoneEntities[i];
        const auto &rest = armature.Bones[i].RestLocal;
        const uint32_t parent = armature.Bones[i].ParentIndex;
        const mat4 parent_pose_world = parent == InvalidBoneIndex ? I4 : pose_state.BonePoseWorld[parent];
        const auto local = edit_mode ? rest : [&] {
            const auto posed = ComposeWithDelta(rest, r.get<const BoneDelta>(b).Value);
            const auto *constraints = r.try_get<const BoneConstraints>(b);
            return constraints ? ApplyBoneConstraints(r, *constraints, posed, parent_pose_world, armature_world_inv) : posed;
        }();
        const Transform pose{local.P, local.R, rest.S};
        // Compare bits to reproduce signed zeros exactly on a cold open.
        if (const auto *current = r.try_get<const PosedLocal>(b); !current) r.emplace<PosedLocal>(b, pose);
        else if (std::memcmp(&current->Value, &pose, sizeof(Transform)) != 0) r.replace<PosedLocal>(b, pose); // NOLINT(bugprone-suspicious-memory-comparison)
        const mat4 world = parent_pose_world * ToMatrix(local);
        changed |= pose_state.BonePoseWorld[i] != world;
        pose_state.BonePoseWorld[i] = world;
    }
    return changed;
}

// Encode exceptions to the root rule once for every distinct set of targets.
// Offset zero includes every slot. InvalidOffset includes none.
struct LightGroups {
    const state::Registry &R;
    uint32_t Slots;
    std::vector<uint32_t> Words;
    using Rules = decltype(CollectionQuery::Rules);
    std::map<std::pair<bool, Rules>, uint32_t> Groups;
    std::map<std::tuple<CollectionKey, state::Entity, bool>, uint32_t> Shared;
    std::vector<uint32_t> Exceptions;

    uint32_t Add(state::Entity owner, CollectionRole role, const LightLinks &links) {
        const auto &data = links.Rules(role);
        const bool root = data.Root(true);
        if (data.Includes.empty() && data.Excludes.empty() && data.Expression.empty())
            return root && data.Mode != CollectionMode::Expression ? 0u : InvalidOffset;
        const auto occurrence = state::IsDerived(owner) ? owner : state::Null;
        const CollectionKey key{PlacedSource(R, owner), role};
        // Share before matching. A reference always reads the selected field of its target.
        const bool expression = data.Mode == CollectionMode::Expression;
        if (expression || data.Expression.empty())
            if (const auto *ref = SharedCollectionInput(data, role, expression); ref && ref->Route.empty()) {
                const auto [it, first] = Shared.try_emplace({ref->Set, occurrence, expression});
                if (first) it->second = Pack(ResolveCollection(R, key, occurrence, {CollectionSubjects::Drawn}));
                return it->second;
            }
        return Pack(ResolveCollection(R, key, occurrence, {CollectionSubjects::Drawn}));
    }

    uint32_t Pack(CollectionQuery query) {
        const bool all = query.Root;
        const auto fallback = all ? 0u : InvalidOffset;
        if (query.Rules.empty()) return fallback;
        const auto [it, fresh] = Groups.try_emplace(std::pair{all, std::move(query.Rules)}, fallback);
        auto &offset = it->second;
        if (!fresh) return offset;
        const auto &targets = it->first.second;
        Exceptions.clear();
        const auto append = [&](state::Entity e) {
            if (const auto *instance = R.try_get<const RenderInstance>(e); instance && instance->BufferIndex < Slots)
                Exceptions.push_back(instance->BufferIndex);
        };
        // Subtree rules start independent walks. Exact sites override only themselves.
        const auto descendants = [&](this const auto &self, state::Entity e) -> void {
            const auto child = [&](state::Entity c) {
                const auto found = targets.find(c);
                if (found == targets.end()) append(c);
                else if (found->second != CollectionQuery::Exact) return;
                self(c);
            };
            for (auto c : Children{&R, e}) child(c);
            ForEachPlacedRoot(R, e, child);
        };
        for (const auto &[e, rule] : targets) {
            if ((rule != CollectionQuery::Exclude) == all || !R.valid(e)) continue;
            append(e);
            if (rule != CollectionQuery::Exact) descendants(e);
        }
        if (Exceptions.empty()) return offset;
        SortUnique(Exceptions);
        if (Words.empty()) Words.push_back(0);
        offset = uint32_t(Words.size());
        Words.push_back(0);
        for (const auto slot : Exceptions) {
            if (Words.back() == slot && Words.size() > offset + 1u) Words.back()++;
            else Words.insert(Words.end(), {slot, slot + 1u});
        }
        const auto count = uint32_t(Words.size()) - offset - 1u;
        if (count <= (Slots + 31u) / 32u) Words[offset] = count * 2u + uint32_t(all);
        else {
            Words.resize(offset + 1u);
            Words.resize(Words.size() + (Slots + 31u) / 32u, all ? ~0u : 0u);
            for (const auto slot : Exceptions) Words[offset + 1u + slot / 32u] ^= 1u << (slot % 32u);
        }
        return offset;
    }
};

LightSource LightParameters(state::Registry &r, state::Entity e) {
    const auto &light = r.get<const SceneLight>(e);
    const auto type = light.Type;
    const bool cone = light.HasCone();
    const bool shaped = cone || light.Focus > 0 || light.Profile || light.Map;
    const float radius = light.Ideal ? 0 : std::max(0.f, light.Radius);
    const bool sampled = IsAreaLight(type) ? shaped : type == LightType::Directional ? light.AngularDiameter > 0 :
                                                                                       type == LightType::Mesh || type == LightType::Cylinder || type == LightType::Dome || radius > 0;
    LightSource result{
        .Range = light.Range,
        .Color = light.Tint(),
        .Intensity = light.Gain(),
        .InnerConeCos = std::cos(light.InnerAngle()),
        .OuterConeCos = std::cos(light.OuterConeAngle),
        .Type = type,
        .Size = type == LightType::Cylinder ? vec2{light.Length, radius} : light.Dimensions(),
        .ShadowSize = type == LightType::Directional ? numeric::Radians(std::clamp(light.AngularDiameter, 0.f, 360.f) * .5f) : radius,
        .Diffuse = light.Diffuse,
        .Specular = light.Specular,
        .Focus = light.Focus,
        .ConeAngle = light.OuterConeAngle,
        .Softness = light.Softness,
        .FocusTint = light.FocusTint,
        .Normalize = light.Normalize,
        .Shadows = light.Shadows,
        .Sampled = sampled,
        .Cone = cone ? light.SmoothCone ? 2u : 1u : 0u,
        .Shadow = {light.ShadowColor, light.ShadowDistance, light.Falloff, light.FalloffGamma},
        .Pole = type == LightType::Mesh ? uint32_t(light.Sync) : uint32_t(light.Pole),
        .AngleScale = light.AngleScale,
    };
    if (light.Map || light.Profile) {
        const auto error = ResolveLightAssets(r, PlacedSource(r, e), light, result);
        if (!error.empty()) action::Fail(r, error);
    }
    return result;
}

// Compute only authored hierarchy visibility. A separately dirty descendant still runs
// when its parent's effective state didn't change.
void UpdateVisibility(state::Registry &r, const state::DirtySet &dirty) {
    std::vector<std::pair<state::Entity, bool>> pending;
    const auto visit = [&](state::Entity e, bool inherited) {
        const bool hidden = inherited || !LocallyVisible(r, e);
        if (hidden == r.all_of<Hidden>(e)) return;
        if (hidden) r.emplace<Hidden>(e);
        else r.remove<Hidden>(e);
        if (!std::ranges::empty(Children{&r, e})) pending.emplace_back(e, hidden);
    };
    for (const auto root : dirty.Documents()) {
        const auto parent = ParentOrNull(r, root);
        visit(root, parent != state::Null && r.all_of<Hidden>(parent));
        while (!pending.empty()) {
            const auto [e, hidden] = pending.back();
            pending.pop_back();
            for (const auto child : Children{&r, e}) visit(child, hidden);
        }
    }
}

// Mark changed owners and return whether the whole scene needs a visibility update.
bool UpdateCollectionFilters(state::Registry &r, const SceneChanges &changes, state::IndexSet &owners) {
    bool all = false;
    for (auto [scene, shown, view] : r.view<const SceneBuffers, const ViewportFilters>().each()) {
        for (const auto &[id, old] : shown.Outputs) {
            if (id == state::Document || (old.Queries && old.FilterRevision == changes.Revision)) continue;
            auto &entry = r.edit<SceneBuffers>(scene).Outputs.at(id);
            entry.FilterRevision = changes.Revision;
            if (!entry.Queries) entry.Queries = std::make_unique<std::array<CollectionQuery, 4>>();
            for (auto role : PassRoles) (*entry.Queries)[PassIndex(role)] = CachedQuery(r, {id, role});
            all = true;
        }
        if (shown.FilterRevision == changes.Revision && !changes.Filters.contains(scene)) continue;
        if (!shown.Isolated && shown.FilterMatches.empty() && shown.HiddenObjects.empty() &&
            (changes.IgnoreFilters || (view.Solo == state::Null && view.Muted.empty() && view.HiddenObjects.empty()))) continue;
        auto &out = r.edit<SceneBuffers>(scene);
        out.FilterRevision = changes.Revision;
        state::IndexSet matches, hidden;
        const bool isolate = !changes.IgnoreFilters && view.Solo != state::Null && AppendCollectionMask(r, scene, view.Solo, matches);
        if (!changes.IgnoreFilters) {
            if (!isolate)
                for (auto id : view.Muted) AppendCollectionMask(r, scene, id, matches);
            for (auto e : view.HiddenObjects)
                if (r.valid(e) && r.all_of<ObjectKind>(e) && InScene(r, e, scene)) hidden.emplace(e);
        }
        // Isolation inverts the membership test. Object hides apply in both modes.
        all |= isolate != out.Isolated;
        out.Isolated = isolate;
        const auto update = [&](state::IndexSet &old, state::IndexSet &next) {
            if (!all)
                for (uint32_t page = 0; page < std::max(next.Masks.size(), old.Masks.size()); ++page)
                    owners.Mark(page, old.mask(page) ^ next.mask(page));
            old = std::move(next);
        };
        update(out.FilterMatches, matches);
        update(out.HiddenObjects, hidden);
    }
    if (all || owners.empty()) return all;
    // Read only placement pages while marking their owners on disjoint document pages.
    state::ForEachMarkedBlock(r, owners, [&](const auto &block, auto, auto) { owners.emplace(block.Owner); });
    state::ForEachMarked(r.view<const ArmatureObject>(state::Documents), owners, [&](auto) { all = true; });
    return all;
}

void LayoutLights(state::Registry &r, GpuBuffers &buffers) {
    auto &indices = buffers.LightIndices;
    indices.clear();
    auto lights = SortedEntities(r.view<const SceneLight, const ObjectGeometry, const RenderInstance>());
    const auto source = [&](state::Entity e) { return r.stores<SceneLight>(e) ? e : r.BaseOf(e); };
    for (auto e : lights) indices.try_emplace(source(e), uint32_t(indices.size()));
    auto values = buffers.LightSources.SetCount<LightSource>(uint32_t(indices.size()));
    for (const auto &[e, i] : indices) values[i] = LightParameters(r, e);
    // Partition once for every viewport. Group membership uses global instance slots.
    std::stable_partition(lights.begin(), lights.end(), [&](auto e) { return r.get<const SceneLight>(e).Type != LightType::Dome; });
    const auto end = std::stable_partition(lights.begin(), lights.end(), [&](auto e) { return r.get<const SceneLight>(e).Type == LightType::Mesh; });
    std::sort(lights.begin(), end, [&](auto a, auto b) { return r.get<const RenderInstance>(a).BufferIndex < r.get<const RenderInstance>(b).BufferIndex; });
    LightGroups groups{r, buffers.Instances.TransformBuffer.Count<Affine>()};
    uint32_t count = 0;
    for (auto scene : SortedEntities(r.view<const SceneBuffers>())) {
        r.edit<SceneBuffers>(scene).Each([&](SceneBuffers &shown) {
            auto bindings = buffers.LightBindings.SetCount<LightBinding>(count + uint32_t(lights.size()));
            shown.Lights.Offset = count;
            shown.DomeStart = shown.MeshCount = 0;
            shown.HasDome = shown.HasMeshLight = shown.MeshLinks = false;
            for (auto e : lights) {
                if (!InScene(r, e, scene) || (!shown.Queries && shown.Filtered(r, e))) continue;
                const auto index = indices.at(source(e));
                const bool dome = values[index].Type == LightType::Dome;
                shown.HasDome |= dome;
                const bool mesh = values[index].Type == LightType::Mesh;
                shown.HasMeshLight |= mesh;
                const auto slot = r.get<const RenderInstance>(e).BufferIndex;
                if (slot == InvalidOffset || PlacedHidden(r, e) || (shown.Queries && shown.Filtered(r, e))) continue;
                if (!dome) ++shown.DomeStart;
                if (mesh) ++shown.MeshCount;
                auto &binding = bindings[count++];
                binding = {slot, index};
                if (const auto *links = r.try_get<const LightLinks>(PlacedSource(r, e))) {
                    binding.Receivers = groups.Add(e, CollectionRole::Receivers, *links);
                    binding.Casters = groups.Add(e, CollectionRole::Casters, *links);
                    shown.MeshLinks |= mesh && (binding.Receivers || binding.Casters);
                }
            }
            shown.Lights.Count = count - shown.Lights.Offset;
        });
    }
    buffers.LightBindings.SetUsedSize(count * sizeof(LightBinding));
    std::ranges::copy(groups.Words, buffers.LightGroups.SetCount<uint32_t>(uint32_t(groups.Words.size())).begin());
}

} // namespace

void RequestRender(state::Registry &r, bool disoccludes) {
    for (const auto viewport : r.view<const Viewport>()) {
        if (disoccludes) RequestFrame(r, viewport);
        else r.edit<Viewport>(viewport).RenderRequested = true;
    }
}

void EvaluateSceneFrame(state::Registry &r, double pf, EventPass pass) {
    {
        const profile::CpuScope scope{"SamplePoses"};
        physics::SamplePosesAtFrame(r, pf);
    }
    r.edit<PlaybackFrame>(state::Document).Value = pf;
    ProcessComponentEvents(r, pass);
}

void ProcessComponentEvents(state::Registry &r, EventPass pass) {
    const bool sampling = pass == EventPass::Sample || pass == EventPass::SampleGeometry;
    const bool rendering = sampling || pass == EventPass::Render;
    // Defer coarse LOD updates until the gesture or playback ends.
    const bool deferred = r.Resources.get<const FrameState>().GestureOpen || r.get<const TimelinePlayback>(state::Document).Playing;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    auto &textures = r.Resources.get<TextureStore>();
    const auto &selection_changes = r.Resources.get<const SelectionChanges>();
    const auto &viewport_changes = r.Resources.get<const ViewportChanges>();
    const auto &scene_changes = r.Resources.get<const SceneChanges>();
    auto &armature_changes = r.Resources.get<ArmatureChanges>();
    auto &animation_changes = r.Resources.get<AnimationChanges>();
    const auto &mesh_changes = r.Resources.get<const MeshChanges>();
    const auto &render_changes = r.Resources.get<const RenderChanges>();
    const auto &sound_vertex_changes = r.Resources.get<const SoundVertexChanges>();
    const auto &physics_changes = r.Resources.get<const PhysicsChanges>();
    const profile::CpuScope profile_scope{"ProcessEvents"};

    // Submit before host reads of GPU results.
    mtl::ComputeChain chain{buffers.Ctx};
    // Read corner classification plans and normal membership for new meshes.
    const auto classify = [&] { chain.Submit(); };
    // Read changed vertices and staged meshlet refits before hierarchy repair.
    const auto construct = [&] { chain.Submit(); };
    // Read derived normals, selection aggregates and summaries.
    const auto select = [&] { chain.Submit(); };
    // Make all frame inputs available.
    const auto end = [&] { chain.Submit(); };

    bool shading_changed = pass == EventPass::Restore;
    const auto request = [&](bool disoccludes = true) {
        RequestRender(r, disoccludes);
        shading_changed = true;
    };
    // Motion, poses, weights and selection preserve the active materials and shading lobes.
    const auto redraw = [&r](bool disoccludes = true) { RequestRender(r, disoccludes); };

    std::unordered_set<state::Entity> bone_state_dirty;

    ProcessObjectRemovals(r);

    if (const auto &playback = r.get<const TimelinePlayback>(state::Document); playback.Playing && pass == EventPass::Frame && playback.CurrentFrame == r.get<const LastEvaluatedFrame>(state::Document).Value) {
        const auto &range = r.get<const TimelineRange>(state::Document);
        const auto &frame_state = r.Resources.get<const FrameState>();
        auto &pf = r.edit<PlaybackFrame>(state::Document).Value;
        const double step = frame_state.FixedFrameStep ? 1.f : frame_state.DeltaTime * range.Fps;
        pf += playback.Reverse ? -step : step;
        // The final frame occupies a full interval, including when the refresh rate exceeds the frame rate.
        const double period = double(range.EndFrame) - range.StartFrame + 1;
        if (period > 0) pf -= std::floor((pf - range.StartFrame) / period) * period;
        const double new_frame = std::min(pf, double(range.EndFrame));
        if (new_frame != playback.CurrentFrame && (frame_state.FixedFrameStep || !WaitingForImageFrame(r.Resources.get<const TextureStore>()))) r.patch<TimelinePlayback>(state::Document, [&](auto &p) { p.CurrentFrame = new_frame; });
    }
    // Restore only poses because history supplies the other animated fields.
    const auto &playback = r.get<const TimelinePlayback>(state::Document);
    auto &pf = r.edit<PlaybackFrame>(state::Document).Value;
    if (pass == EventPass::Restore || (!rendering && !playback.Playing)) pf = double(playback.CurrentFrame);
    auto &last = r.edit<LastEvaluatedFrame>(state::Document);
    const double evaluated_from = last.Value;
    const auto active = r.get<const Animations>(state::Document).Active;
    const bool advance = playback.CurrentFrame != evaluated_from || last.Animation != active;
    // Display frames start at one and motion blur uses fractional frames.
    const double eval_seconds = animation::FrameSeconds(r, sampling ? pf : playback.CurrentFrame);
    // Only the shading owner updates textures, environments and sampler anisotropy.
    const bool owns_shading = OwnsShading(r);
    if (owns_shading && textures.Frames && last.Animation != active) textures.FrameInputsDirty = true;
    if (!rendering) last = {playback.CurrentFrame, active};
    // Geometry evaluation reads drawn materials, including pending assignments and active variants.
    // Defer assignments for new meshes until their first evaluation creates the draw records.
    // Write an assignment after the cook that first draws its primitive, so no step holds both a pending assignment and its primitive.
    std::vector<state::Entity> uncooked_assignments, assigned;
    const auto assign_materials = [&](auto &&mesh_entities) {
        for (const auto mesh_entity : mesh_entities) {
            const auto *assignment = r.valid(mesh_entity) ? r.try_get<const MeshMaterialAssignment>(mesh_entity) : nullptr;
            if (!assignment) continue;
            if (!r.all_of<EvaluatedMesh>(mesh_entity)) {
                uncooked_assignments.push_back(mesh_entity);
                continue;
            }
            const auto stored = meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(*DrawnStoreId(r, mesh_entity)).PrimitiveMaterials);
            if (assignment->PrimitiveIndex >= stored.size()) {
                uncooked_assignments.push_back(mesh_entity);
                continue;
            }
            const auto material = MaterialIndexOf(r, assignment->Material);
            if (stored[assignment->PrimitiveIndex] != material) meshes.EditPrimitiveMaterials(*DrawnStoreId(r, mesh_entity))[assignment->PrimitiveIndex] = material;
            assigned.push_back(mesh_entity);
        }
    };
    assign_materials(SortedEntities(r.view<const MeshMaterialAssignment>()));
    std::vector<state::Entity> uncooked_variants;
    const auto select_variants = [&](auto &&mesh_entities) {
        const auto *mv = r.try_get<const MaterialVariants>(state::Document);
        const auto active = mv ? mv->Active : std::nullopt;
        for (const auto mesh_entity : mesh_entities) {
            if (!r.all_of<EvaluatedMesh>(mesh_entity)) {
                uncooked_variants.push_back(mesh_entity);
                continue;
            }
            const auto &mappings = r.get<const MaterialVariantMappings>(mesh_entity);
            const auto primitive_materials = meshes.EditPrimitiveMaterials(*DrawnStoreId(r, mesh_entity));
            for (size_t i = 0; i < std::min(mappings.DefaultMaterials.size(), primitive_materials.size()); ++i) {
                const auto &mapping = mappings.Mappings[i];
                primitive_materials[i] = MaterialIndexOf(r, active && *active < mapping.size() && mapping[*active] ? *mapping[*active] : mappings.DefaultMaterials[i]);
            }
        }
    };
    if (pass != EventPass::Restore && !render_changes.ActiveMaterialVariant.empty()) select_variants(r.view<const MaterialVariantMappings>());
    // Capture selection edits before evaluation because they read the edited node's unchanged input.
    // Other requests require the evaluated meshes.
    const bool selection_editing = r.all_of<graph::SelectionEditing>(state::Document);
    if (selection_editing) ApplyPendingRequests(r);
    // Geometry evaluation requires current animated fields, bone deltas and poses.
    if (advance && !rendering && pass != EventPass::Restore) {
        r.clear<UnkeyedPose>();
    }
    if (!rendering && (pass == EventPass::Restore || !animation_changes.Edited.empty())) {
        animation_changes.SceneAnimated = false;
        auto &visibility = animation_changes.VisibilityKeys;
        visibility.clear();
        animation_changes.GraphInputs.clear();
        for (const auto [e, clips] : r.view<const AnimationClips>(state::Stored).each()) {
            const auto channels = ChannelsOf(animation::ActiveClip(r, clips));
            if (channels.empty()) continue;
            if (r.any_of<graph::GraphNode, graph::SubgraphInterface>(e)) animation_changes.GraphInputs.push_back(e);
            for (const auto &ch : channels)
                if (ch.Target.Component == state::Key<Visibility>()) visibility.append_range(ch.Times);
            if (!animation_changes.SceneAnimated)
                animation_changes.SceneAnimated = std::ranges::any_of(channels, [](const auto &ch) { return ch.Target.Component != state::Key<CameraOptics>(); });
        }
        std::ranges::sort(visibility);
    }
    animation::EvaluateOwners(r, eval_seconds, advance || rendering, pass != EventPass::Restore && (advance || rendering || !animation_changes.Edited.empty()));
    if (advance || !animation_changes.Edited.empty()) redraw();
    // Recompute poses after later input changes and before synchronizing render state.
    r.Resources.get<SceneChanges>().PoseInputs.clear();
    // Update new and changed armatures early only when constraints permit evaluation before world transforms.
    const bool posed_rest = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit, pose_mode_changed = !viewport_changes.InteractionMode.empty();
    const auto early_created_pose_armatures = CreatePoseStates(r);
    const auto pose_triggered = [&] {
        if (pose_mode_changed) return SortedEntities(r.view<const ArmatureObject>());
        auto triggered = early_created_pose_armatures;
        for (const auto *bones : {&armature_changes.BonePose, &armature_changes.BoneConstraints}) triggered.append_range(ArmaturesOf(r, *bones));
        if (!armature_changes.Armature.empty()) {
            for (const auto [arm_obj_entity, arm_obj] : r.view<const ArmatureObject>().each()) {
                if (armature_changes.Armature.contains(arm_obj.Entity)) triggered.push_back(arm_obj_entity);
            }
        }
        SortUnique(triggered);
        return triggered;
    }();
    std::vector<state::Entity> early_posed_armatures, deformed_armatures;
    for (const auto arm_obj_entity : pose_triggered) {
        if (!r.all_of<ArmaturePoseState>(arm_obj_entity) || HasBoneConstraint(r, r.get<const ArmatureObject>(arm_obj_entity))) continue;
        early_posed_armatures.push_back(arm_obj_entity);
        if (PoseBones(r, arm_obj_entity, posed_rest) || pose_mode_changed || std::ranges::contains(early_created_pose_armatures, arm_obj_entity)) deformed_armatures.push_back(arm_obj_entity);
    }
    // Reapply later bone deltas after computing world transforms.
    armature_changes.BonePose.clear();
    // Resolve sampled attributes before geometry evaluation and refresh attribute tables for the resulting records afterward.
    // Publish instances once generated objects and animated port defaults are available.
    if (owns_shading && pass != EventPass::Restore)
        for (const auto e : animation_changes.Edited.Documents()) {
            if (!r.valid(e) || !r.all_of<graph::Op>(e)) continue;
            const auto &op = r.get<const graph::Op>(e);
            if (op.Images.empty() && op.Texts.empty() && !graph::IndirectImage(r, e, op)) continue;
            r.Resources.get<RenderChanges>().Textures.emplace(e);
            graph::NotePatternImages(r, {&e, 1});
        }
    graph::SettleMaterialGraphs(r);
    // Upload textures after compilation identifies readers and before geometry samples them.
    bool refresh_images = pass == EventPass::Restore || !render_changes.Textures.empty();
    if (owns_shading && (refresh_images || AnyChanged(render_changes.Materials))) {
        auto sync = SyncTextures(r);
        for (auto &failure : sync.Failures) action::Fail(r, std::move(failure));
        for (auto &warning : sync.Warnings) action::Warn(r, std::move(warning));
        if (!sync.Changed.empty()) {
            refresh_images |= bool(textures.Frames);
            NoteImageTextures(r, sync.Changed);
            graph::NotePatternImages(r, sync.Changed);
            request();
        }
    }
    if (const float requested = ClampMaxAnisotropy(ToMaxAnisotropy(r.get<const AnisotropicFilter>(state::Document).Value));
        owns_shading && requested != r.Resources.get<const ActiveSamplerAnisotropy>().Value) {
        r.Resources.get<ActiveSamplerAnisotropy>().Value = requested;
        BuildSamplers(ctx, slots, textures, requested);
        refresh_images = true;
        request();
    }
    if (owns_shading && SyncImageFrames(r, sampling ? pf : playback.CurrentFrame, refresh_images, playback.Playing && !rendering)) {
        graph::UpdateFrameImages(r);
        redraw();
    }
    UpdateCollectionUsers(r);
    SettleGeometryGraphs(r, pass);
    graph::SettleMaterialGraphs(r);
    if (owns_shading) state::ForEachMarked(r.view<const Material>(), render_changes.Materials, [&](state::Entity material) { graph::UpdateSurfaceModes(r, material); });
    // Poll after the cooks, which register their nodes' model requests.
    graph::PollModelResults(r, pass);
    if (pass != EventPass::Restore) CollectUnplacedSubgraphs(r);
    PublishSubgraphInstances(r, pass == EventPass::Restore);
    ProcessObjectRemovals(r);
    assign_materials(std::exchange(uncooked_assignments, {}));
    select_variants(std::exchange(uncooked_variants, {}));
    if (pass == EventPass::Restore) r.Resources.get<FrameState>().Scene = ActingScene(r);
    if (const auto viewport = FindActiveViewport(r); viewport != state::Null) TakePendingViewSetup(r, viewport);
    else r.remove<PendingViewSetup>(state::Document);
    auto &scene_state = r.Resources.get<GpuSceneState>();
    const auto displays = VisibleDisplays(r);
    const bool displays_changed = std::exchange(scene_state.Displays, displays) != displays;
    // Later passes initialize slot and bone states for newly visible scenes.
    const bool scenes_changed = SyncShownScenes(r);
    if (scenes_changed) request();

    auto &frame_state = r.Resources.get<FrameState>();
    auto &gpu = r.Resources.get<mtl::Gpu>();
    auto &libraries = gpu.get<mtl::LibraryCache>();
    if (std::exchange(frame_state.RecompileShaders, false)) DropCompiledShaders(gpu);
    if (std::exchange(frame_state.ShaderEpoch, libraries.Epoch) != libraries.Epoch) {
        for (const auto [_, viewport] : r.view<Viewport>().each()) {
            if (viewport.Targets.RayTracing) viewport.Targets.RayTracing->Frames = 0;
            viewport.Targets.Refinement.Frames = 0;
        }
        graph::ResetPrograms(r);
        if (owns_shading) RebuildStudioEnvironments(r);
        request();
    }

    if (!selection_editing) ApplyPendingRequests(r);
    // Evaluate changed poses, including new placements, before synchronizing render state.
    animation::EvaluateOwners(r, eval_seconds, false, false);

    UpdateVisibility(r, scene_changes.LocalVisibility);
    DeriveRenderInstances(r);
    if (AnyChanged(render_changes.InstanceCreated, render_changes.InstanceDestroyed)) r.Resources.get<SceneChanges>().ClearCollectionSites();
    auto sync = SyncModelsBuffers(r);
    graph::SyncAttributeRows(r, sync.SlotsChanged);
    if (sync.SlotsChanged) {
        request();
        // Until edit primaries update, they can still reference meshes removed by a restore.
        for (const auto &[mesh_entity, _] : r.get<const EditPrimaries>(state::Document).All) {
            if (r.valid(mesh_entity)) r.emplace_or_replace<MeshDisplayDirty>(mesh_entity);
        }
    }
    if (!sync.NewlyInserted.empty()) {
        const auto records = buffers.Instances.RecordBuffer.GetMutableSpan<InstanceRecord>();
        for (const auto object_entity : sync.NewlyInserted) {
            if (const auto *force = r.try_get<const VertexForce>(object_entity)) records[r.get<const RenderInstance>(object_entity).BufferIndex].ExcitedVertex = force->Vertex;
        }
    }

    // Include armatures created during instance publication.
    const auto created_pose_armatures = [&] {
        auto created = CreatePoseStates(r);
        created.append_range(early_created_pose_armatures);
        return created;
    }();

    if (!created_pose_armatures.empty() || !armature_changes.SkinBinding.empty()) {
        std::vector<Range *> requests;
        std::unordered_set<const Range *> used;
        auto &arena = buffers.ArmatureDeformBuffer;
        for (const auto [object, modifier] : r.view<const ArmatureModifier>().each()) {
            auto *pose = r.try_edit<ArmaturePoseState>(modifier.ArmatureObjectEntity);
            const auto *data = r.try_get<const Armature>(modifier.ArmatureEntity);
            if (!pose || !data || modifier.SkinSlot >= data->Skins.size()) continue;
            auto &ranges = pose->Palettes[modifier.DualQuaternion];
            ranges.resize(data->Skins.size());
            auto &range = ranges[modifier.SkinSlot];
            if (!used.insert(&range).second || range.Count) continue;
            const auto count = uint32_t(data->Skins[modifier.SkinSlot].OrderedJointNodeIndices.size()) + uint32_t(modifier.DualQuaternion);
            if (!count) continue;
            range.Count = count;
            arena.PlanAdditional(count);
            requests.push_back(&range);
            deformed_armatures.push_back(modifier.ArmatureObjectEntity);
        }
        std::vector<Range> retired;
        for (auto [_, pose] : r.view<ArmaturePoseState>().each()) {
            for (auto &ranges : pose.Palettes)
                for (auto &range : ranges)
                    if (range.Count && !used.contains(&range)) retired.push_back(std::exchange(range, Range{}));
        }
        arena.Release(std::move(retired));
        arena.CommitPlanned();
        for (auto *range : requests) *range = arena.Allocate(range->Count);
    }

    std::unordered_set<state::Entity> dirty_sound_selection_meshes;

    for (const auto object : armature_changes.SkinBinding) {
        if (const auto *geometry = r.try_get<const ObjectGeometry>(object)) r.emplace_or_replace<MeshLayoutDirty>(geometry->Entity);
    }

    if (auto shading = EncodeNewMeshShading(r, chain)) {
        classify();
        DeriveNewMeshShading(r, chain, *shading);
    }
    if (!r.view<const AuthoredCornerNormals>().empty()) {
        select();
        FinalizeAuthoredShading(r, chain);
    }
    std::vector<state::Entity> meshlet_meshes{sync.NewMeshEntities}, bone_mesh_entities;
    if (!sync.NewMeshEntities.empty()) request();

    if (!sync.NewExtrasEntities.empty()) {
        static const auto bone = primitive::BoneOctahedron(1.f);
        static const auto &bone_faces = bone.Mesh.FaceCorners;
        static const auto bone_verts = iota(0u, uint32_t(bone.Mesh.Positions.size())) | to<std::vector>();
        static const auto sphere = primitive::BoneSphereDisc();
        static const auto &sphere_faces = sphere.Mesh.FaceCorners;
        static const auto sphere_verts = iota(0u, uint32_t(sphere.Mesh.Positions.size())) | to<std::vector>();

        uint32_t total_face = 0, total_edge = 0;
        for (const auto entity : sync.NewExtrasEntities) {
            if (r.all_of<ArmatureObject>(entity)) {
                total_face += bone_faces.size();
                total_edge += bone.AdjacencyIndices.size();
            } else if (r.all_of<BoneJoint>(entity)) {
                total_face += sphere_faces.size();
                total_edge += sphere.OutlineIndices.size();
            }
        }
        render.ExtrasFaces.ReserveAdditional(total_face);
        render.ExtrasEdges.ReserveAdditional(total_edge);

        for (auto entity : sync.NewExtrasEntities) {
            if (r.all_of<ArmatureObject>(entity)) {
                meshes.SetExtrasIndices(*DrawnStoreId(r, entity), bone_faces, bone.AdjacencyIndices);
                bone_mesh_entities.emplace_back(entity);
            } else if (r.all_of<BoneJoint>(entity)) {
                meshes.SetExtrasIndices(*DrawnStoreId(r, entity), sphere_faces, sphere.OutlineIndices);
                bone_mesh_entities.emplace_back(entity);
            }
        }
        request();
    }

    if (owns_shading && (scenes_changed || !render_changes.SceneLighting.empty())) {
        if (!render_changes.SceneLighting.empty()) ReleaseOrphanEnvironments(r);
        for (const auto scene : r.view<const SceneBuffers, const ImageLight>()) {
            std::string error;
            ResolveEnvironment(r, r.get<const ImageLight>(scene).Source, error);
            if (!error.empty()) action::Fail(r, std::format("Cannot load the image light: {}", error));
        }
    }
    state::IndexSet slot_owners;
    const bool refilter_all = UpdateCollectionFilters(r, scene_changes, slot_owners);
    const bool filters_changed = refilter_all || !slot_owners.empty();
    if (filters_changed || AnyChanged(selection_changes.Selected, render_changes.InstanceVisibility))
        ++r.Resources.get<SceneChanges>().DisplayRevision;
    if (!selection_changes.Selected.empty()) ++r.Resources.get<SceneChanges>().SelectionRevision;
    bool layout = refilter_all || scenes_changed || sync.SlotsChanged || AnyChanged(render_changes.LightLayout, render_changes.InstanceDestroyed, scene_changes.Hierarchy, scene_changes.Membership);
    if (!layout && (filters_changed || !render_changes.InstanceVisibility.empty())) {
        const auto lights = r.view<const SceneLight>(state::Documents);
        const auto placers = r.view<const PlacedEntities>(state::Documents);
        const auto check = [&](uint32_t page, uint32_t mask) {
            layout |= (mask & (lights.mask(page) | placers.mask(page))) != 0;
        };
        slot_owners.ForEachPage(state::DocumentPages, check);
        render_changes.InstanceVisibility.ForEachPage(state::DocumentPages, check);
    }
    scene_state.OverlayJobsDirty |= filters_changed || !render_changes.InstanceVisibility.empty();
    if (!layout) {
        for (auto e : render_changes.SceneLight) {
            const auto it = buffers.LightIndices.find(e);
            if (it == buffers.LightIndices.end()) continue;
            auto &old = buffers.LightSources.GetMutableSpan<LightSource>({it->second, 1}).front();
            // Only a move across the dome boundary changes the binding order.
            if ((old.Type == LightType::Dome) != (r.get<const SceneLight>(e).Type == LightType::Dome)) {
                layout = true;
                break;
            }
            const auto next = LightParameters(r, e);
            scene_state.OverlayJobsDirty |= old.Type != next.Type || old.Size != next.Size || old.Range != next.Range || old.InnerConeCos != next.InnerConeCos || old.OuterConeCos != next.OuterConeCos || old.ShadowSize != next.ShadowSize;
            old = next;
        }
    }
    if (layout) {
        LayoutLights(r, buffers);
        scene_state.OverlayJobsDirty = true;
    }
    if (layout || !render_changes.SceneLight.empty()) request();
    FinishEnvironments(r);

    if (!viewport_changes.TransformEnd.empty() && r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit && FindArmatureObject(r, FindActiveEntity(r)) == state::Null) {
        r.remove<PendingTransform>(state::Document);
    }

    UpdateMeshColliders(r);
    if (pass != EventPass::Restore) {
        std::vector<state::Entity> to_rederive;
        for (const auto e : physics_changes.ColliderPolicy) to_rederive.push_back(e);
        for (const auto mesh_entity : mesh_changes.Geometry) to_rederive.append_range(MeshCollidersOf(r, mesh_entity));
        SortUnique(to_rederive);
        // Fitted colliders read their meshes' vertex bounds from the selection aggregates.
        if (!to_rederive.empty()) select();
        RederiveColliders(r, to_rederive);
    }

    // Compute non-bone world transforms before physics and constraints, then bone transforms after posing.
    const auto &transform_dirty = scene_changes.TransformDirty;
    r.Resources.get<SceneChanges>().TransformDirtyLater.clear();
    std::vector<state::Entity> dirty_bones;
    {
        std::vector<state::Entity> roots;
        state::ForEachMarked(r.view<const BoneIndex>(), transform_dirty, [&](state::Entity e) { dirty_bones.push_back(e); });
        for (const auto e : transform_dirty.Documents()) {
            if (!r.all_of<BoneIndex>(e)) roots.push_back(e);
        }
        for (const auto e : sync.NewlyInserted) {
            if (!transform_dirty.contains(e) && !r.all_of<SubElementOf>(e)) roots.push_back(e);
        }
        if (!transform_dirty.empty() || !roots.empty()) RecomputeWorldTransforms(r, roots, r.view<const BodyPoseCache>() | to<std::vector>(), {}, &transform_dirty);
    }

    if (!rendering) {
        physics::ProcessChanges(r);
        ApplyCompletedModalSolves(r, pass);
        graph::SettleAudioGraph(r, pass);
    }

    {
        const auto &selected_tracker = selection_changes.Selected;
        const auto &active_tracker = selection_changes.ActiveObject;
        const auto mode = r.get<const Interaction>(state::Document).Mode;
        if ((!selected_tracker.empty() || !active_tracker.empty()) && mode == InteractionMode::Edit) scene_state.EditPositionsPending = true;
        // A restore keeps the stored domain, which a selection in another scene can hold from an earlier element mode.
        if (const auto element = r.get<const EditMode>(state::Document).Value; pass != EventPass::Restore && mode == InteractionMode::Edit && element != Element::None && !selected_tracker.empty()) {
            std::vector<state::Entity> converting;
            for (const auto e : selected_tracker) {
                const auto *geometry = r.valid(e) && r.all_of<Selected>(e) ? r.try_get<const ObjectGeometry>(e) : nullptr;
                if (!geometry || !r.all_of<MeshElementSelection>(geometry->Entity)) continue;
                const auto id = *DrawnStoreId(r, geometry->Entity);
                if (meshes.Get(id).SelectionSummary.Count && meshes.GetSelectionSummary(id).Mode != element) converting.push_back(geometry->Entity);
            }
            SortUnique(converting);
            if (!converting.empty()) select();
            ConvertElementSelections(r, converting, element);
        }
        if (!selected_tracker.empty() || (!active_tracker.empty() && mode != InteractionMode::Object)) redraw(mode == InteractionMode::Edit);

        const bool rescoped = refilter_all || scenes_changed || AnyChanged(scene_changes.Hierarchy, scene_changes.Membership);
        for (const auto *tracker : {&selected_tracker, &active_tracker})
            for (auto e : *tracker) {
                slot_owners.emplace(e);
                if (const auto arm = FindArmatureObject(r, e); arm != state::Null) bone_state_dirty.insert(arm);
            }
        if (!rescoped) {
            for (auto e : sync.NewlyInserted) slot_owners.emplace(e);
            for (auto e : sync.Made) slot_owners.emplace(e);
            // Source visibility also affects every block that places the source.
            render_changes.InstanceVisibility.ForEachPage(state::DocumentPages, [&](uint32_t page, uint32_t mask) { slot_owners.Mark(page, mask); });
            state::ForEachMarked(r.Places, render_changes.InstanceVisibility, [&](auto e) {
                for (const auto &place : *r.Places.at<const std::vector<state::Place>>(e)) slot_owners.emplace(r.BlockAt(place.First).Owner);
            });
        }
        const auto changed = WriteSlotStates(r, slot_owners, rescoped, bone_state_dirty);
        // Recount all meshes when a change in visible scenes affects where slots draw.
        if (scenes_changed) {
            for (const auto mesh_entity : r.view<const ModelsBuffer>()) RetallyMesh(r, mesh_entity);
        }
        if (changed & InstanceStateHidden) ++buffers.RayLayoutRevision;
        if (changed & (InstanceStateHidden | InstanceCameraHidden | InstanceMatte)) request();
        else if (changed || AnyChanged(selected_tracker, active_tracker) || state::AnyDocumentChanged(render_changes.InstanceVisibility)) redraw();
    }
    {
        const auto &bone_sel_tracker = selection_changes.BoneSelection;
        if (!bone_sel_tracker.empty()) {
            redraw(false);
            for (const auto bone_entity : bone_sel_tracker) {
                if (const auto arm = FindArmatureObject(r, bone_entity); arm != state::Null) bone_state_dirty.insert(arm);
            }
        }
    }
    const auto interaction_mode = r.get<const Interaction>(state::Document).Mode;
    const bool is_edit_mode = interaction_mode == InteractionMode::Edit;

    const auto orbit_to_active = [&](state::Entity object_entity, Element element, uint32_t handle, bool canonical) {
        const auto world_pos = ComputeElementWorldPosition(r, object_entity, element, handle, canonical);
        for (const auto [viewport, orbit, camera] : r.view<const OrbitToActive, const ViewCameraState>().each()) {
            if (!orbit.Value) continue;
            if (const auto dir = world_pos - camera.Active.Target; Dot(dir, dir) >= 1e-6f) {
                r.patch<ViewCameraState>(viewport, [&](ViewCameraState &state) { state.Active.SetTargetDirection(Normalize(dir)); });
            }
        }
    };

    if (const auto &tracker = selection_changes.MeshActiveElement; !tracker.empty()) {
        const auto edit_mode = r.get<const EditMode>(state::Document).Value;
        const auto active_entity = FindActiveEntity(r);
        const auto *active_geometry = r.try_get<ObjectGeometry>(active_entity);
        for (const auto mesh_entity : tracker) {
            if (const auto *active_element = r.try_get<MeshActiveElement>(mesh_entity);
                active_element && edit_mode != Element::None && active_geometry && active_geometry->Entity == mesh_entity) {
                orbit_to_active(active_entity, edit_mode, active_element->Handle, is_edit_mode);
            }
            if (interaction_mode == InteractionMode::Excite) dirty_sound_selection_meshes.insert(mesh_entity);
        }
    }
    for (const auto object_entity : sound_vertex_changes.VertexForce) {
        if (interaction_mode == InteractionMode::Excite) {
            if (const auto *inst = r.try_get<ObjectGeometry>(object_entity)) dirty_sound_selection_meshes.insert(inst->Entity);
        }
        if (const auto *ev = r.try_get<VertexForce>(object_entity)) orbit_to_active(object_entity, Element::Vertex, ev->Vertex, false);
    }
    if (interaction_mode == InteractionMode::Excite) {
        for (const auto e : sound_vertex_changes.Vertices) {
            if (const auto *geometry = r.try_get<const ObjectGeometry>(e)) dirty_sound_selection_meshes.insert(geometry->Entity);
        }
    }
    const auto &lenses = render_changes.CameraLens;
    if (!lenses.empty()) {
        scene_state.OverlayJobsDirty = true;
        for (const auto [viewport, view, display] : r.view<const ViewCameraState, const ViewportDisplay>().each()) {
            if (view.Output.Settings != state::Null && lenses.contains(state::Document)) {
                RequestFrame(r, viewport);
                continue;
            }
            const auto camera = LookThroughCamera(r, viewport);
            if (lenses.contains(camera) || (state::IsDerived(camera) && camera != state::Null && lenses.contains(r.BaseOf(camera)))) RequestFrame(r, viewport);
            else if (display.ShowOverlays && display.Overlays.Extras) r.edit<Viewport>(viewport).RenderRequested = true;
        }
    }
    // Check meshes whose assignment this pass wrote, pending assignments and slots referencing deleted materials.
    auto material_meshes = assigned;
    for (const auto mesh_entity : mesh_changes.Material) {
        if (r.valid(mesh_entity) && r.all_of<EvaluatedMesh>(mesh_entity)) material_meshes.push_back(mesh_entity);
    }
    if (!render_changes.ActiveMaterialVariant.empty()) {
        for (const auto e : r.view<const MaterialVariantMappings>()) material_meshes.push_back(e);
    }
    for (const auto mesh_entity : material_meshes) r.Resources.get<graph::GraphChanges>().Nodes.emplace(mesh_entity);
    const bool every_mesh = (AnyChanged(render_changes.Materials) || displays_changed) && RefreshMaterialReads(r);
    if (every_mesh || !render_changes.ObjectMaterials.empty()) {
        material_meshes.clear();
        for (const auto entity : r.view<const EvaluatedMesh>()) material_meshes.push_back(entity);
        for (const auto [_, owned] : r.view<const graph::GraphOwnedMesh>().each()) {
            if (r.valid(owned.MeshEntity)) material_meshes.push_back(owned.MeshEntity);
        }
    }
    if (!material_meshes.empty()) {
        SortUnique(material_meshes);
        if (pass != EventPass::Restore) RefreshClusterLodAttributes(r, chain, material_meshes);
        for (const auto e : material_meshes) r.emplace_or_replace<MeshDisplayDirty>(e);
        request();
    }
    // Reuse position edits between frames during gestures and playback.
    const bool refit_geometry = !r.view<const MeshletPositionsDirty>().empty();
    if (!is_edit_mode && (refit_geometry || (!deferred && (!r.view<const MeshEditWork>().empty() || !r.view<const ClusterLodDirty>().empty())))) {
        auto edited = r.view<const MeshletPositionsDirty>() | to<std::vector>();
        for (auto e : edited)
            if (const auto id = DrawnStoreId(r, e)) InvalidateRayPositions(*buffers.RayGeometry, *id, true);
        if (!edited.empty() || !r.view<const ClusterLodDirty>().empty()) {
            StageDirtyPositionMeshlets(r, chain, edited);
            construct();
            // Draw finer clusters until the gesture ends and coarse groups can be repaired.
            if (!deferred) {
                const auto repaired = r.view<const ClusterLodDirty>() | to<std::vector>();
                RepairDirtyClusterGroups(r, chain, repaired);
                edited.insert(edited.end(), repaired.begin(), repaired.end());
            }
        }
        SortUnique(edited);
        RepointMeshInstances(r, edited);
        r.clear<MeshletPositionsDirty>();
        if (!deferred) r.clear<ClusterLodDirty>();
        if (!deferred) {
            for (const auto e : r.view<const MeshEditWork>() | to<std::vector>()) ReleaseMeshEditWork(r, e);
        }
        request();
    }
    if (AnyChanged(mesh_changes.TetMesh, physics_changes.BodyMesh)) {
        scene_state.OverlayJobsDirty = true;
        request();
    }
    if (const auto &tracker = mesh_changes.Geometry; !tracker.empty()) {
        const auto edit_mode = r.get<const EditMode>(state::Document).Value;
        std::vector<ElementRange> reset_ranges, carried_ranges;
        std::vector<state::Entity> edited, ready;
        for (const auto e : tracker) {
            const auto *dirty = r.try_get<const MeshGeometryDirty>(e);
            if (!dirty) continue;
            edited.push_back(e);
            if (dirty->RenderReady) ready.push_back(e);
            else if (!std::ranges::contains(sync.NewMeshEntities, e)) meshlet_meshes.push_back(e);
        }
        RepointMeshInstances(r, ready);
        const auto resets = [&](state::Entity mesh_entity) {
            return r.get<const MeshGeometryDirty>(mesh_entity).Selection != EditSelectionAfter::Keep && r.all_of<MeshElementSelection>(mesh_entity) && edit_mode != Element::None;
        };
        std::vector<state::Entity> empty;
        for (auto mesh_entity : edited) {
            if (!resets(mesh_entity)) continue;

            const auto selection_after = r.get<const MeshGeometryDirty>(mesh_entity).Selection;
            const auto mesh = GetMesh(r, mesh_entity);
            const uint32_t count = mesh.ElementCount(edit_mode);
            if (count == 0) {
                empty.push_back(mesh_entity);
                continue;
            }

            auto &ranges = selection_after == EditSelectionAfter::Reset ? reset_ranges : carried_ranges;
            ranges.emplace_back(mesh_entity, count);
        }
        // Preserve the selection domain even on meshes with no elements in that domain.
        RefreshElementSelectionSummaries(r, empty, edit_mode);
        if (!reset_ranges.empty() || !carried_ranges.empty()) select();
        if (!reset_ranges.empty()) ApplyEditSelectionCommand(r, reset_ranges, edit_mode, EditSelectionOperation::Clear);
        if (!carried_ranges.empty()) ApplyEditSelectionCommand(r, carried_ranges, edit_mode, EditSelectionOperation::Derive);
        request();
    }
    BuildMeshlets(r, chain, meshlet_meshes, bone_mesh_entities);
    const auto &theme = r.get<const ViewportTheme>(state::Document);
    const float edge_width = theme.Sizes.EdgeWidth * 0.5f * r.Resources.get<const FrameState>().DisplayFramebufferScale.x;
    if (!viewport_changes.Theme.empty() || buffers.ViewportThemeUBO.GetSpan<ViewportThemeUbo>().front().EdgeWidth != edge_width) {
        const ViewportThemeUbo ubo{
            .Colors = theme.Colors,
            .Derived = DeriveThemeColors(theme),
            .AxisColors = theme.AxisColors,
            .EdgeWidth = edge_width,
            .SilhouetteEdgeWidth = theme.Sizes.SilhouetteEdgeWidth,
        };
        buffers.ViewportThemeUBO.Update(BytesOf(ubo));
        request();
    }
    if (displays_changed) {
        for (const auto e : r.view<const ModelsBuffer>()) r.emplace_or_replace<MeshDisplayDirty>(e);
        scene_state.OverlayJobsDirty = true;
        request();
    }
    const bool mode_changed = !viewport_changes.InteractionMode.empty();
    if (mode_changed) {
        for (const auto [_, geometry, __] : r.view<const ObjectGeometry, const ArmatureModifier>().each()) r.emplace_or_replace<MeshLayoutDirty>(geometry.Entity);
        for (const auto [_, geometry, __] : r.view<const ObjectGeometry, const MorphWeightRange>(state::Stored).each()) r.emplace_or_replace<MeshLayoutDirty>(geometry.Entity);
        request();
        for (const auto [_, geometry, __] : r.view<const ObjectGeometry, const SoundVertices>().each()) {
            r.emplace_or_replace<MeshDisplayDirty>(geometry.Entity);
            if (interaction_mode == InteractionMode::Excite) dirty_sound_selection_meshes.insert(geometry.Entity);
        }
    }
    if (scenes_changed || mode_changed)
        for (const auto arm : r.view<const ArmatureObject>()) bone_state_dirty.insert(arm);

    {
        const auto &range = r.get<const TimelineRange>(state::Document);
        if (!rendering) {
            const auto frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
            if (physics::AdvancePlayback(r, evaluated_from, frame, range.EndFrame, range.Fps)) redraw();
            else if (std::ranges::any_of(sync.NewlyInserted, [&](auto e) { return r.all_of<BodyPoseCache>(e); }) || std::ranges::any_of(sync.Made, [&](state::Entity object) {
                         const auto &block = r.BlockAt(r.get<const PlacedEntities>(object).First);
                         return state::RunStores(r.storage<BodyPoseCache>(), block.First, block.Size());
                     })) {
                physics::SamplePosesAtFrame(r, float(frame));
            }
        }
    }
    if (!render_changes.Materials.empty()) request();
    if (!render_changes.MorphWeights.empty()) redraw();
    {
        const bool is_object_mode = interaction_mode == InteractionMode::Object;
        for (const auto arm_obj_entity : bone_state_dirty) {
            if (!r.valid(arm_obj_entity)) continue;
            // Placed bones and joints use their source's instance ranges.
            const auto drawing = PlacedSource(r, arm_obj_entity);
            if (!TryRecordOf(r, drawing)) continue;
            const auto &arm_obj = r.get<const ArmatureObject>(arm_obj_entity);
            r.emplace_or_replace<MeshDisplayDirty>(drawing);
            r.emplace_or_replace<MeshDisplayDirty>(r.get<const ArmatureObject>(drawing).JointEntity);
            const auto &bone_entities = arm_obj.BoneEntities;
            // In Object mode, copy selection from the armature slot and restrict Active to selected bones.
            uint8_t max_state = 0;
            if (is_object_mode) {
                if (const auto bits = SelectionBits(r, SelectionOwner(r, arm_obj_entity)); bits & ElementStateSelected) max_state = bits;
            }
            const auto compute_state = [&](state::Entity b, BoneSel part) {
                if (is_object_mode) return max_state;
                const auto *parts = r.try_get<const BoneSelection>(b);
                const bool selected = is_edit_mode ?
                    parts && (part == BoneSel::Body ? parts->Body : part == BoneSel::Root ? parts->Root :
                                                                                            parts->Tip) :
                    r.all_of<BoneSelection>(b);
                uint8_t s = r.all_of<BoneActive>(b) ? ElementStateActive : 0;
                if (selected) s |= ElementStateSelected;
                return s;
            };

            std::vector<state::Entity> retallied;
            const auto write = [&](state::Entity e, uint8_t state) {
                const auto *ri = r.try_get<const RenderInstance>(e);
                if (!ri) return;
                if (WriteInstanceState(r, e, ri->BufferIndex, {&state, 1u})) retallied.push_back(ri->Entity);
            };
            for (const auto b : bone_entities) {
                write(b, compute_state(b, BoneSel::Body));
                const auto &joints = r.get<const BoneJointEntities>(b);
                for (const auto &[je, part] : {std::pair{joints.Head, BoneSel::Root}, {joints.Tail, BoneSel::Tip}}) write(je, compute_state(b, part));
            }
            SortUnique(retallied);
            for (const auto mesh_entity : retallied) RetallyMesh(r, mesh_entity);
            request();
        }

        const auto &constraint_changes = armature_changes.BoneConstraints;
        auto &constraint_targets = r.Resources.get<ConstraintTargets>().Armatures;
        if (!constraint_changes.empty() || pass == EventPass::Restore) {
            constraint_targets.clear();
            for (const auto [bone, constraints] : r.view<const BoneConstraints>().each()) {
                if (constraints.Stack.empty()) continue;

                const auto arm_obj_entity = r.get<const SubElementOf>(bone).Parent;
                const auto add = [&](state::Entity target) {
                    auto &armatures = constraint_targets[target];
                    if (!std::ranges::contains(armatures, arm_obj_entity)) armatures.push_back(arm_obj_entity);
                };
                add(arm_obj_entity);
                for (const auto &c : constraints.Stack) {
                    if (c.TargetEntity != state::Null) add(c.TargetEntity);
                }
            }
        }

        // Constraints require current world transforms.
        // Update new or changed poses here and all armatures on render or a mid-pass Edit mode change.
        const bool rest_changed = is_edit_mode != posed_rest;
        const auto repose_armatures = ArmaturesOf(r, armature_changes.BonePose);
        const auto posed_armatures = [&] {
            if (rendering || rest_changed) return SortedEntities(r.view<const ArmatureObject>());
            auto armatures = created_pose_armatures;
            armatures.append_range(pose_triggered);
            armatures.append_range(repose_armatures);
            armatures.append_range(ArmaturesOf(r, constraint_changes));
            const auto &moved = scene_changes.WorldTransform;
            for (const auto &[target, constrained] : constraint_targets) {
                if (moved.contains(target)) armatures.append_range(constrained);
            }
            SortUnique(armatures);
            return armatures;
        }();
        for (const auto arm_obj_entity : posed_armatures) {
            // Constraint targets can reference deleted armatures.
            const auto *arm_obj = r.try_get<const ArmatureObject>(arm_obj_entity);
            if (!arm_obj || !r.all_of<ArmaturePoseState>(arm_obj_entity)) continue;
            // Recompute early poses after delta, constraint or Edit mode changes.
            if (!rest_changed && std::ranges::binary_search(early_posed_armatures, arm_obj_entity) && !std::ranges::binary_search(repose_armatures, arm_obj_entity) && !HasBoneConstraint(r, *arm_obj)) continue;
            if (PoseBones(r, arm_obj_entity, is_edit_mode) || mode_changed || std::ranges::contains(created_pose_armatures, arm_obj_entity)) deformed_armatures.push_back(arm_obj_entity);
        }
        SortUnique(deformed_armatures);
        std::vector<state::Entity> synced_armatures;
        for (const auto arm_obj_entity : deformed_armatures) {
            const auto *pose_state = r.try_get<const ArmaturePoseState>(arm_obj_entity);
            if (!pose_state) continue;
            if (!is_edit_mode) {
                const auto &armature = r.get<const Armature>(r.get<const ArmatureObject>(arm_obj_entity).Entity);
                for (const auto &[dual, ranges] : std::views::enumerate(pose_state->Palettes))
                    for (const auto &[slot, range] : std::views::enumerate(ranges))
                        if (range.Count) ComputeDeformMatrices(armature, slot, pose_state->BonePoseWorld, buffers.ArmatureDeformBuffer.GetMutable(range), dual);
                synced_armatures.push_back(arm_obj_entity);
            }
            redraw();
        }
        if (!synced_armatures.empty()) {
            for (const auto [mesh_entity, pose] : r.view<const PosedLayout>().each()) {
                if (std::ranges::any_of(pose.Armatures, [&](state::Entity armature) { return std::ranges::binary_search(synced_armatures, armature); })) r.emplace_or_replace<MeshBoundsDirty>(mesh_entity);
            }
        }

        {
            const auto &later = scene_changes.TransformDirtyLater;
            auto roots = std::move(dirty_bones);
            roots.append_range(later.Documents());
            state::ForEachMarked(r.view<const BoneIndex>(), later, [&](state::Entity e) {
                if (state::IsDerived(e)) roots.push_back(e);
            });
            if (!roots.empty() || !later.empty()) {
                std::vector<state::Entity> held;
                if (is_edit_mode && FindArmatureObject(r, FindActiveEntity(r)) != state::Null) held = r.view<const StartBone>() | to<std::vector>();
                RecomputeWorldTransforms(r, roots, r.view<const BodyPoseCache>() | to<std::vector>(), held, &later);
            }
        }
        {
            const auto &moved = scene_changes.WorldTransform;
            std::span<Affine> transforms;
            const auto write = [&](state::Entity e) {
                const auto *display_scale = r.try_get<const BoneDisplayScale>(e);
                const auto *ri = display_scale ? r.try_get<const RenderInstance>(e) : nullptr;
                if (!ri || ri->BufferIndex == UINT32_MAX) return;
                const auto &wt = *WorldTransformOf(r, e);
                if (transforms.empty()) transforms = buffers.Instances.GetMutableTransforms();
                transforms[ri->BufferIndex] = ToAffine(Transform{wt.P, RotationOf(wt), vec3{display_scale->Value}});
                const auto *joints = r.try_get<const BoneJointEntities>(e);
                if (!joints) return;
                const float bone_length = display_scale->Value;
                const auto place_joint = [&](state::Entity joint, vec3 position) {
                    if (const auto *jri = joint != state::Null ? r.try_get<const RenderInstance>(joint) : nullptr) transforms[jri->BufferIndex] = Affine{mat3{bone_length * .06f}, position};
                };
                place_joint(joints->Head, wt.P);
                place_joint(joints->Tail, TransformPoint(wt, vec3{0, bone_length, 0}));
            };
            state::ForEachMarked(r.view<const BoneDisplayScale, const RenderInstance>(), moved, write);
            for (const auto e : sync.NewlyInserted) {
                if (!moved.contains(e)) write(e);
            }
            if (!moved.empty()) redraw();
        }
    }
    select();
    const bool normals = displays.VertexNormals || displays.FaceNormals;
    const auto selected_before = normals ? r.get<const SelectionFlags>(state::Document).Meshes : std::vector<state::Entity>{};
    const auto changed_primaries = UpdateSelectionState(r, refilter_all || scenes_changed, slot_owners);
    for (const auto mesh_entity : changed_primaries) r.emplace_or_replace<MeshDisplayDirty>(mesh_entity);
    if (normals) {
        std::vector<state::Entity> changed;
        std::ranges::set_symmetric_difference(selected_before, r.get<const SelectionFlags>(state::Document).Meshes, std::back_inserter(changed));
        for (const auto mesh_entity : changed) {
            if (r.valid(mesh_entity)) r.emplace_or_replace<MeshDisplayDirty>(mesh_entity);
        }
    }
    // Build requested LODs after meshlet publication, deferring updates during gestures and playback and preserving Edit mode pins.
    if (!deferred && BuildDemandedClusterLods(r, chain)) request();

    end();
    if (is_edit_mode && AnyChanged(viewport_changes.TransformPending, viewport_changes.TransformEnd)) scene_state.EditPositionsPending = true;

    if (AnyChanged(render_changes.SceneLighting, viewport_changes.EditMode, viewport_changes.TransformPending, viewport_changes.TransformEnd)) request();

    if (!dirty_sound_selection_meshes.empty()) {
        std::vector<std::pair<state::Entity, std::span<const uint32_t>>> sound_selections;
        sound_selections.reserve(dirty_sound_selection_meshes.size());
        std::unordered_map<state::Entity, std::span<const uint32_t>> sound_vertices_by_mesh;
        for (const auto [entity, geometry, excitable] : r.view<const ObjectGeometry, const SoundVertices>().each()) {
            sound_vertices_by_mesh.try_emplace(geometry.Entity, meshes.Arenas().SoundVertices.Get(excitable.Vertices));
        }
        for (const auto mesh_entity : dirty_sound_selection_meshes) {
            const auto it = sound_vertices_by_mesh.find(mesh_entity);
            sound_selections.emplace_back(mesh_entity, it != sound_vertices_by_mesh.end() ? it->second : std::span<const uint32_t>{});
        }
        ApplyEditSelectionLists(r, sound_selections, Element::Vertex);
        const auto records = buffers.Instances.RecordBuffer.GetMutableSpan<InstanceRecord>();
        const auto &owners = buffers.Instances.Owners;
        for (const auto mesh_entity : dirty_sound_selection_meshes) {
            if (r.valid(mesh_entity)) r.emplace_or_replace<MeshDisplayDirty>(mesh_entity);
            const auto *models = r.try_get<const ModelsBuffer>(mesh_entity);
            if (!models) continue;
            for (uint32_t slot = models->InstanceRange.Offset; slot < models->InstanceRange.Offset + models->InstanceCount; ++slot) {
                const auto *force = owners[slot] != state::Null ? r.try_get<const VertexForce>(owners[slot]) : nullptr;
                records[slot].ExcitedVertex = force ? force->Vertex : InvalidOffset;
            }
        }
        request();
    }
    if (scene_state.EditSelectionDirty) {
        for (auto [_, viewport] : r.view<Viewport>().each()) {
            if (viewport.Targets.RayTracing) viewport.Targets.RayTracing->Frames = 0;
            viewport.Targets.Refinement.Frames = 0;
        }
        for (auto [_, work] : r.view<MeshEditWork>().each()) work.CandidateReady = false;
        scene_state.EditPositionsPending = is_edit_mode;
        scene_state.EditSelectionDirty = false;
        request();
    }
    if (!render_changes.MorphWeights.empty() || !r.view<const MeshLayoutDirty>().empty()) {
        auto &buffer = buffers.MorphWeightBuffer;
        const auto entries = buffers.ActiveShapes.SetCount<uint32_t>(ShapeListOffset(buffer.Buffer.Count<float>()));
        const auto target = r.get<const ShapeTarget>(state::Document);
        entries[0] = 0;
        if (target.Id && r.valid(target.Mesh))
            if (const auto *record = TryRecordOf(r, target.Mesh))
                if (const auto *layer = FindLayer(record->Shapes, target.Id)) {
                    entries[0] = 1;
                    entries[1] = layer->Layer;
                    entries[2] = std::bit_cast<uint32_t>(1.f);
                }
        if (!rendering && pass != EventPass::Restore && target.Id && !entries[0]) r.replace<ShapeTarget>(state::Document);
        auto &changed = r.Resources.get<RenderChanges>().MorphWeights;
        const bool all = changed.contains(state::Document);
        if (all || !r.view<const MeshLayoutDirty>().empty()) {
            for (const auto [object, geometry, weights] : r.view<const ObjectGeometry, const MorphWeightRange>(state::Stored).each())
                if (all || r.all_of<MeshLayoutDirty>(geometry.Entity)) changed.emplace(object);
        }
        for (const auto object : changed) {
            const auto *geometry = r.try_get<const ObjectGeometry>(object);
            const auto *weights = r.try_get<const MorphWeightRange>(object);
            if (!geometry || !weights || !weights->Weights.Count) continue;
            const auto *record = TryRecordOf(r, geometry->Entity);
            if (!record || !record->MorphTargetCount) continue;
            auto *dst = entries.data() + ShapeListOffset(weights->Weights.Offset);
            uint32_t n = 0;
            ResolveShapes(record->Shapes, buffer.Get(weights->Weights), [&](uint32_t layer, float weight) {
                if (layer >= record->MorphTargetCount) return;
                dst[2 * n + 1] = layer;
                dst[2 * n + 2] = std::bit_cast<uint32_t>(weight);
                ++n;
            });
            dst[0] = n;
            r.emplace_or_replace<MeshBoundsDirty>(geometry->Entity);
        }
    }
    const bool bindings_changed = shading_changed || !r.view<const MeshLayoutDirty>().empty() || !render_changes.ObjectMaterials.empty();
    if (bindings_changed) SyncInstanceMaterials(r);
    // Literal edits update the existing GPU value block without changing the compiled program or its bindings.
    const auto revision = graph::MaterialsRevision(r);
    const bool patterns_changed = std::exchange(scene_state.PatternRevision, revision) != revision;
    const bool rate_changed = animation_changes.KeyframeSources.contains(state::Document);
    if (patterns_changed || rate_changed) redraw();
    SyncDisplacement(r, bindings_changed || mode_changed, patterns_changed, advance || rendering || rate_changed, !scene_changes.WorldTransform.empty());
    // Volumes keep the voxels and materials of their frame through a shutter, and a velocity grid moves them.
    // Fog inside a mesh follows the shape of each sample.
    if (!sampling && (patterns_changed || advance || rate_changed)) graph::SettleMaterialVolumes(r, playback.CurrentFrame);
    const bool refill = bindings_changed || patterns_changed || AnyChanged(render_changes.Materials, render_changes.FogVoxels, render_changes.InstanceDestroyed);
    if (pass != EventPass::Sample && (refill || advance || rate_changed)) graph::SyncMeshVolumes(r, playback.CurrentFrame, refill);
    const bool mesh_layout = !r.view<const MeshLayoutDirty>().empty();
    if (mesh_layout) {
        LayOutMeshes(r);
        request();
    }
    const bool displays_refreshed = !r.view<const MeshDisplayDirty>().empty();
    if (displays_refreshed) {
        RefreshMeshDisplays(r);
        request();
    }
    // Outlines depend on the primary edit object, selection and visibility.
    if (!changed_primaries.empty() || AnyChanged(selection_changes.Selected, selection_changes.ActiveObject, render_changes.InstanceVisibility)) {
        auto retallied = changed_primaries;
        // Count placed geometry changes once at the source.
        for (const auto *changed : {&selection_changes.Selected, &selection_changes.ActiveObject, &render_changes.InstanceVisibility}) {
            state::ForEachMarked(r.view<const ObjectGeometry>(state::Documents), *changed, [&](auto e) {
                retallied.push_back(r.get<const ObjectGeometry>(e).Entity);
            });
        }
        SortUnique(retallied);
        for (const auto mesh_entity : retallied) {
            if (r.valid(mesh_entity) && r.all_of<ModelsBuffer>(mesh_entity)) RetallyMesh(r, mesh_entity);
        }
    }
    if (!rendering) {
        UpdateModalPlacement(r);
        UpdateSceneAudio(r, pass);
    }
    if (!render_changes.ObjectMaterials.empty()) request();
    // Editing a clip can change shutter sampling without changing the value at the current frame.
    if (shading_changed || animation_changes.Edited.contains(state::Document) ||
        std::ranges::any_of(animation_changes.Edited.Documents(), [&](state::Entity e) { return r.valid(e) && r.any_of<Material, graph::Op, graph::SubgraphNode, graph::SubgraphInterface>(e); }))
        DeriveMaterialFeatures(r);
    if (sync.SlotsChanged || scenes_changed || mode_changed || mesh_layout || displays_refreshed || refit_geometry ||
        AnyChanged(mesh_changes.Geometry, mesh_changes.Material, render_changes.InstanceVisibility, render_changes.InstanceDestroyed, scene_changes.Hierarchy, scene_changes.Membership, render_changes.ActiveMaterialVariant, render_changes.ObjectMaterials)) {
        ++buffers.RayLayoutRevision;
    } else if (!scene_changes.WorldTransform.empty()) {
        for (const auto [_, viewport] : r.view<const Viewport>().each()) {
            if (!viewport.Rays) continue;
            state::ForEachMarked(r.view<const RenderInstance>(), scene_changes.WorldTransform, [&](state::Entity e) {
                viewport.Rays->TransformChanged(r.get<const RenderInstance>(e).BufferIndex);
            });
        }
    }
    for (const auto viewport : viewport_changes.View) RequestFrame(r, viewport);
    RecordWorldTransformChanges(r);
    graph::SettleItemGraphs(r, pass == EventPass::Restore);
    r.ClearChanges();
    r.clear<MeshGeometryDirty, MeshPositionsChanged, MeshDisplayDirty>();
    for (const auto mesh_entity : assigned) r.remove<MeshMaterialAssignment>(mesh_entity);
    FinishCookPass(r);
}

void RegisterSceneComponentHandlers(state::Registry &r) {
    RegisterInstances(r);
    constexpr auto release_edit_work = [](state::Registry &r, state::Entity e) { r.remove<MeshEditWork>(e); };
    r.on_destroy<MeshHandle, release_edit_work>();
    r.on_destroy<EvaluatedMesh, release_edit_work>();
    r.on_destroy<MeshEditWork, &ReleaseMeshEditWorkRanges>();
    r.on_destroy<BoundsRun, &ReleaseMeshLayout>();
    auto &selection = r.Resources.emplace<SelectionChanges>();
    selection.Selected.bind(r).on<Selected>(On::Create | On::Destroy).on<PlacementSelection>(On::Create | On::Update | On::Destroy);
    selection.ActiveObject.bind(r).on<Active>(On::Create | On::Destroy);
    selection.BoneSelection.bind(r).on<BoneSelection>(On::Create | On::Update | On::Destroy).on<BoneActive>(On::Create | On::Destroy);
    selection.MeshActiveElement.bind(r).on<MeshActiveElement>(On::Create | On::Update);
    selection.Editing.bind(r).on<graph::SelectionEditing>(On::Create | On::Destroy);
    auto &mesh = r.Resources.emplace<MeshChanges>();
    mesh.Geometry.bind(r).on<MeshGeometryDirty>(On::Create).on<MeshPositionsChanged>(On::Create);
    mesh.Material.bind(r).on<MeshMaterialAssignment>(On::Create | On::Update);
    mesh.TetMesh.bind(r).on<TetBuffers>(On::Create | On::Update | On::Destroy);
    mesh.NewBufferEntity.bind(r).on<EvaluatedMesh>(On::Create).on<VertexStoreId>(On::Create);
    auto &sound_vertices = r.Resources.emplace<SoundVertexChanges>();
    sound_vertices.Vertices.bind(r).on<SoundVertices>(On::Create | On::Update | On::Destroy);
    sound_vertices.VertexForce.bind(r).on<VertexForce>(On::Create | On::Destroy);
    auto &render = r.Resources.emplace<RenderChanges>();
    render.Geometry.bind(r).on<ObjectGeometry>(On::Create | On::Update | On::Destroy);
    render.InstanceVisibility.bind(r).on<RenderInstance>(On::Create | On::Destroy).on<Hidden>(On::Create | On::Destroy);
    render.InstanceCreated.bind(r).on<RenderInstance>(On::Create);
    render.InstanceDestroyed.bind(r).on<RenderInstance>(On::Destroy);
    render.Materials.bind(r).on<Material>(On::Create);
    render.ObjectMaterials.bind(r).on<ObjectMaterialVariants>(On::Create | On::Update | On::Destroy);
    render.FogVoxels.bind(r).on<FogVoxels>(On::Create | On::Update | On::Destroy);
    render.ActiveMaterialVariant.bind(r).on<MaterialVariants>(On::Create | On::Update);
    render.Textures.bind(r).on<Image>(On::Create | On::Update | On::Destroy).on<Udim>(On::Create | On::Update | On::Destroy).on<Material>(On::Destroy).on<graph::Op>(On::Create | On::Update | On::Destroy);
    render.SceneLight.bind(r).on<SceneLight>(On::Update).on<LightAssets>(On::Create | On::Update | On::Destroy);
    render.LightLayout.bind(r).on<SceneLight>(On::Create | On::Destroy).on<LightLinks>(On::Create | On::Update | On::Destroy).on<RenderInstance>(On::Create);
    render.MorphWeights.bind(r);
    render.SceneLighting.bind(r).on<ImageLight>(On::Create | On::Update | On::Destroy).on<LightAssets>(On::Create | On::Update | On::Destroy);
    render.CameraLens.bind(r).on<CameraOptics>(On::Create | On::Update).on<CameraPlanes>(On::Create | On::Update | On::Destroy).on<RenderOutputs>(On::Create | On::Update | On::Destroy);
    auto &view = r.Resources.emplace<ViewportChanges>();
    view.InteractionMode.bind(r).on<Interaction>(On::Create | On::Update);
    view.EditMode.bind(r).on<EditMode>(On::Create | On::Update);
    view.TransformPending.bind(r).on<PendingTransform>(On::Create | On::Update | On::Destroy);
    view.TransformEnd.bind(r).on<StartPivot>(On::Destroy);
    view.Theme.bind(r).on<ViewportTheme>(On::Create | On::Update);
    view.View.bind(r);
    [&]<typename... Cs>(TypeList<Cs...>) { (view.View.on<Cs>(On::Create | On::Update), ...); }(ViewValues{});
    auto &scene = r.Resources.emplace<SceneChanges>();
    scene.WorldTransform.bind(r).on<BoneDisplayScale>(On::Update);
    scene.LocalVisibility.bind(r).on<Visibility>(On::Create | On::Update | On::Destroy).on<SceneParent>(On::Create | On::Update | On::Destroy);
    scene.Parent.bind(r).on<ResetTransform>(On::Create | On::Destroy).on<SceneParent>(On::Create | On::Update | On::Destroy);
    scene.Hierarchy.bind(r).on<SceneParent>(On::Create | On::Update | On::Destroy).on<SceneChildren>(On::Create | On::Update | On::Destroy);
    scene.Membership.bind(r).on<SceneMembership>(On::Create | On::Update | On::Destroy);
    scene.Collections.bind(r).on<PassCollections>(On::Create | On::Update | On::Destroy).on<SceneCollection>(On::Create | On::Update | On::Destroy).on<LightLinks>(On::Create | On::Update | On::Destroy).on<CollisionFilter>(On::Create | On::Update | On::Destroy);
    scene.Names.bind(r).on<Name>(On::Create | On::Update | On::Destroy);
    // Deleted identities must still invalidate cached paths and API names.
    scene.Filters.bind(r).on<ViewportFilters>(On::Create | On::Update);
    scene.CollectionSites.bind(r, state::Clearing::Explicit).on<usd::KeptPrims>(On::Create | On::Update | On::Destroy).on<SceneCollection>(On::Destroy).on<ObjectKind>(On::Create | On::Update | On::Destroy).on<usd::PrimPath>(On::Create | On::Update | On::Destroy).on<Instance>(On::Update).on<ObjectMaterialVariants>(On::Create | On::Update | On::Destroy).on<MaterialSubsets>(On::Create | On::Update | On::Destroy).on<SceneLight>(On::Create | On::Destroy).on<ColliderShape>(On::Create | On::Destroy);
    scene.CollectionFacts.bind(r).on<usd::KeptPrims>(On::Create | On::Update | On::Destroy).on<ArmatureModifier>(On::Create | On::Destroy).on<PhysicsMotion>(On::Create | On::Update | On::Destroy).on<CollisionExclusions>(On::Create | On::Destroy).on<ColliderShape>(On::Update).on<SceneLight>(On::Update);
    scene.Destroyed.bind(r, state::Clearing::Explicit).on<ObjectKind>(On::Destroy).on<BoneIndex>(On::Destroy);
    scene.ScaleLocked.bind(r).on<ScaleLocked>(On::Create | On::Destroy);
    for (auto *set : {&scene.TransformDirty, &scene.TransformDirtyLater}) {
        set->bind(r)
            .on<Transform>(On::Create | On::Update)
            .on<StackPose>(On::Create | On::Update | On::Destroy)
            .on<ResetTransform>(On::Create | On::Destroy)
            .on<PosedLocal>(On::Create | On::Update | On::Destroy)
            .on<UnkeyedPose>(On::Create | On::Update | On::Destroy)
            .on<SceneParent>(On::Create | On::Update | On::Destroy);
    }
    scene.PoseInputs.bind(r)
        .on<AnimationClips>(On::Create | On::Update | On::Destroy)
        .on<TransformStack>(On::Create | On::Update | On::Destroy)
        .on<Transform>(On::Create | On::Update)
        .on<UnkeyedPose>(On::Create | On::Update | On::Destroy);
    auto &armature = r.Resources.emplace<ArmatureChanges>();
    armature.BonePose.bind(r).on<BoneDelta>(On::Create | On::Update | On::Destroy);
    armature.Armature.bind(r).on<Armature>(On::Update);
    armature.BoneConstraints.bind(r).on<BoneConstraints>(On::Create | On::Update | On::Destroy);
    armature.SkinBinding.bind(r).on<ArmatureModifier>(On::Create | On::Update | On::Destroy);
    r.Resources.emplace<ConstraintTargets>();
    auto &animation = r.Resources.emplace<AnimationChanges>();
    animation.Edited.bind(r).on<AnimationClips>(On::Create | On::Update).on<Animations>(On::Update);
    // Managed sets forget destroyed owners. Invalidate the active channel list even when the whole node goes away.
    r.on_destroy<AnimationClips, [](state::Registry &r, state::Entity e) { r.Resources.get<AnimationChanges>().Edited.emplace(e); }>();
    r.on_destroy<AudioStrike, [](state::Registry &r, state::Entity) { r.Resources.get<AnimationChanges>().KeyframeSources.emplace(state::Document); }>();
    animation.KeyframeSources.bind(r).on<AudioStrike>(On::Create | On::Update).on<TimelineRange>(On::Create | On::Update).on<MeshMaterialSlotSelection>(On::Create | On::Update | On::Destroy).on<graph::MaterialProgram>(On::Create | On::Update | On::Destroy);
    // Nodes tracks item titles and references and graph labels.
    // Pages tracks page membership and subgraph use counts.
    // Fields tracks removal of components exposed through value ports.
    auto &graph = r.Resources.emplace<graph::GraphChanges>();
    const auto bind = [&]<typename... Cs>(state::DirtySet &set, TypeList<Cs...>) {
        set.bind(r, state::Clearing::Explicit);
        (set.on<Cs>(On::Create | On::Update | On::Destroy), ...);
    };
    bind(
        graph.Nodes,
        TypeList<
            ObjectKind, BoneIndex, Scene, PhysicsMaterial, CollisionSystem, CollisionFilter, JointDescription, graph::SubgraphItems, graph::GeometryGraph,
            Name, SceneParent, ObjectGeometry, Instance, ArmatureModifier, BoneConstraints, PhysicsMotion, ColliderShape, ColliderMaterial, PhysicsJoint, TriggerNodes, CollisionExclusions,
            EvaluatedMesh, MeshHandle>{}
    );
    graph::ForEachKind([&]<typename K> {
        if constexpr (requires { &K::Operation; }) graph.Nodes.on<K>(On::Update);
    });
    bind(graph.Pages, TypeList<SceneMembership, ArmatureObject, Material, Image, Udim, graph::SubgraphItems, graph::GraphPlacements, graph::GraphNode, graph::Subgraph>{});
    bind(graph.Cells, TypeList<graph::GraphLayout>{});
    action::TrackFieldRemovals(graph.Fields.bind(r, state::Clearing::Explicit));
}
