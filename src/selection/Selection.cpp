#include "selection/Selection.h"
#include "SortUnique.h"
#include "TransformMath.h"
#include "render/SceneUpdates.h"

#include "armature/ArmatureComponents.h"
#include "graph/Graph.h"
#include "mesh/Mesh.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewportInteractionState.h"

using std::ranges::find;

bool VisibleInViewport(const state::Registry &r, state::Entity e) {
    return e != state::Null && !HiddenIn(r, e, FrameScene(r));
}

static auto SceneSelection(const state::Registry &r, bool visibleOnly) {
    return r.view<const Selected>() | std::views::filter([&r, scene = FrameScene(r), visibleOnly](state::Entity e) { return visibleOnly ? !HiddenIn(r, e, scene) : InScene(r, e, scene); });
}

std::vector<state::Entity> SelectedIn(const state::Registry &r, bool visibleOnly) { return SceneSelection(r, visibleOnly) | std::ranges::to<std::vector>(); }
bool HasSelectedIn(const state::Registry &r, bool visibleOnly) { return !SceneSelection(r, visibleOnly).empty(); }

static auto SceneInstancers(const state::Registry &r) {
    return r.view<const PlacementSelection>(state::Documents) | std::views::filter([&r, scene = FrameScene(r)](state::Entity e) {
               return !r.get<const PlacementSelection>(e).Placements.empty() && InScene(r, e, scene);
           });
}

std::vector<state::Entity> SelectedInstancers(const state::Registry &r) { return SceneInstancers(r) | std::ranges::to<std::vector>(); }
bool HasSelectedPlacements(const state::Registry &r) { return !SceneInstancers(r).empty(); }

state::Entity ViewportMesh(const state::Registry &r) {
    const auto &flags = r.get<const SelectionFlags>(state::Document);
    if (flags.Meshes.empty()) return state::Null;
    if (const auto active = FindActiveEntity(r); active != state::Null && flags.Visible.contains_index(state::Index(active))) {
        const auto mesh = GetMeshEntity(r, active);
        if (std::ranges::binary_search(flags.Meshes, mesh)) return mesh;
    }
    return flags.Meshes.front();
}

std::vector<state::Entity> EditedMeshes(const state::Registry &r) {
    if (const auto *task = r.try_get<const graph::SelectionEditing>(state::Document)) return {task->Mesh};
    std::vector<state::Entity> meshes;
    for (const auto e : r.view<const Selected>()) {
        if (const auto mesh = GetMeshEntity(r, e); mesh != state::Null) meshes.push_back(mesh);
    }
    SortUnique(meshes);
    return meshes;
}

state::Entity FindArmatureObject(const state::Registry &r, state::Entity e) {
    if (e == state::Null) return state::Null;
    if (r.all_of<ArmatureObject>(e)) return e;
    if (const auto *sub = r.try_get<SubElementOf>(e); sub && r.all_of<ArmatureObject>(sub->Parent)) return sub->Parent;
    return state::Null;
}

state::Entity FindActiveBone(const state::Registry &r) {
    state::Entity result = state::Null;
    for (const auto e : r.view<BoneActive>()) {
        assert(result == state::Null && "Multiple BoneActive entities");
        result = e;
    }
    return result;
}

bool IsBoneEditMode(const state::Registry &r) {
    if (r.all_of<graph::SelectionEditing>(state::Document)) return false;
    if (r.get<const Interaction>(state::Document).Mode != InteractionMode::Edit) return false;
    return FindArmatureObject(r, FindActiveEntity(r)) != state::Null;
}

vec3 EditSelectionCenter(const state::Registry &r) {
    const auto element = r.get<const EditMode>(state::Document).Value;
    vec3 center{};
    uint32_t vertex_count = 0;
    const auto &primaries = r.get<const EditPrimaries>(state::Document);
    const auto &target = r.get<const ShapeTarget>(state::Document);
    for (const auto &[mesh_entity, object_entity] : primaries.Transformable) {
        const auto *stats = GetElementSelectionSummary(r, mesh_entity, element);
        if (!stats || stats->SelectedVertexCount == 0) continue;
        const auto &world = *WorldTransformOf(r, object_entity);
        center += float(stats->SelectedVertexCount) * world.P + world.Linear * (stats->PositionSum + (target.Mesh == mesh_entity ? primaries.SelectedShapeOffset : vec3{}));
        vertex_count += stats->SelectedVertexCount;
    }
    return vertex_count > 0 ? center / float(vertex_count) : center;
}

StartPivot TransformPivot(const state::Registry &r) {
    const auto &roots = r.get<const TransformRoots>(state::Document);
    // Selection, position edits and history restores update the persistent aggregates used for the edit center.
    const bool mesh_edit = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit && !IsBoneEditMode(r);
    return {mesh_edit ? EditSelectionCenter(r) : roots.PivotPosition, roots.PivotRotation};
}

bool CanDuplicate(const state::Registry &r, bool visibleOnly) {
    if (r.get<const Interaction>(state::Document).Mode == InteractionMode::Pose) return false;
    if (IsBoneEditMode(r)) return visibleOnly ? r.get<const SelectionFlags>(state::Document).HasTransformTarget : !r.view<BoneSelection>().empty();
    return HasSelectedIn(r, visibleOnly);
}
bool CanDuplicateLinked(const state::Registry &r) { return CanDuplicate(r) && !IsBoneEditMode(r); }
bool CanDelete(const state::Registry &r) { return CanDuplicate(r); }

std::vector<ElementRange> GetElementRangesForSelected(const state::Registry &r, std::optional<Element> domain) {
    const auto element = domain.value_or(r.get<const EditMode>(state::Document).Value);
    std::vector<ElementRange> ranges;
    for (const auto mesh_entity : r.get<const SelectionFlags>(state::Document).Meshes) {
        if (!r.all_of<MeshElementSelection>(mesh_entity)) continue;
        const auto mesh = GetMesh(r, mesh_entity);
        if (const auto count = mesh.ElementCount(element); count > 0) {
            ranges.emplace_back(mesh_entity, count);
        }
    }
    return ranges;
}

void Select(state::Registry &r, state::Entity e) {
    r.clear<Selected, PlacementSelection>();
    if (e != state::Null) {
        r.clear<Active>();
        r.emplace<Active>(e);
        r.emplace<Selected>(e);
    }
}

void SelectBone(state::Registry &r, state::Entity e) {
    r.clear<BoneSelection>();
    if (e != state::Null) {
        r.clear<BoneActive>();
        r.emplace<BoneActive>(e);
        r.emplace<BoneSelection>(e);
    }
}

std::vector<SelectionHit> ResolveHits(state::Registry &r, std::span<const state::Entity> raw, bool bone_mode, bool merge_parts) {
    std::vector<SelectionHit> hits;
    std::vector<uint64_t> seen((r.DocumentCapacity() + 63) / 64);
    const auto first = [&](state::Entity target) {
        const auto index = state::Index(target);
        const auto bit = uint64_t{1} << index % 64;
        if (seen[index / 64] & bit) return false;
        seen[index / 64] |= bit;
        return true;
    };
    std::set<std::pair<state::Entity, uint32_t>> placements;
    const auto merge = [&](state::Entity target) {
        if (merge_parts) std::get<BoneHit>(*find(hits, target, HitEntity)).Part = BoneSel::Body;
    };
    // Select placed bones on the source rig.
    for (const auto e : raw) {
        if (bone_mode && r.all_of<BoneIndex>(e)) {
            const auto bone = PlacedSource(r, e);
            if (first(bone)) hits.emplace_back(BoneHit{{bone}, BoneSel::Body});
            else merge(bone);
        } else if (bone_mode && r.all_of<BoneSubPartOf>(e)) {
            const auto &sub = r.get<BoneSubPartOf>(e);
            const auto bone = PlacedSource(r, sub.BoneEntity);
            if (first(bone)) hits.emplace_back(BoneHit{{bone}, sub.IsTip ? BoneSel::Tip : BoneSel::Root});
            else merge(bone);
        } else if (!bone_mode) {
            const auto [target, placement] = SelectionOwner(r, r.all_of<SubElementOf>(e) ? r.get<SubElementOf>(e).Parent : e);
            if (placement != InvalidOffset) {
                if (placements.emplace(target, placement).second) hits.emplace_back(PlacementHit{{target}, placement});
            } else if (first(target)) {
                hits.emplace_back(ObjectHit{{target}});
            }
        }
    }
    return hits;
}
