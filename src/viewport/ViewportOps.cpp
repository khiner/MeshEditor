#include "viewport/ViewportOps.h"
#include "state/Registry.h"

#include "action/Bone.h"
#include "action/Nodes.h"
#include "action/Object.h"
#include "audio/SoundVertices.h"
#include "gpu/ViewportTheme.h"
#include "graph/Graph.h"
#include "mesh/MeshStore.h"
#include "render/ObjectGeometry.h"
#include "scene/Entity.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "viewport/InteractionComponents.h"

bool CanEnterInteractionMode(const state::Registry &r, InteractionMode mode) {
    switch (mode) {
        case InteractionMode::Object: return true;
        case InteractionMode::Pose:
        case InteractionMode::Edit: {
            if (const auto arm = FindArmatureObject(r, FindActiveEntity(r)); arm != state::Null) return VisibleInViewport(r, arm);
            if (mode == InteractionMode::Pose) return false;
            const auto &flags = r.get<const SelectionFlags>(state::Document);
            const auto volume = [&](state::Entity mesh) {
                const auto *record = TryRecordOf(r, mesh);
                return record && !record->Grids.empty();
            };
            return !flags.Meshes.empty() && flags.AllMeshes && std::ranges::none_of(flags.Meshes, volume);
        }
        case InteractionMode::Excite: return std::ranges::any_of(r.view<const SoundVertices>(), [&](auto e) { return VisibleInViewport(r, e); });
    }
}

bool SetInteractionMode(state::Registry &r, InteractionMode mode) {
    const auto current_mode = r.get<const Interaction>(state::Document).Mode;
    if (current_mode == mode) return false;

    if (!CanEnterInteractionMode(r, mode)) return false;

    if (current_mode == InteractionMode::Edit) r.replace<ShapeTarget>(state::Document);
    r.clear<VertexForce>();
    if (current_mode == InteractionMode::Excite) {
        std::vector<state::Entity> unselected;
        for (const auto [_, geometry, __] : r.view<const ObjectGeometry, const SoundVertices>().each()) {
            if (HasMesh(r, geometry.Entity) && !r.all_of<MeshElementSelection>(geometry.Entity)) unselected.push_back(geometry.Entity);
        }
        SortUnique(unselected);
        ApplyEditSelectionCommand(r, unselected | std::views::transform([](state::Entity mesh) { return ElementRange{mesh, 0u}; }) | std::ranges::to<std::vector>(), Element::Vertex, EditSelectionOperation::Clear);
        RefreshElementSelectionSummaries(r, unselected, Element::None);
        for (const auto [mesh_entity, baseline] : r.view<const ExciteSelectionBaseline>().each()) graph::SetMeshSelection(r, mesh_entity, &baseline.Selection);
        r.clear<ExciteSelectionBaseline>();
    } else if (mode == InteractionMode::Excite) {
        for (const auto mesh_entity : r.view<const MeshElementSelection, const EvaluatedMesh>()) r.emplace<ExciteSelectionBaseline>(mesh_entity, action::nodes::MeshSelection(r, mesh_entity));
    }

    if (mode == InteractionMode::Edit && FindArmatureObject(r, FindActiveEntity(r)) == state::Null) {
        const auto active = ViewportMesh(r);
        if (const auto id = DrawnStoreId(r, active); id && r.Resources.get<const MeshStore>().Get(*id).PointData.Count && r.get<const EditMode>(state::Document).Value != Element::Vertex)
            r.patch<EditMode>(state::Document, [](auto &edit) { edit.Value = Element::Vertex; });
    }
    r.patch<Interaction>(state::Document, [mode](auto &s) { s.Mode = mode; });
    HoldElementSelections(r);
    r.patch<ViewportTheme>(state::Document, [](auto &) {});
    return true;
}

void Delete(const state::Registry &r) {
    if (IsBoneEditMode(r)) action::Emit(action::bone::DeleteSelected{});
    else action::Emit(action::object::Delete{.VisibleOnly = true});
}
void Duplicate(const state::Registry &r) {
    if (IsBoneEditMode(r)) action::Emit(action::bone::DuplicateSelected{});
    else action::Emit(action::object::Duplicate{.VisibleOnly = true}, action::Phase::Stage);
}
