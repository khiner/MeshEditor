#include "viewport/ViewportOps.h"
#include "state/Registry.h"

#include "action/Bone.h"
#include "action/Object.h"
#include "audio/SoundVertices.h"
#include "gpu/ViewportTheme.h"
#include "mesh/MeshStore.h"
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
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<ElementRange> initialize_selection;
    const auto edit_ranges = [&](Element element) {
        std::vector<ElementRange> ranges;
        if (element == Element::None) return ranges;
        for (const auto mesh_entity : r.view<const MeshElementSelection, const EvaluatedMesh>()) {
            const auto mesh = GetMesh(r, mesh_entity);
            const auto count = mesh.ElementCount(element);
            if (count > 0) ranges.emplace_back(mesh_entity, count);
        }
        return ranges;
    };

    if (current_mode == InteractionMode::Excite) {
        if (const auto *baseline = r.try_get<const ExciteSelectionBaseline>(state::Document)) {
            const auto ranges = edit_ranges(baseline->Mode);
            ApplyEditSelectionCommand(r, ranges, baseline->Mode, EditSelectionOperation::RestoreBaseline);
            for (const auto &range : ranges) {
                const auto &summary = meshes.GetSelectionSummary(*DrawnStoreId(r, range.MeshEntity));
                if (summary.ActiveHandle < range.Count) r.emplace_or_replace<MeshActiveElement>(range.MeshEntity, summary.ActiveHandle);
                else r.remove<MeshActiveElement>(range.MeshEntity);
            }
        }
        r.remove<ExciteSelectionBaseline>(state::Document);
    } else if (mode == InteractionMode::Excite) {
        const auto edit_element = r.get<const EditMode>(state::Document).Value;
        const auto ranges = edit_ranges(edit_element);
        ApplyEditSelectionCommand(r, ranges, edit_element, EditSelectionOperation::CaptureBaseline);
        r.emplace_or_replace<ExciteSelectionBaseline>(state::Document, edit_element);
    }

    std::vector<state::Entity> converting;
    if (mode == InteractionMode::Edit && FindArmatureObject(r, FindActiveEntity(r)) == state::Null) {
        const auto active = ViewportMesh(r);
        if (const auto id = DrawnStoreId(r, active); id && meshes.Get(*id).PointData.Count && r.get<const EditMode>(state::Document).Value != Element::Vertex)
            r.patch<EditMode>(state::Document, [](auto &edit) { edit.Value = Element::Vertex; });
        // Initialize only selected meshes without saved selection.
        // Preserve existing selections across element mode conversion.
        if (const auto edit_element = r.get<const EditMode>(state::Document).Value; edit_element != Element::None) {
            std::vector<state::Entity> taking;
            for (const auto mesh_entity : r.get<const SelectionFlags>(state::Document).Meshes) {
                if (r.all_of<MeshElementSelection>(mesh_entity)) {
                    const auto id = *DrawnStoreId(r, mesh_entity);
                    if (meshes.Get(id).SelectionSummary.Count && meshes.GetSelectionSummary(id).Mode != edit_element) converting.push_back(mesh_entity);
                    continue;
                }
                if (GetMesh(r, mesh_entity).ElementCount(edit_element) == 0) continue;
                taking.push_back(mesh_entity);
            }
            for (const auto mesh_entity : taking) {
                const auto mesh = GetMesh(r, mesh_entity);
                r.emplace<MeshElementSelection>(mesh_entity);
                initialize_selection.emplace_back(
                    mesh_entity, mesh.ElementCount(edit_element)
                );
            }
        }
    }
    r.patch<Interaction>(state::Document, [mode](auto &s) { s.Mode = mode; });
    ConvertElementSelections(r, converting, r.get<const EditMode>(state::Document).Value);
    if (!initialize_selection.empty()) {
        ApplyEditSelectionCommand(r, initialize_selection, r.get<const EditMode>(state::Document).Value, EditSelectionOperation::Fill);
    }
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
