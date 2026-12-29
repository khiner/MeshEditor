#include "action/Selection.h"
#include "Variant.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "armature/ArmatureComponents.h"
#include "mesh/MeshStore.h"
#include "render/SceneUpdates.h"
#include "scene/Entity.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "viewport/InteractionComponents.h"
#include "viewport/Viewport.h"

namespace action::selection {
ApplyTreeSelection SelectNodes(const state::Registry &r, std::vector<state::Entity> nodes, state::Entity active) {
    using Clear = ApplyTreeSelection::ClearKind;
    const bool bones = !nodes.empty() && std::ranges::all_of(nodes, [&](auto e) { return r.all_of<BoneIndex>(e); });
    const auto count = uint32_t(nodes.size());
    return {.Entities = std::move(nodes), .SelectCount = count, .NavToActive = active, .Clear = bones ? Clear::BonesOnly : Clear::All};
}

namespace {
// InvalidOffset clears active placement and empty placement selections are removed.
void SetActivePlacement(state::Registry &r, state::Entity object, uint32_t placement) {
    std::vector<state::Entity> emptied;
    for (const auto [e, selection] : r.view<const PlacementSelection>().each()) {
        const auto active = e == object ? placement : InvalidOffset;
        if (selection.Active == active) continue;
        r.patch<PlacementSelection>(e, [&](auto &s) { s.Active = active; });
        if (selection.Placements.empty() && active == InvalidOffset) emptied.push_back(e);
    }
    for (const auto e : emptied) r.remove<PlacementSelection>(e);
}
} // namespace

void Apply(state::Registry &r, const Action &action) {
    auto merge_bone_sel = [&](state::Entity e, const std::optional<BoneSel> &part, bool additive) {
        const auto sel = part ? BoneSelection::From(*part) : BoneSelection{};
        const auto *cur = r.try_get<BoneSelection>(e);
        r.emplace_or_replace<BoneSelection>(e, additive && cur ? *cur | sel : sel);
    };
    // Click selection ends an active box-select drag.
    auto end_box_select_interaction = [&] { r.remove<AdditiveBoxSelectBaseline>(state::Document); };
    // Use entity tags for scene objects and document items and read object transforms for pivots and gizmos.
    const auto object = [&](state::Entity e) {
        if (e == state::Null || r.valid(e)) return true;
        Fail(r, "The item to select does not exist");
        return false;
    };
    std::visit(
        overloaded{
            [&](Select a) {
                if (!object(a.Entity)) return;
                end_box_select_interaction();
                if (a.Placement == InvalidOffset) return ::Select(r, a.Entity);
                ::Select(r, state::Null);
                r.clear<Active>();
                r.emplace<PlacementSelection>(a.Entity, std::set{a.Placement}, a.Placement);
            },
            [&](ToggleSelected a) {
                if (a.Entity == state::Null || !object(a.Entity)) return;
                end_box_select_interaction();
                if (a.Placement != InvalidOffset) {
                    auto selection = r.all_of<PlacementSelection>(a.Entity) ? r.get<const PlacementSelection>(a.Entity) : PlacementSelection{};
                    if (!selection.Placements.erase(a.Placement)) selection.Placements.insert(a.Placement);
                    if (selection.Placements.empty() && selection.Active == InvalidOffset) r.remove<PlacementSelection>(a.Entity);
                    else r.emplace_or_replace<PlacementSelection>(a.Entity, std::move(selection));
                } else if (r.all_of<Selected>(a.Entity)) r.remove<Selected>(a.Entity);
                else r.emplace_or_replace<Selected>(a.Entity);
            },
            [&](SelectBone a) {
                end_box_select_interaction();
                ::SelectBone(r, a.Entity);
                if (a.Part) merge_bone_sel(a.Entity, a.Part, a.Additive);
            },
            [&](ExtendActive a) {
                if (a.Entity == state::Null || !object(a.Entity)) return;
                end_box_select_interaction();
                r.clear<Active>();
                if (a.Placement != InvalidOffset) {
                    if (!r.all_of<PlacementSelection>(a.Entity)) r.emplace<PlacementSelection>(a.Entity);
                    r.patch<PlacementSelection>(a.Entity, [&](auto &selection) { selection.Placements.insert(a.Placement); });
                } else {
                    r.emplace<Active>(a.Entity);
                    r.emplace_or_replace<Selected>(a.Entity);
                }
                SetActivePlacement(r, a.Entity, a.Placement);
            },
            [&](ExtendBoneActive a) {
                end_box_select_interaction();
                r.clear<BoneActive>();
                r.emplace<BoneActive>(a.Entity);
                if (!r.all_of<BoneSelection>(a.Entity)) r.emplace<BoneSelection>(a.Entity, false, false, false);
                if (a.Part) merge_bone_sel(a.Entity, a.Part, a.Additive);
            },
            [&](DeselectAll) {
                end_box_select_interaction();
                const auto interaction_mode = r.get<const Interaction>(state::Document).Mode;
                if (interaction_mode == InteractionMode::Pose || IsBoneEditMode(r)) {
                    r.clear<BoneSelection>();
                } else if (interaction_mode == InteractionMode::Edit) {
                    const auto element = r.get<const EditMode>(state::Document).Value;
                    const auto ranges = GetElementRangesForSelected(r);
                    for (const auto &range : ranges) {
                        r.remove<MeshActiveElement>(range.MeshEntity);
                    }
                    ApplyEditSelectionCommand(r, ranges, element, EditSelectionOperation::Clear);
                    for (const auto &range : ranges) nodes::CaptureActiveSelection(r, range.MeshEntity);
                } else {
                    r.clear<Selected, PlacementSelection>();
                }
            },
            // GPU selection resolves the rectangle after action application, against the viewport the gesture was emitted in.
            [&](const ApplyBoxSelect &a) { r.emplace_or_replace<PendingBoxSelect>(state::Document, a.Box, a.Additive, FindActiveViewport(r)); },
            [&](const Pick &a) {
                const auto &pick = a.Hit;
                const bool shift = a.Shift;
                const bool bone_mode = r.get<const Interaction>(state::Document).Mode == InteractionMode::Pose || IsBoneEditMode(r);
                const auto entity = pick ? HitEntity(*pick) : state::Null;
                const auto part = pick ? HitPart(*pick) : std::nullopt;
                const auto *placed = pick ? std::get_if<PlacementHit>(&*pick) : nullptr;
                const auto placement = placed ? placed->Placement : InvalidOffset;
                if (pick && (bone_mode != part.has_value() || (bone_mode ? !r.all_of<BoneIndex>(entity) : !object(entity)))) return;
                const auto *placements = placed ? r.try_get<const PlacementSelection>(entity) : nullptr;
                const bool active = placed ? placements && placements->Active == placement : entity == (bone_mode ? FindActiveBone(r) : FindActiveEntity(r));
                if (pick && shift) {
                    if (active && !bone_mode) Apply(r, ToggleSelected{entity, placement});
                    else if (bone_mode) Apply(r, ExtendBoneActive{entity, part, true});
                    else Apply(r, ExtendActive{entity, placement});
                } else if (pick || !shift) {
                    if (pick && bone_mode) Apply(r, SelectBone{entity, part, false});
                    else if (pick) Apply(r, Select{entity, placement});
                    else Apply(r, DeselectAll{});
                }
            },
            [&](const ApplyEditElementClick &a) {
                end_box_select_interaction();
                const auto edit_mode = r.get<const EditMode>(state::Document).Value;
                const auto ranges = GetElementRangesForSelected(r);
                const auto hit = ApplyEditElementPick(r, ranges, edit_mode, a.Hit, a.Toggle);
                if (!a.Toggle) {
                    for (const auto &range : ranges) r.remove<MeshActiveElement>(range.MeshEntity);
                }
                if (hit) {
                    const auto mesh_entity = hit->MeshEntity;
                    const auto &summary = r.Resources.get<const MeshStore>().GetSelectionSummary(*DrawnStoreId(r, mesh_entity));
                    if (summary.ActiveHandle == InvalidOffset) r.remove<MeshActiveElement>(mesh_entity);
                    else {
                        r.emplace_or_replace<MeshActiveElement>(mesh_entity, summary.ActiveHandle);
                        if (edit_mode == Element::Vertex) r.emplace_or_replace<MeshActiveVertex>(mesh_entity, summary.ActiveHandle);
                    }
                }
                for (const auto &range : ranges) nodes::CaptureActiveSelection(r, range.MeshEntity);
            },
            [&](const ApplyTreeSelection &a) {
                using Clear = ApplyTreeSelection::ClearKind;
                for (const auto e : a.ToSelect()) {
                    if (!r.all_of<BoneIndex>(e) && !object(e)) return;
                }
                if (a.Clear == Clear::BonesOnly) r.clear<BoneSelection>();
                else if (a.Clear == Clear::All) r.clear<Selected, BoneSelection, PlacementSelection>();
                const auto place = [&](state::Entity e, bool selected) {
                    if (r.all_of<BoneIndex>(e)) {
                        if (selected) r.emplace_or_replace<BoneSelection>(e);
                        else if (r.all_of<BoneSelection>(e)) r.remove<BoneSelection>(e);
                    } else if (selected && !r.all_of<Selected>(e)) {
                        r.emplace<Selected>(e);
                    } else if (!selected && r.all_of<Selected>(e)) {
                        r.remove<Selected>(e);
                    }
                };
                for (const auto e : a.ToSelect()) place(e, true);
                for (const auto e : a.ToDeselect()) place(e, false);
                if (a.NavToActive != state::Null) {
                    if (r.all_of<BoneIndex>(a.NavToActive)) {
                        if (r.all_of<BoneSelection>(a.NavToActive)) {
                            r.clear<BoneActive>();
                            r.emplace<BoneActive>(a.NavToActive);
                        }
                    } else if (r.all_of<Selected>(a.NavToActive)) {
                        r.clear<Active>();
                        r.emplace<Active>(a.NavToActive);
                        SetActivePlacement(r, a.NavToActive, InvalidOffset);
                    }
                }
            },
            [&](SelectAll) {
                const auto interaction_mode = r.get<const Interaction>(state::Document).Mode;
                const auto active_entity = FindActiveEntity(r);
                const auto arm_obj_entity = FindArmatureObject(r, active_entity);
                const bool bone_select = interaction_mode == InteractionMode::Pose || (interaction_mode == InteractionMode::Edit && arm_obj_entity != state::Null);
                if (bone_select) {
                    if (arm_obj_entity == state::Null || HiddenIn(r, arm_obj_entity, FrameScene(r))) return;
                    const auto &arm_obj = r.get<const ArmatureObject>(arm_obj_entity);
                    r.clear<BoneActive, BoneSelection>();
                    for (const auto bone_entity : arm_obj.BoneEntities) r.emplace<BoneSelection>(bone_entity);
                    if (!arm_obj.BoneEntities.empty()) r.emplace<BoneActive>(arm_obj.BoneEntities.back());
                } else if (interaction_mode == InteractionMode::Edit) {
                    const auto element = r.get<const EditMode>(state::Document).Value;
                    const auto ranges = GetElementRangesForSelected(r);
                    ApplyEditSelectionCommand(r, ranges, element, EditSelectionOperation::Fill);
                    for (const auto &range : ranges) nodes::CaptureActiveSelection(r, range.MeshEntity);
                } else if (interaction_mode == InteractionMode::Object) {
                    // Select scene objects only, excluding placements and placed entities.
                    r.clear<Selected, PlacementSelection>();
                    const auto scene = FrameScene(r);
                    for (const auto e : r.view<const ObjectKind>(state::Documents)) {
                        if (!r.all_of<SubElementOf>(e) && !HiddenIn(r, e, scene)) r.emplace<Selected>(e);
                    }
                }
            },
        },
        action
    );
}
} // namespace action::selection
