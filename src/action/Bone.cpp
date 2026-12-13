#include "action/Bone.h"
#include "TransformMath.h"
#include "Variant.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "object/ObjectOps.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "selection/Selection.h"
#include "selection/SelectionComponents.h"
#include "timeline/Timeline.h"
#include "viewport/GizmoDrag.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewportInteractionState.h"

#include <format>
#include <map>
#include <unordered_set>

namespace {
// After AddBone/RemoveBone, publish the armature's structure and re-evaluate the current frame.
void RebuildBoneStructure(state::Registry &r, state::Entity arm_data_entity) {
    r.patch<Armature>(arm_data_entity, [](Armature &armature) {
        armature.FinalizeStructure();
        armature.RecomputeRestWorld();
    });
    r.edit<LastEvaluatedFrame>(state::Document).Value = -1;
}

// The bone an action edits: the given bone, or else the active bone.
state::Entity EditedBone(const state::Registry &r, state::Entity bone) { return bone != state::Null ? bone : FindActiveBone(r); }

// Writes the position and rotation of the bone's delta from its edited local transform, and keeps the delta's scale.
// A drag moves the delta it started from by the drag's motion since its start, so the delta holds no effect of the bone's constraints.
// Any other edit sets the delta's position or rotation where it changes the pose's.
void CommitBonePose(state::Registry &r, state::Entity bone, const Transform &edited) {
    const auto &armature = r.get<const Armature>(r.get<const ArmatureObject>(r.get<const SubElementOf>(bone).Parent).Entity);
    const auto &rest = armature.Bones[r.get<const BoneIndex>(bone).Index].RestLocal;
    const auto &delta = r.get<const BoneDelta>(bone).Value;
    const auto edited_delta = AbsoluteToDelta(rest, {edited.P, edited.R, rest.S});
    const auto next = [&] {
        if (const auto *start = r.try_get<const StartTransform>(bone)) {
            const auto &pd = start->ParentDelta;
            const auto grab = AbsoluteToDelta(rest, {.P = Conjugate(pd.R) * ((start->T.P - pd.P) / pd.S), .R = Conjugate(pd.R) * start->T.R, .S = start->T.S / pd.S});
            return AbsoluteToDelta(rest, ComposeWithDelta(rest, ComposeWithDelta(r.get<const StartBoneDelta>(bone).Value, AbsoluteToDelta(grab, edited_delta))));
        }
        const auto &shown = r.get<const PosedLocal>(bone).Value;
        return Transform{.P = edited.P != shown.P ? edited_delta.P : delta.P, .R = edited.R != shown.R ? edited_delta.R : delta.R};
    }();
    if (next.P != delta.P || next.R != delta.R) r.replace<BoneDelta>(bone, Transform{next.P, next.R, delta.S});
}

// Gives each document armature object that draws the armature the entities of its new bones, and returns the bone's entity on `arm_obj_entity`.
// `display_scales` contains every bone's display scale, in bone order.
state::Entity AddBoneEntity(state::Registry &r, state::Entity arm_obj_entity, BoneId bone_id, std::span<const float> display_scales) {
    const auto data = r.get<const ArmatureObject>(arm_obj_entity).Entity;
    const auto &armature = r.get<const Armature>(data);
    for (const auto object : SortedEntities(r.view<const ArmatureObject>(state::Documents))) {
        if (r.get<const ArmatureObject>(object).Entity != data) continue;
        auto &arm_obj = r.edit<ArmatureObject>(object);
        for (uint32_t index = arm_obj.BoneEntities.size(); index < armature.Bones.size(); ++index) {
            const auto parent = armature.Bones[index].ParentIndex;
            const auto parent_entity = parent == InvalidBoneIndex ? object : arm_obj.BoneEntities[parent];
            const auto bone = ::CreateBoneEntity(r, object, armature, index, parent_entity, display_scales[index]);
            ::CreateBoneJoints(r, object, bone, arm_obj.JointEntity);
            arm_obj.BoneEntities.push_back(bone);
        }
    }
    return r.get<const ArmatureObject>(arm_obj_entity).BoneEntities[*armature.FindBoneIndex(bone_id)];
}

void RemoveBoneEntities(state::Registry &r, state::Entity object, const Armature &armature, std::span<const uint32_t> indices) {
    auto &arm_obj = r.edit<ArmatureObject>(object);
    std::vector<state::Entity> destroyed;
    for (const auto index : indices) {
        const auto bone_entity = arm_obj.BoneEntities[index];
        const auto &bone = armature.Bones[index];
        const auto grandparent = bone.ParentIndex == InvalidBoneIndex ? object : arm_obj.BoneEntities[bone.ParentIndex];
        const auto &joints = r.get<const BoneJointEntities>(bone_entity);
        destroyed.insert(destroyed.end(), {joints.Head, joints.Tail});
        const auto children = Children{&r, bone_entity} | std::ranges::to<std::vector>();
        for (const auto child : children) {
            // A child bone's rest composes with the removed bone's in Armature::RemoveBone.
            if (!r.all_of<BoneIndex>(child)) {
                const auto ct = *ComposedLocal(r, child);
                const auto t = ComposeLocalTransforms(bone.RestLocal, ct);
                CommitEditedLocal(r, child, Transform{t.P, t.R, r.all_of<ScaleLocked>(child) ? ct.S : t.S});
            }
            SetParent(r, child, grandparent);
        }
        Unlink(r, bone_entity);
        destroyed.push_back(bone_entity);
    }
    r.destroy(destroyed);
    for (const auto index : indices) arm_obj.BoneEntities.erase(arm_obj.BoneEntities.begin() + index);
    for (uint32_t i = 0; i < arm_obj.BoneEntities.size(); ++i) {
        const auto bone = arm_obj.BoneEntities[i];
        if (r.get<const BoneIndex>(bone).Index != i) r.replace<BoneIndex>(bone, i);
    }
}
} // namespace

namespace action {
void CommitEditedLocals(state::Registry &r, std::span<const std::pair<state::Entity, Transform>> edits) {
    const bool edit_mode = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit;
    // Each armature's rests are set once for all its edited bones, since a set keeps the rest world transform of each bone it does not edit.
    std::map<state::Entity, std::vector<std::pair<uint32_t, Transform>>> rests;
    for (const auto &[e, edited] : edits) {
        if (!r.all_of<BoneIndex>(e)) CommitEditedLocal(r, e, edited);
        else if (edit_mode) rests[r.get<const ArmatureObject>(r.get<const SubElementOf>(e).Parent).Entity].emplace_back(r.get<const BoneIndex>(e).Index, edited);
        else CommitBonePose(r, e, edited);
    }
    for (const auto &[data, edited] : rests) r.patch<Armature>(data, [&](Armature &armature) { SetRestLocals(armature, edited); });
}
} // namespace action

namespace action::bone {
void Apply(state::Registry &r, const Action &action) {
    std::visit(
        overloaded{
            [&](Add) {
                const auto active_entity = FindActiveEntity(r);
                const auto arm_obj_entity = FindArmatureObject(r, active_entity);
                if (arm_obj_entity == state::Null) return;

                auto &armature = r.edit<Armature>(r.get<ArmatureObject>(arm_obj_entity).Entity);
                const auto &arm_wt = *WorldTransformOf(r, arm_obj_entity);
                const auto new_id = armature.AddBone("Bone", {}, {.P = (Conjugate(Normalize(arm_wt.R)) * -arm_wt.P) / arm_wt.S});
                RebuildBoneStructure(r, r.get<ArmatureObject>(arm_obj_entity).Entity);

                const auto added = AddBoneEntity(r, arm_obj_entity, new_id, ComputeBoneDisplayScales(armature));
                r.clear<BoneSelection, BoneActive>();
                r.emplace<BoneSelection>(added, BoneSelection{false, true, false});
                r.emplace<BoneActive>(added);
            },
            [&](Extrude) {
                const auto arm_obj_entity = FindArmatureObject(r, FindActiveEntity(r));
                if (arm_obj_entity == state::Null) return;

                auto &arm_obj = r.edit<ArmatureObject>(arm_obj_entity);
                auto &armature = r.edit<Armature>(arm_obj.Entity);

                // Extrude tips and bodies as children, and roots as siblings.
                // Skip a root when its parent tip is selected.
                std::vector<BoneId> new_bone_ids;
                std::vector<uint32_t> updated_parent_indices;
                for (const auto e : r.view<BoneSelection, BoneIndex>()) {
                    if (r.get<SubElementOf>(e).Parent != arm_obj_entity) continue;
                    const auto idx = r.get<BoneIndex>(e).Index;
                    const auto &bone = armature.Bones[idx];
                    const auto *parts = r.try_get<const BoneSelection>(e);
                    const bool from_tip = !(parts && parts->Root && !parts->Tip && !parts->Body);
                    if (!from_tip) {
                        if (bone.ParentIndex != InvalidBoneIndex) {
                            const auto *pp = r.try_get<const BoneSelection>(arm_obj.BoneEntities[bone.ParentIndex]);
                            if (pp && pp->Tip) continue;
                        }
                        const auto parent = bone.ParentBoneId == InvalidBoneId ? std::optional<BoneId>{} : std::optional{bone.ParentBoneId};
                        new_bone_ids.emplace_back(armature.AddBone("", parent, bone.RestLocal));
                    } else {
                        new_bone_ids.emplace_back(armature.AddBone("", bone.Id, {.P = vec3{0, r.get<BoneDisplayScale>(e).Value, 0}}));
                        updated_parent_indices.emplace_back(idx);
                    }
                }
                if (new_bone_ids.empty()) return;

                RebuildBoneStructure(r, arm_obj.Entity);
                r.clear<BoneSelection, BoneActive>();

                const auto display_scales = ComputeBoneDisplayScales(armature);
                // The new bones are selected at their tips, and the last one becomes active.
                auto added = state::Null;
                for (const auto id : new_bone_ids) {
                    added = AddBoneEntity(r, arm_obj_entity, id, display_scales);
                    r.replace<BoneDisplayScale>(added, 0.f);
                    r.emplace<BoneSelection>(added, BoneSelection{false, true, false});
                }
                r.emplace<BoneActive>(added);
                for (const auto idx : updated_parent_indices) {
                    r.replace<BoneDisplayScale>(arm_obj.BoneEntities[idx], display_scales[idx]);
                }
                r.emplace_or_replace<StartScreenTransform>(state::Document, TransformGizmo::TransformType::Translate);
            },
            [&](DuplicateSelected) {
                const auto arm_obj_entity = FindArmatureObject(r, FindActiveEntity(r));
                if (arm_obj_entity == state::Null) return;

                auto &armature = r.edit<Armature>(r.get<ArmatureObject>(arm_obj_entity).Entity);
                std::unordered_set<std::string> names;
                for (const auto &bone : armature.Bones) names.insert(bone.Name);
                const auto unique_name = [&](std::string_view base) {
                    for (uint32_t i = 1;; ++i) {
                        if (auto c = std::format("{}.{:03d}", base, i); names.insert(c).second) return c;
                    }
                };
                std::unordered_map<BoneId, BoneId> orig_to_new;
                std::vector<std::pair<state::Entity, BoneId>> duplicated; // {original entity, new bone id}
                for (const auto e : r.view<BoneSelection, BoneIndex>()) {
                    if (r.get<SubElementOf>(e).Parent != arm_obj_entity) continue;
                    const auto &bone = armature.Bones[r.get<BoneIndex>(e).Index];
                    const auto parent = bone.ParentBoneId == InvalidBoneId ? std::optional<BoneId>{} : std::optional{bone.ParentBoneId};
                    const auto new_id = armature.AddBone(unique_name(bone.Name), parent, bone.RestLocal);
                    orig_to_new[bone.Id] = new_id;
                    duplicated.emplace_back(e, new_id);
                }
                for (const auto &dup : duplicated) {
                    auto &nb = armature.Bones[*armature.FindBoneIndex(dup.second)];
                    if (const auto it = orig_to_new.find(nb.ParentBoneId); it != orig_to_new.end()) nb.ParentBoneId = it->second;
                }
                if (duplicated.empty()) return;

                RebuildBoneStructure(r, r.get<ArmatureObject>(arm_obj_entity).Entity);
                r.clear<BoneSelection, BoneActive>();

                const auto display_scales = ComputeBoneDisplayScales(armature);
                // The duplicates are selected, and the last one becomes active.
                auto added = state::Null;
                for (const auto &[orig_entity, new_id] : duplicated) {
                    added = AddBoneEntity(r, arm_obj_entity, new_id, display_scales);
                    r.replace<BoneDisplayScale>(added, r.get<const BoneDisplayScale>(orig_entity).Value);
                    r.emplace<BoneSelection>(added, BoneSelection{});
                }
                r.emplace<BoneActive>(added);

                r.emplace_or_replace<StartScreenTransform>(state::Document, TransformGizmo::TransformType::Translate);
            },
            [&](const ClearSelectedTransforms &a) {
                if (FindArmatureObject(r, FindActiveEntity(r)) == state::Null) return;
                for (const auto b : r.view<const BoneSelection, const BoneDelta>()) {
                    r.patch<BoneDelta>(b, [&](auto &delta) {
                        if (a.Position) delta.Value.P = {};
                        if (a.Rotation) delta.Value.R = {};
                        if (a.Scale) delta.Value.S = vec3{1};
                    });
                }
            },
            [&](DeleteSelected) {
                const auto active_entity = FindActiveEntity(r);
                const auto arm_obj_entity = FindArmatureObject(r, active_entity);
                if (arm_obj_entity == state::Null) return;

                auto &arm_obj = r.edit<ArmatureObject>(arm_obj_entity);
                auto &armature = r.edit<Armature>(arm_obj.Entity);
                const auto to_delete = CollectBonesForDeletion(r, arm_obj_entity);
                if (to_delete.empty()) return;

                const auto data = arm_obj.Entity;
                for (const auto object : SortedEntities(r.view<const ArmatureObject>(state::Documents))) {
                    if (r.get<const ArmatureObject>(object).Entity == data) RemoveBoneEntities(r, object, armature, to_delete);
                }
                for (const auto idx : to_delete) armature.RemoveBone(armature.Bones[idx].Id);
                RebuildBoneStructure(r, data);
                ::Select(r, arm_obj_entity);
            },
            [&](const SetEditHeadTailRoll &a) {
                const auto e = EditedBone(r, a.BoneEntity);
                const std::pair edit{e, Transform{.P = a.LocalP, .R = a.LocalR}};
                CommitEditedLocals(r, {&edit, 1});
                r.replace<BoneDisplayScale>(e, a.DisplayScale);
            },
            [&](const SetConstraintTarget &a) {
                r.patch<BoneConstraints>(EditedBone(r, a.BoneEntity), [&](auto &cs) { cs.Stack[a.Index].TargetEntity = a.Target; });
            },
            [&](const SetConstraintInfluence &a) {
                r.patch<BoneConstraints>(EditedBone(r, a.BoneEntity), [&](auto &cs) { cs.Stack[a.Index].Influence = a.Influence; });
            },
            [&](const BakeConstraintChildOfInverse &a) {
                const auto bone = EditedBone(r, a.BoneEntity);
                r.patch<BoneConstraints>(bone, [&](auto &cs) {
                    const auto target = cs.Stack[a.Index].TargetEntity;
                    const auto *twt = WorldTransformOf(r, target);
                    const auto *bwt = WorldTransformOf(r, bone);
                    // Bake inverse(target_world) * bone_world so the current relative pose becomes the new rest.
                    if (twt && bwt) std::get<ChildOfData>(cs.Stack[a.Index].Data).InverseMatrix = Inverse(ToMatrix(*twt)) * ToMatrix(*bwt);
                });
            },
            [&](const ClearConstraintChildOfInverse &a) {
                r.patch<BoneConstraints>(EditedBone(r, a.BoneEntity), [&](auto &cs) { std::get<ChildOfData>(cs.Stack[a.Index].Data).InverseMatrix = I4; });
            },
            [&](const DeleteConstraint &a) {
                r.patch<BoneConstraints>(EditedBone(r, a.BoneEntity), [&](auto &cs) { cs.Stack.erase(cs.Stack.begin() + a.Index); });
            },
            [&](const AddConstraint &a) {
                const auto e = EditedBone(r, a.BoneEntity);
                if (!r.all_of<BoneConstraints>(e)) r.emplace<BoneConstraints>(e);
                r.patch<BoneConstraints>(e, [&](auto &cs) {
                    cs.Stack.emplace_back(a.Kind == BoneConstraintKind::ChildOf ? BoneConstraint{.Data = ChildOfData{}} : BoneConstraint{.Data = CopyTransformsData{}});
                });
            },
        },
        action
    );
}
} // namespace action::bone
