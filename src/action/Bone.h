#pragma once

#include "action/Emit.h"
#include "gpu/Transform.h"
#include "numeric/quat.h"
#include "numeric/vec3.h"

#include "state/Entity.h"

#include <span>

namespace action::bone {
using numeric::quat, numeric::vec3;

struct Add {};
struct Extrude {};
struct DuplicateSelected {};
struct DeleteSelected {};
struct ClearSelectedTransforms {
    bool Position{false}, Rotation{false}, Scale{false};
};
// A null BoneEntity targets the active bone.
struct SetEditHeadTailRoll {
    vec3 LocalP;
    quat LocalR;
    float DisplayScale;
    state::Entity BoneEntity{state::Null};
};
struct SetConstraintTarget {
    uint32_t Index;
    state::Entity Target;
    state::Entity BoneEntity{state::Null};
};
struct SetConstraintInfluence {
    uint32_t Index;
    float Influence;
    state::Entity BoneEntity{state::Null};
};
// Bake inverse(target_world) * bone_world so the current relative pose becomes the constraint's rest offset.
struct BakeConstraintChildOfInverse {
    uint32_t Index;
    state::Entity BoneEntity{state::Null};
};
struct ClearConstraintChildOfInverse {
    uint32_t Index;
    state::Entity BoneEntity{state::Null};
};
struct DeleteConstraint {
    uint32_t Index;
    state::Entity BoneEntity{state::Null};
};
enum class BoneConstraintKind : uint8_t { CopyTransforms,
                                          ChildOf };
struct AddConstraint {
    BoneConstraintKind Kind;
    state::Entity BoneEntity{state::Null};
};

using Action = std::variant<
    Add, Extrude, DuplicateSelected, DeleteSelected, ClearSelectedTransforms,
    SetEditHeadTailRoll,
    SetConstraintTarget, SetConstraintInfluence,
    BakeConstraintChildOfInverse, ClearConstraintChildOfInverse,
    DeleteConstraint, AddConstraint>;

void Apply(state::Registry &, const Action &);
} // namespace action::bone
namespace action {
void Append(Destination, bone::Action);

// Writes each edited local transform of a node or bone to the node or bone it stands for.
// A bone's edit sets its armature's rest in Edit mode and its delta in any other mode, and any other node's edit goes through CommitEditedLocal.
// A drag reads its start values from the edited entity.
void CommitEditedLocals(state::Registry &, std::span<const std::pair<state::Entity, Transform>>);
} // namespace action
