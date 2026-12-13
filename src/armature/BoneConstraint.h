#pragma once

#include "numeric/mat4.h"
#include "state/Entity.h"

#include <variant>
#include <vector>

using numeric::I4, numeric::mat4;

struct CopyTransformsData {};
struct ChildOfData {
    mat4 InverseMatrix{I4}; // Blender Child Of inverse at bind time, inverse(target_world) * owner_world
};

struct BoneConstraint {
    state::Entity TargetEntity{state::Null};
    float Influence{1.f};
    std::variant<CopyTransformsData, ChildOfData> Data{CopyTransformsData{}};
};
struct BoneConstraints {
    std::vector<BoneConstraint> Stack;
};

// Index constrained armatures by every world transform they read, including their own.
struct ConstraintTargets {
    std::unordered_map<state::Entity, std::vector<state::Entity>> Armatures;
};
inline void Reset(ConstraintTargets &targets, state::Registry &) { targets.Armatures.clear(); }
