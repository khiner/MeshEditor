#pragma once

#include "ml/Models.h"
#include "numeric/quat.h"
#include "numeric/vec3.h"

namespace ml {
using numeric::mat4, numeric::quat, numeric::vec3;

struct Joint {
    std::string Name;
    int32_t Parent{}; // -1 for a root
    vec3 Offset{};
};
// Put a motion of the model's skeleton on an armature's bones, found by their rest layout. None if the layout is not a human's.
// The transfer follows Feng et al., "Automating the Transfer of a Generic Set of Behaviors onto a Virtual Character".
// `rotations` has, per key then joint, a rotation relative to the parent that is identity at rest. `root` has the first joint's position per key, over a floor at zero height.
// `parents` and `rest` are as in WriteMotion. Without keys, the motion has only its bones.
std::optional<Motion> Retarget(std::span<const Joint> skeleton, std::span<const quat> rotations, std::span<const vec3> root, std::span<const int32_t> parents, std::span<const mat4> rest);
} // namespace ml
