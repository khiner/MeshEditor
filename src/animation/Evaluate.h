#pragma once

#include "scene/TransformStack.h"

#include <span>

namespace animation {
std::optional<Transform> EvaluatePose(const Transform *, std::span<const AnimationChannel>, double seconds, const UnkeyedPose * = nullptr);

// Resolve each owner's clip once. Restore and post-cook passes only need the poses.
void EvaluateOwners(state::Registry &, double seconds, bool all, bool fields);
} // namespace animation
