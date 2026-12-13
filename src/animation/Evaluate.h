#pragma once

#include "state/Entity.h"

#include <span>

namespace animation {
// Evaluates the active channels at seconds that write fields other than poses, on the entities that store clips.
// A placed entity shows its source's fields.
void EvaluateFields(state::Registry &, float seconds);
// Evaluates the active pose channels of the entities at seconds and publishes each changed pose to PosedLocal, seeded from Transform.
// A placed entity shows its source's channels and UnkeyedPose.
void EvaluatePoses(state::Registry &, float seconds, std::span<const state::Entity>);
// Poses every entity that stores or shows clips, and drops the poses whose channels are gone.
void EvaluatePoses(state::Registry &, float seconds);
} // namespace animation
