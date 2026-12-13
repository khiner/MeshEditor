#pragma once

#include "state/Entity.h"

#include <span>

namespace animation {
// Evaluate non-pose fields on clip owners at the given time.
// Placements inherit these fields from their sources.
void EvaluateFields(state::Registry &, float seconds);
// Evaluate from Transform and publish changes to PosedLocal.
// Placements inherit source channels and UnkeyedPose.
void EvaluatePoses(state::Registry &, float seconds, std::span<const state::Entity>);
// Update all stored and inherited clips and clear poses for removed channels.
void EvaluatePoses(state::Registry &, float seconds);
} // namespace animation
