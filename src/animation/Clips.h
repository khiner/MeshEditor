#pragma once

#include "animation/AnimationData.h"
#include "state/Entity.h"

#include <span>
#include <utility>

namespace animation {
const AnimationClip *ActiveClip(const state::Registry &, const AnimationClips &);

// Move imported channels into entity clips and normalize the order of independent material writes.
void InstallImportedChannels(state::Registry &, uint32_t animation, std::span<std::pair<state::Entity, AnimationChannel>>);

// Interpolate at seconds and repeat the nearest endpoint outside the keyed range.
void EvaluateChannel(const AnimationChannel &, float seconds, std::span<float> out);

enum TransformComponentBit : uint8_t {
    TranslationBit = 1,
    RotationBit = 2,
    ScaleBit = 4,
};
// Return a TransformComponentBits mask of animated components.
uint8_t PosedTransformComponents(const state::Registry &, state::Entity e);

// Return the last key time across all animations unless a specific animation is supplied.
float LastKeySeconds(const state::Registry &, std::optional<uint32_t> animation = {});
} // namespace animation
