#pragma once

#include "animation/AnimationData.h"
#include "state/Entity.h"

#include <span>
#include <utility>

namespace animation {
const AnimationClips *ClipsOf(const state::Registry &, state::Entity);
std::vector<state::Entity> AnimatedEntities(const state::Registry &);

// The entity's clip in the scene's active animation.
const AnimationClip *ActiveClip(const state::Registry &, const AnimationClips &);

// Moves imported channels into their entities' clips, canonicalizing independent material writes.
void InstallImportedChannels(state::Registry &, uint32_t animation, std::span<std::pair<state::Entity, AnimationChannel>>);

// Interpolates the channel at `seconds`, holding the first and last key outside the keyed range.
void EvaluateChannel(const AnimationChannel &, float seconds, std::span<float> out);

enum TransformComponentBit : uint8_t {
    TranslationBit = 1,
    RotationBit = 2,
    ScaleBit = 4,
};
// The transform components the active animation poses on `e`, as TransformComponentBits.
uint8_t PosedTransformComponents(const state::Registry &, state::Entity e);

// The time of the last key in `animation`, or in every animation when none is given.
float LastKeySeconds(const state::Registry &, std::optional<uint32_t> animation = {});
} // namespace animation
