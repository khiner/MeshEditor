#pragma once

#include "animation/AnimationData.h"
#include "state/Entity.h"

namespace animation {
const AnimationClip *ActiveClip(const state::Registry &, const AnimationClips &);

const AnimationClip *ActiveClip(const state::Registry &, state::Entity);
const AnimationChannel *ActiveChannel(const state::Registry &, state::Entity, const ChannelTarget &);

// Move imported channels into entity clips and normalize the order of independent material writes.
void InstallImportedChannels(state::Registry &, uint32_t animation, std::span<std::pair<state::Entity, AnimationChannel>>);

// Interpolate at seconds and repeat the nearest endpoint outside the keyed range.
void EvaluateChannel(const AnimationChannel &, double seconds, std::span<float> out);

bool SampleOperation(const AnimationChannel &, double, std::span<double>);

// Return the last key time across all animations unless a specific animation is supplied.
double LastKeySeconds(const state::Registry &, std::optional<uint32_t> animation = {});

// End the timeline on the first frame that reaches `seconds`, where frame one is at zero.
void EndTimelineAt(state::Registry &, double seconds);
} // namespace animation
