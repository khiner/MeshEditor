#pragma once

#include "animation/AnimationData.h"
#include "state/Entity.h"

namespace animation {
struct KeyTarget {
    state::Entity Entity;
    ChannelTarget Target;
};

uint32_t EnsureActiveAnimation(state::Registry &);

// Convert a frame to seconds at the viewport frame rate.
double CurrentSeconds(const state::Registry &);
double FrameSeconds(const state::Registry &, double frame);

struct ChannelState {
    bool HasChannel{}, KeyAtFrame{}, Changed{};
};
void ResizeWeightChannels(state::Registry &, state::Entity, std::optional<uint32_t> removed);
std::vector<ChannelState> WeightChannels(const state::Registry &, state::Entity, std::span<const float>);
ChannelState QueryChannel(const state::Registry &, const KeyTarget &, double seconds);

// Publish once per owner, including edits to multiple operations on one object.
void InsertKeys(state::Registry &, std::span<const KeyTarget>, double seconds);
void DeleteKeys(state::Registry &, state::Entity, const std::optional<ChannelTarget> &, double seconds);

void PublishClips(state::Registry &, state::Entity, AnimationClips &);
void EraseChannels(state::Registry &r, state::Entity e, AnimationClips &clips, auto match) {
    for (auto &clip : clips.Clips) std::erase_if(clip.Channels, match);
    PublishClips(r, e, clips);
}

// Drop one operation or the entire local transform across all clips.
void RemoveLightChannels(state::Registry &, state::Entity);
void RemoveTransformChannels(state::Registry &, state::Entity, std::optional<uint32_t> id = {});

// Compare current field values with the active channels evaluated at seconds.
bool AnyChanged(const state::Registry &, double seconds);
void RecordChanged(state::Registry &, double seconds);

// Restore rest values for fields animated only by the outgoing animation.
void RestoreRest(state::Registry &, uint32_t from, uint32_t to);
} // namespace animation
