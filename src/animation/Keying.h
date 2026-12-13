#pragma once

#include "animation/AnimationData.h"
#include "state/Entity.h"

namespace animation {
struct KeyTarget {
    state::Entity Entity;
    ChannelTarget Target;
};

// Convert a frame to seconds at the viewport frame rate.
float FrameSeconds(const state::Registry &, int frame);

struct ChannelState {
    bool HasChannel{}, KeyAtFrame{}, Changed{};
};
ChannelState QueryChannel(const state::Registry &, const KeyTarget &, float seconds);

// Key the current value and create the active clip and channel as needed.
void InsertKey(state::Registry &, const KeyTarget &, float seconds);
// Remove the key and any resulting empty channel, clip or component.
bool DeleteKey(state::Registry &, const KeyTarget &, float seconds);
// Delete keys at this time across all channels of the entity's active clip.
bool DeleteKeys(state::Registry &, state::Entity, float seconds);

// Compare current field values with the active channels evaluated at seconds.
bool AnyChanged(const state::Registry &, float seconds);
void RecordChanged(state::Registry &, float seconds);

// Restore rest values for fields animated only by the outgoing animation.
void RestoreRest(state::Registry &, uint32_t from, uint32_t to);
} // namespace animation
