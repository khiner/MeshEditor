#pragma once

#include "state/Entity.h"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

enum class EventPass;

namespace graph {
state::Entity AudioGraphOf(const state::Registry &);
void RegisterAudioGraphHandlers(state::Registry &);
// Recompile the audio program when the graph's nodes, links or files or the device's rate changed, and otherwise only write the changed stream settings.
// Outside a Restore pass, also set each node's fault.
void SettleAudioGraph(state::Registry &, EventPass);
void InvalidateAudioGraph(state::Registry &);
// Not stored in the document: a replay does not play the stream.
bool AudioStreamFailed(const state::Registry &, state::Entity node);
// Both also request the node's model result.
std::string AudioNodeText(state::Registry &, state::Entity node);
bool AudioNodeClipExists(state::Registry &, state::Entity node);

struct ClipOutput {
    state::Entity Node{state::Null};
    uint16_t Socket{};
    bool operator==(const ClipOutput &) const = default;
};
std::vector<ClipOutput> ClipOutputs(const state::Registry &);
struct HeardSound {
    std::string Identity; // Empty without a sound
    std::function<std::vector<float>()> Samples; // One channel at ml::HearingRate
};
// Requests the node's model result, and is empty until the model ends.
HeardSound HeardSoundOf(state::Registry &, ClipOutput);
HeardSound HeardSoundOf(state::Registry &, std::filesystem::path file);
} // namespace graph
