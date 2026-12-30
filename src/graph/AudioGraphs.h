#pragma once

#include "state/Entity.h"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

enum class EventPass;
struct SampleClip;
struct ClipView;

namespace graph {
state::Entity AudioGraphOf(const state::Registry &);
void RegisterAudioGraphHandlers(state::Registry &);
// Recompile the audio program when the graph's nodes, links or files or the device's rate changed, and otherwise only write the changed stream settings.
// Outside a Restore pass, also set each node's fault.
void SettleAudioGraph(state::Registry &, EventPass);
void InvalidateAudioGraph(state::Registry &);
void PrepareClip(state::Registry &, const SampleClip &);
// Not stored in the document: a replay does not play the stream.
bool AudioStreamFailed(const state::Registry &, state::Entity node);
std::string AudioNodeText(state::Registry &, state::Entity node);
bool AudioNodeClipExists(const state::Registry &, state::Entity node);

struct ClipOutput {
    state::Entity Node{state::Null};
    uint16_t Socket{};
    bool operator==(const ClipOutput &) const = default;
};
std::string ClipOutputName(const state::Registry &, ClipOutput);
ClipView ClipSource(const state::Registry &, state::Entity node);
std::vector<ClipOutput> ClipOutputs(const state::Registry &);
struct HeardSound {
    std::string Identity; // Empty without a sound
    std::function<std::vector<float>()> Samples; // One channel at ml::HearingRate
};
// Empty until the node holds a result.
HeardSound HeardSoundOf(state::Registry &, ClipOutput);
HeardSound HeardSoundOf(state::Registry &, std::filesystem::path file);
} // namespace graph
