#pragma once

#include "state/Entity.h"

#include <string>

enum class EventPass;

namespace graph {
state::Entity AudioGraphOf(const state::Registry &);
void RegisterAudioGraphHandlers(state::Registry &);
// Recompile the audio program when the graph's nodes, links or files or the device's rate changed, and otherwise only write the changed stream settings.
// Outside a Restore pass, also set each node's fault.
void SettleAudioGraph(state::Registry &, EventPass);
void InvalidateAudioGraph(state::Registry &);
// Both also request the node's model result.
std::string AudioNodeText(state::Registry &, state::Entity node);
bool AudioNodeClipExists(state::Registry &, state::Entity node);
} // namespace graph
