#pragma once
#include "audio/AudioSystem.h"
#include "audio/ModalAudio.h"
#include "audio/ScenePlayback.h"
uint32_t GetActiveVertexIndex(const state::Registry &, state::Entity);
std::optional<uint32_t> ActiveSampleVertex(const state::Registry &, state::Entity);
// Return the active viewport camera position for pressure measurement.
std::optional<vec3> ListenerPosition(const state::Registry &);
void UpdateListenerGains(const state::Registry &, ModalBank &, vec3 listener_pos);
