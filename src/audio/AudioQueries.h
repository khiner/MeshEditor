#pragma once
#include "audio/AudioSystem.h"
#include "audio/ModalAudio.h"
#include "audio/ScenePlayback.h"

struct StrikePoint {
    const SampleClip *Sample{};
    std::optional<uint32_t> ModalIndex;
    bool Modal{};
    explicit operator bool() const { return Sample || ModalIndex; }
};
StrikePoint StrikePointAt(const state::Registry &, state::Entity, uint32_t vertex);
ModalSolveSettings DefaultModalSettings(const state::Registry &, state::Entity);
uint32_t ActiveMeshVertex(const state::Registry &, state::Entity mesh);
std::vector<uint32_t> SelectedSoundVertices(const state::Registry &, state::Entity mesh);
// Return the active viewport camera position for pressure measurement.
std::optional<vec3> ListenerPosition(const state::Registry &);
void UpdateListenerGains(const state::Registry &, ModalBank &, vec3 listener_pos);
