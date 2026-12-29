#pragma once
#include "audio/AudioSystem.h"

#include <expected>

enum class EventPass;
struct AudioDeviceResource;

void RegisterAudioComponentHandlers(state::Registry &);
// Reconfigure for output and device rate changes and assign render threads when reopening the unit.
void ReconcileOutputDevice(state::Registry &, AudioDeviceResource &);
void ApplyCompletedModalSolves(state::Registry &, EventPass);
// Retune scaled objects and refresh listener gains after world-transform updates.
void UpdateModalPlacement(state::Registry &);
void SetAudioPreview(state::Registry &, state::Entity, uint32_t vertex);
void UpdateSceneAudio(state::Registry &, EventPass);
state::Entity StrikeTarget(const state::Registry &, const AudioStrike &);
struct SceneStrike {
    state::Entity Event, Target;
    double Until; // A later sample on this placement cuts off the current one.
};
std::vector<SceneStrike> SceneStrikes(const state::Registry &, state::Entity scene);
std::expected<ClipView, std::string> RenderModalPerformance(state::Registry &, state::Entity, std::span<const AudioStrike>, double start, uint64_t frames, uint32_t rate);

// Register handlers before loading scenes to populate the modal bank.
// Capture works independently of the output device.
void InitAudioSystem(state::Registry &);
// Destroy the modal audio context after any output device has stopped.
void DeinitAudioSystem(state::Registry &);
bool HasPendingModalSolves(const state::Registry &);
void CancelModalSolves(state::Registry &);
void RemoveModalModel(state::Registry &, state::Entity);

// Leave out the solved vertices removed by nodes that edits appended after the listed ones.
void ApplyModalModel(state::Registry &, state::Entity sound_entity, const std::filesystem::path &, std::span<const state::Entity> appended);

void SetImpactMicrophone(state::Registry &, state::Entity sound, state::Entity microphone);

// Assign one sample to all listed vertices, creating missing sample components and deduplicating by path.
void AssignVertexSample(
    state::Registry &, state::Entity sound_entity,
    std::span<const uint32_t> mesh_vertices, const SampleClip &
);

// Remove only the assignments at the listed vertices.
void RemoveVertexSamples(
    state::Registry &, state::Entity sound_entity,
    std::span<const uint32_t> mesh_vertices
);
