#pragma once
#include "audio/AudioSystem.h"

enum class EventPass;
struct AudioDeviceResource;

void RegisterAudioComponentHandlers(state::Registry &);
// Reconfigure for output and device rate changes and assign render threads when reopening the unit.
void ReconcileOutputDevice(state::Registry &, AudioDeviceResource &);
void ApplyCompletedModalSolves(state::Registry &, EventPass);
// Retune scaled objects and refresh listener gains after world-transform updates.
void UpdateModalPlacement(state::Registry &);
void UpdateAudioContacts(state::Registry &);

// Register handlers before loading scenes to populate the modal bank.
// Capture works independently of the output device.
void InitAudioSystem(state::Registry &);
// Destroy the modal audio context after any output device has stopped.
void DeinitAudioSystem(state::Registry &);
bool HasPendingModalSolves(const state::Registry &);
void CancelModalSolves(state::Registry &);
// Advance pending solves from the given epoch so surviving entities receive results after restore.
void KeepModalSolves(state::Registry &, uint64_t epoch);
void RemoveAudioComponents(state::Registry &, state::Entity sound_entity);

void ApplyModalModel(state::Registry &, state::Entity sound_entity, const std::filesystem::path &);

// Assign sample[i] to mesh_vertices[i] and release unreferenced samples through the component handler.
void SetVertexSamples(
    state::Registry &, state::Entity sound_entity,
    std::span<const uint32_t> mesh_vertices, std::span<LoadedSample>
);

// Assign one sample to all listed vertices, creating missing sample components and deduplicating by path.
void AssignVertexSample(
    state::Registry &, state::Entity sound_entity,
    std::span<const uint32_t> mesh_vertices, const std::filesystem::path &, std::vector<float> &&frames
);

// Remove samples from the listed vertices and clear audio components when neither samples nor a modal model remain.
void RemoveVertexSamples(
    state::Registry &, state::Entity sound_entity,
    std::span<const uint32_t> mesh_vertices
);

void Stop(state::Registry &, state::Entity sound_entity);
void SetModel(state::Registry &, state::Entity sound_entity, SoundVerticesModel);
