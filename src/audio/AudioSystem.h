#pragma once

#include "AudioSamples.h"
#include "AudioTypes.h"
#include "audio/AudioSchema.h"
#include "state/Entity.h"

struct Recording {
    Recording(uint32_t frame_count) : Frames(frame_count) {}
    std::vector<float> Frames;
    uint32_t Frame{0};
    bool Complete() const { return Frame == Frames.size(); }
    void Record(float value) {
        if (!Complete()) Frames[Frame++] = value;
    }
};

// Render far-field pressure in Pa at the listener.
// Enable monitoring for device output to map 20 Pa to full scale and soft-limit higher pressures.
void ProcessAudio(state::Registry &, float *output, uint32_t frame_count, bool monitor = false);

// Convert captured pressure in place at monitor level with one persistent limiter per stream.
void MonitorFrames(state::Registry &, std::span<float>, MonitorLimiter &);

// Return the device capture rate or zero if unavailable.
// Only the device thread writes and only the main thread drains the lock-free video capture buffer.
uint32_t BeginAudioCapture(state::Registry &);
void EndAudioCapture(state::Registry &);
// Append everything the device has produced since the last call.
void DrainAudioCapture(state::Registry &, std::vector<float> &);

void RenderAudioOffline(state::Registry &, std::vector<float> &, uint32_t frame_count);

// Rebuild ContactDynamics from MassProperties, ModalModes and mesh curvature or remove it if inputs are missing.
void UpdateContactDynamics(state::Registry &, state::Entity sound_entity);

// Scale stored mass properties by current density divided by solved density, defaulting to one.
double ModalDensityRatio(const state::Registry &, state::Entity sound_entity);

uint32_t DeviceSampleRate(const state::Registry &);

// Return CoreAudio-decoded mono float frames at `sample_rate` or an empty vector on failure.
std::vector<float> LoadAudioFrames(const std::filesystem::path &file_path, uint32_t sample_rate);
