#pragma once

#include "AudioSamples.h"
#include "AudioTypes.h"

struct Recording {
    Recording(uint32_t frame_count) : Frames(frame_count) {}
    std::vector<float> Frames;
    uint32_t Frame{0};
    bool Complete() const { return Frame == Frames.size(); }
    void Record(float value) {
        if (!Complete()) Frames[Frame++] = value;
    }
};

// Render far-field pressure in Pa at the listener as `frame_count` frames of OutputChannels samples each.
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
uint32_t DeviceCallbackFrames(const state::Registry &);

// Return CoreAudio-decoded float frames at `sample_rate`, or an empty vector on failure.
// Frames are mono, or with `channels` interleave the file's own channels and set their count.
std::vector<float> LoadAudioFrames(const std::filesystem::path &file_path, uint32_t sample_rate, uint32_t *channels = nullptr);
// Average the channels for mono, otherwise copy the first channels and repeat the last.
std::vector<float> MixChannels(std::vector<float> frames, uint32_t from, uint32_t to);
// An empty run ends the stream and returns its last frames.
std::function<std::vector<float>(std::span<const float>)> MakeResampler(uint32_t from, uint32_t to, uint32_t channels = 1u);
