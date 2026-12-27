#pragma once

#include "AudioSamples.h"
#include "AudioTypes.h"
#include "audio/PlaybackClock.h"

// Render far-field pressure in Pa at the listener as `frame_count` frames of OutputChannels samples each.
// Enable monitoring for device output to map 20 Pa to full scale and soft-limit higher pressures.
void ProcessAudio(state::Registry &, float *output, uint32_t frame_count, bool monitor = false, DeviceTimestamp = {});

// Convert captured pressure in place at monitor level with one persistent limiter per stream.
void MonitorFrames(state::Registry &, std::span<float>, MonitorLimiter &);

// Return the device capture rate or zero if unavailable.
// Only the device thread writes and only the main thread drains the lock-free video capture buffer.
uint32_t BeginAudioCapture(state::Registry &);
void EndAudioCapture(state::Registry &);
// Return false on a stopped device or dropped block so the recording cannot silently lose sync.
bool DrainAudioCapture(state::Registry &, std::vector<float> &);

void RenderAudioOffline(state::Registry &, std::vector<float> &, uint32_t frame_count);

// Rebuild ContactDynamics from MassProperties, ModalModes and mesh curvature or remove it if inputs are missing.
void UpdateContactDynamics(state::Registry &, state::Entity sound_entity);

// Scale stored mass properties by current density divided by solved density, defaulting to one.
double ModalDensityRatio(const state::Registry &, state::Entity sound_entity);

uint32_t DeviceSampleRate(const state::Registry &);
double StrikeSeconds(const state::Registry &);
uint32_t DeviceCallbackFrames(const state::Registry &);

// Decode at the native rate unless overridden. Numbered channel groups select one stem of a model result.
ClipMedia LoadClipMedia(const std::filesystem::path &, uint32_t rate = 0, uint32_t group = 0, uint32_t groups = 1);
bool WriteClipFrames(const std::filesystem::path &, const ClipView &);
// Average the channels for mono, otherwise copy the first channels and repeat the last.
std::vector<float> MixChannels(std::vector<float> frames, uint32_t from, uint32_t to);
// An empty run ends the stream and returns its last frames.
std::function<std::vector<float>(std::span<const float>)> MakeResampler(uint32_t from, uint32_t to, uint32_t channels = 1u);
