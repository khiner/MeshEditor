#pragma once

#include "audio/AudioSchema.h"
#include "state/Entity.h"

#include <atomic>
#include <vector>

struct AudioOutputConfig;
struct AudioOutputMix;

struct AudioDeviceInfo {
    uint32_t SampleRate{0}; // Negotiated output rate, zero without an open device.
    uint32_t CallbackFrames{0}; // Most frames of one render callback
    std::vector<std::string> OutDeviceNames;
    std::vector<uint32_t> NativeSampleRates;
};

struct AudioDeviceResource {
    AudioDeviceResource(state::Registry &);
    ~AudioDeviceResource();
    AudioDeviceResource(const AudioDeviceResource &) = delete;
    AudioDeviceResource &operator=(const AudioDeviceResource &) = delete;

    state::Registry *R;

    // Render workers join the device I/O thread's scheduling group if available.
    void *RenderWorkgroup{nullptr};
    bool Started{false};

    // Opaque CoreAudio handles keep platform headers out of every user of this resource.
    uint32_t Device{};
    void *OutputUnit{nullptr};
    std::atomic<uint32_t> ReportedSampleRate{0}; // The device's nominal rate, written by its property listener.
    std::atomic<bool> BufferSizeChanged{false}; // Set by its property listener

    // Only the UI writes TargetGain and only CoreAudio ramps RenderGain over a block to avoid clicks.
    std::atomic<float> TargetGain{1.f};
    float RenderGain{1.f};

    std::string DeviceName; // Empty selects the system default.
    uint32_t RequestedSampleRate{0}; // 0 selects the device default.
};

// Request the configured rate and return whether the unit reopened at the actual device rate.
bool ReconcileAudioDevice(AudioDeviceResource &, AudioDeviceInfo &, const AudioOutputConfig &);
void ApplyAudioMix(AudioDeviceResource &, const AudioOutputMix &);
