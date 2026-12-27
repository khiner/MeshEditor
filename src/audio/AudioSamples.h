#pragma once

#include "audio/AudioClip.h"
#include "audio/AudioSchema.h"

#include <filesystem>
#include <map>
#include <vector>

namespace state {
struct Registry;
} // namespace state

// Gain is read at the listener pose. Only changes to the other emitter fields affect scheduling.
void StoreEmitter(state::Registry &, state::Entity, AudioEmitter);

// The pressure in Pa that a full-scale device sample represents, 120 dB SPL.
inline constexpr float FullScalePressure{20.f};
// Master mix frames are interleaved left then right.
inline constexpr uint32_t OutputChannels{2};
inline constexpr const char *AudioFileExtensions{"wav;aiff;aif;aifc;caf;mp3;m4a;aac;flac;ogg;opus"};

// Decoded frames keyed by an audio file path or a synthetic source URI.
using LoadedSample = std::pair<std::filesystem::path, std::vector<float>>;

// Keys are sparse mesh handles.
struct VertexSamples {
    std::map<uint32_t, SampleClip> Clips;
    bool PreferModal{}; // Only at vertices that also have a modal impact point.
};

struct AudioStrike {
    state::Entity Owner{state::Null};
    uint32_t Node{UINT32_MAX}, Placement{}, Vertex{}, Animation{};
    double Seconds{};
    uint64_t Order{};
    auto TimeOrder() const { return std::pair{Seconds, Order}; }
    SampleClip Clip;
    bool Modal{};
    float Force{1.f}, ContactSpeed{1.f};
    AudioEmitter Sound(double until, double gain = 1.) const {
        AudioEmitter sound{.Clip = Clip, .Start = Seconds, .Gain = gain};
        if (std::isfinite(until)) {
            sound.Mode = SoundMode::OnceToEnd;
            sound.End = until;
        }
        return sound;
    }
};
