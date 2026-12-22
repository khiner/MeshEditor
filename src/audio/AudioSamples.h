#pragma once

#include "audio/AudioSchema.h"

#include <filesystem>
#include <map>
#include <unordered_map>
#include <vector>

namespace state {
struct Registry;
} // namespace state

// Master mix frames are interleaved left then right.
inline constexpr uint32_t OutputChannels{2};
inline constexpr const char *AudioFileExtensions{"wav;aiff;aif;aifc;caf;mp3;m4a;aac;flac;ogg;opus"};

// Decoded frames keyed by an audio file path or a synthetic source URI.
using LoadedSample = std::pair<std::filesystem::path, std::vector<float>>;

// Sample assignments per sound object, keyed by mesh vertex handle.
struct VertexSamples {
    std::map<uint32_t, std::filesystem::path> PathByVertex;
};

// Snapshots store only source references.
struct AudioSamples {
    std::unordered_map<std::filesystem::path, std::vector<float>> ByPath;
};
inline void Reset(AudioSamples &samples, state::Registry &) { samples.ByPath.clear(); }

struct SamplePlayback {
    uint32_t Frame{0};
    bool Stopped{true};

    void Stop() { Stopped = true; }
    void Play() {
        Frame = 0;
        Stopped = false;
    }
};
