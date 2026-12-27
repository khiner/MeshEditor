#pragma once

#include "state/Entity.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

// Half-open native sample frames, relative to the upstream clip. Only an absent End follows an extending input.
struct ClipRange {
    uint64_t First{};
    std::optional<uint64_t> End;
    auto operator<=>(const ClipRange &) const = default;

    ClipRange Slice(ClipRange edit) const {
        if (End && *End <= First) return {First, First};
        const auto at = [&](uint64_t i) { return First + std::min(i, End.value_or(UINT64_MAX) - First); };
        const auto first = at(edit.First);
        return {first, edit.End ? std::optional{std::max(first, at(*edit.End))} : End};
    }
    ClipRange Within(uint64_t length) const { return ClipRange{0, length}.Slice(*this); }
    uint64_t Size() const { return End.value() - First; }
};

struct SampleClip {
    std::filesystem::path File;
    ClipRange Range;
    float Level{1.f};
    state::Entity Node{state::Null};
    uint16_t Socket{};
    std::optional<uint32_t> Stem;
    auto operator<=>(const SampleClip &) const = default;
};

enum class SoundMode : uint8_t { Once,
                                 OnceToEnd,
                                 Loop,
                                 LoopToEnd,
                                 LoopStage };

struct AudioEmitter {
    SampleClip Clip;
    SoundMode Mode{};
    double Start{}, End{}, Offset{}, Gain{1.};
    bool Spatial{true};
    bool Loops() const { return Mode == SoundMode::Loop || Mode == SoundMode::LoopToEnd || Mode == SoundMode::LoopStage; }
    bool HasEnd() const { return Mode == SoundMode::OnceToEnd || Mode == SoundMode::LoopToEnd; }
    bool operator==(const AudioEmitter &) const = default;
};

inline int64_t AudioFrame(double seconds, uint32_t rate) {
    return int64_t(std::floor(seconds * rate + .5));
}

struct SoundInterval {
    double Start, Stop, Offset;
    bool Loop;
};
SoundInterval ScheduleSound(const AudioEmitter &, double duration, double stage_start, double stage_stop);

struct WavePeak {
    float Low, High;
    static WavePeak Of(std::span<const float> samples) {
        const auto [lo, hi] = std::ranges::minmax(samples);
        return {lo, hi};
    }
    void Add(WavePeak v) {
        Low = std::min(Low, v.Low);
        High = std::max(High, v.High);
    }
};

// The input remains owned by the clip. Only partial edge blocks require raw samples.
struct Waveform {
    static constexpr uint32_t Block{128};
    // Block i lives at 2*i+1. Each pair of adjacent subtrees stores its combined peak between the two roots.
    std::vector<WavePeak> Tree;
    void Append(std::span<const float> mono, uint64_t first);
    WavePeak Overview(uint64_t begin, uint64_t end) const;
    WavePeak Peak(std::span<const float> mono, size_t begin, size_t end) const;
};

struct ClipPages;
struct ClipMedia {
    uint32_t Rate{}, Channels{};
    std::vector<float> Samples, Downmix;
    Waveform Peaks;
    std::shared_ptr<ClipPages> Pages;
    uint64_t Frames() const;
    std::span<const float> Mono() const { return Channels == 1 ? Samples : Downmix; }
    bool Append(std::span<const float>);
    bool Prepare();
    void AddPeaks(std::span<const float>, uint64_t first);
    std::vector<float> Read(ClipRange, bool mono, bool wait = true) const;
    bool Copy(uint64_t first, std::span<float> out, bool mono, bool wait) const;
};

struct ClipView {
    std::shared_ptr<const ClipMedia> Media;
    ClipRange Range;
    float Level{1.f};
    explicit operator bool() const { return Media && Range.End && *Range.End > Range.First; }
    void Prefetch(double position = 0., bool loop = false) const;
    std::vector<float> Onset(bool wait) const;
    double Duration() const { return *this ? double(Range.Size()) / Media->Rate : 0.; }
};
