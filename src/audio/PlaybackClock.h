#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <optional>

struct DeviceTimestamp {
    double HostSeconds{};
    std::optional<double> SampleTime;
};

// A CoreAudio timestamp describes the first sample presented by a buffer.
// Only the callback advances the sample position. Input reads one coherent host-to-scene mapping.
struct PlaybackClock {
    struct Anchor {
        double Host{}, Scene{};
    };
    static_assert(std::atomic<Anchor>::is_always_lock_free);
    std::atomic<Anchor> Presented{};
    std::optional<double> Expected;
    int64_t Frame{};

    void Begin(int64_t seek, bool playing, uint32_t count, uint32_t rate, DeviceTimestamp stamp) {
        if (seek != INT64_MIN) {
            Frame = seek;
            Expected.reset();
        }
        if (playing && stamp.SampleTime && Expected) {
            const auto gap = *stamp.SampleTime - *Expected;
            if (gap > .5 && std::isfinite(gap)) Frame += std::llround(gap);
        }
        if (playing && stamp.SampleTime) Expected = *stamp.SampleTime + count;
        else Expected.reset();
        Presented.store(playing && stamp.HostSeconds > 0 ? Anchor{stamp.HostSeconds, double(Frame) / rate} : Anchor{});
    }

    std::optional<double> At(double host_seconds) const {
        const auto anchor = Presented.load();
        if (!anchor.Host || !host_seconds) return {};
        return anchor.Scene + (host_seconds - anchor.Host);
    }
};
