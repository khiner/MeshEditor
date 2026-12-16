#pragma once

#include "SortUnique.h"
#include "animation/AnimationData.h"

#include <cmath>
#include <numeric>

namespace animation {
// Linear destinations need the previous value up to the instant of a held change.
template<class T> void AppendTimes(std::vector<T> &times, const AnimationChannel &channel) {
    times.append_range(channel.Times);
    if (channel.Interp == AnimationInterpolation::Step && channel.Target.Kind != ValueKind::Bool)
        for (size_t i = 1; i < channel.Times.size(); ++i) times.push_back(std::nextafter(T(channel.Times[i]), T(channel.Times[i - 1])));
}

// Check quarter points too, since an S-curve can cross its chord at the midpoint.
template<class T> bool Refine(std::vector<T> &times, auto sample, auto emit) {
    SortUnique(times);
    if (times.empty()) return false;
    bool refined = false;
    const auto segment = [&](this auto &&self, T a, float x, T b, float y, int depth) -> void {
        const T mid = std::midpoint(a, b);
        if (depth && a < mid && mid < b) {
            for (float u : {.5f, .25f, .75f}) {
                const auto t = std::lerp(a, b, T(u));
                const float v = sample(t);
                if (std::abs(v - std::lerp(x, y, u)) <= 1.e-5f * std::max(1.e-6f, std::abs(v))) continue;
                refined = true;
                const float m = mid == t ? v : sample(mid);
                self(a, x, mid, m, depth - 1);
                self(mid, m, b, y, depth - 1);
                return;
            }
        }
        emit(b, y);
    };
    float x = sample(times.front());
    emit(times.front(), x);
    for (size_t i = 1; i < times.size(); ++i) {
        const float y = sample(times[i]);
        segment(times[i - 1], x, times[i], y, 12);
        x = y;
    }
    return refined;
}
} // namespace animation
