#pragma once

#include "SortUnique.h"
#include "animation/AnimationData.h"

#include <cmath>
#include <numeric>

namespace animation {
// Linear destinations need the previous value up to the instant of a held change.
template<class T> void AppendTimes(std::vector<T> &times, const AnimationChannel &channel) {
    times.append_range(channel.Times);
    if (auto *curve = channel.Curve()) {
        for (size_t i = 1; i < channel.Times.size(); ++i) {
            const auto prior = usd::GetKnot(*curve, channel.Times[i - 1]);
            const auto now = usd::GetKnot(*curve, channel.Times[i]);
            if (now.Jump || prior.Interpolation <= 1 || now.Interpolation == 0) times.push_back(std::nextafter(T(now.Time), T(prior.Time)));
        }
    }
    if (channel.Interp == AnimationInterpolation::Step || channel.Target.Held())
        for (size_t i = 1; i < channel.Times.size(); ++i) times.push_back(std::nextafter(T(channel.Times[i]), T(channel.Times[i - 1])));
}

// Check quarter points too, since an S-curve can cross its chord at the midpoint.
template<class T> bool Refine(std::vector<T> &times, auto sample, auto emit) {
    SortUnique(times);
    if (times.empty()) return false;
    using Value = decltype(sample(times.front()));
    const auto linear = [](Value a, Value b, float u, Value v) {
        const auto close = [u](float x, float y, float z) { return std::abs(z - std::lerp(x, y, u)) <= 1.e-5f * std::max(1.e-6f, std::abs(z)); };
        if constexpr (std::same_as<Value, float>) return close(a, b, v);
        else {
            for (size_t i = 0; i < Value::ComponentCount; ++i)
                if (!close(a[i], b[i], v[i])) return false;
            return true;
        }
    };
    bool refined = false;
    const auto segment = [&](this auto &&self, T a, Value x, T b, Value y, int depth) -> void {
        const T mid = std::midpoint(a, b);
        if (depth && a < mid && mid < b) {
            for (float u : {.5f, .25f, .75f}) {
                const auto t = std::lerp(a, b, T(u));
                const Value v = sample(t);
                if (linear(x, y, u, v)) continue;
                refined = true;
                const Value m = mid == t ? v : sample(mid);
                self(a, x, mid, m, depth - 1);
                self(mid, m, b, y, depth - 1);
                return;
            }
        }
        emit(b, y);
    };
    Value x = sample(times.front());
    emit(times.front(), x);
    for (size_t i = 1; i < times.size(); ++i) {
        const Value y = sample(times[i]);
        segment(times[i - 1], x, times[i], y, 12);
        x = y;
    }
    return refined;
}

// Only formats without scalar splines need an approximation.
template<class T> void RefineCurve(const AnimationChannel &source, double end, auto emit, std::optional<double> fallback = {}) {
    std::vector<T> times;
    AppendTimes(times, source);
    if (end > times.back() || times.front() > 0) {
        times.push_back(T(0));
        times.push_back(T(end));
        times.append_range(usd::CurveTimes(*source.Curve(), end));
    }
    const auto sample = [&](T t) {
        double value;
        if (usd::SampleCurve(*source.Curve(), t, value)) return float(value);
        return float(fallback.value_or(source.CurveFallback));
    };
    Refine(times, sample, emit);
}
template<class T> AnimationChannel LinearCurve(const AnimationChannel &source, double end, std::optional<double> fallback = {}) {
    AnimationChannel result{.Target = source.Target};
    RefineCurve<T>(source, end, [&](T t, float v) {
        result.Times.push_back(t);
        result.Values().push_back(v); }, fallback);
    return result;
}
} // namespace animation
