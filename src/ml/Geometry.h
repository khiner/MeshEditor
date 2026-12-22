#pragma once

#include "Parallel.h"
#include "numeric/VectorMath.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace ml {
using numeric::vec3;

// Runs, one per thread, of a pass over many elements
inline constexpr uint32_t Runs{64u};
inline void ParallelEach(size_t count, auto &&body) {
    ParallelRanges(count, Runs, [&](size_t first, size_t last) {
        for (size_t at = first; at < last; ++at) body(at);
    });
}

// Union-find
struct Sets {
    explicit Sets(size_t count) : Parent(count), Size(count, 1u) { std::iota(Parent.begin(), Parent.end(), 0u); }
    uint32_t Of(uint32_t element) {
        while (Parent[element] != element) element = Parent[element] = Parent[Parent[element]];
        return element;
    }
    // Join b's set into a's.
    void Join(uint32_t a, uint32_t b) {
        a = Of(a), b = Of(b);
        if (a != b) Parent[b] = a, Size[a] += std::exchange(Size[b], 0u);
    }
    std::vector<uint32_t> Parent;
    std::vector<uint32_t> Size; // Zero for an element that is not a root
};

inline std::span<const vec3> Points(std::span<const float> floats) { return {reinterpret_cast<const vec3 *>(floats.data()), floats.size() / 3u}; }
inline std::span<const float> Floats(std::span<const vec3> points) { return {reinterpret_cast<const float *>(points.data()), points.size() * 3u}; }

uint32_t LongestAxis(auto size) { return size[0] >= size[1] && size[0] >= size[2] ? 0u : size[1] >= size[2] ? 1u : 2u; }
// Requires at least one point.
inline std::array<vec3, 2> Bounds(std::span<const vec3> points) {
    std::array box{points[0], points[0]};
    for (const auto &point : points) box = {Min(point, box[0]), Max(point, box[1])};
    return box;
}
// Bounds centered at the origin with the longest side `side`, or empty for zero or non-finite extent
inline std::vector<vec3> Fitted(std::span<const vec3> points, float side) {
    const auto [low, high] = Bounds(points);
    const auto size = high - low;
    const float extent = size[LongestAxis(size)];
    if (!(extent > 0.f) || !std::isfinite(extent)) return {};
    std::vector<vec3> fitted(points.size());
    std::ranges::transform(points, fitted.begin(), [&](vec3 point) { return (point - .5f * (low + high)) * (side / extent); });
    return fitted;
}
// Entry t sums the areas of the triangles before t, and the last entry is the total.
inline std::vector<double> AreasBefore(std::span<const vec3> points, std::span<const uint32_t> triangles) {
    std::vector<double> before{0.};
    for (size_t t = 0u; t < triangles.size(); t += 3u) {
        const numeric::dvec3 a{points[triangles[t]]}, b{points[triangles[t + 1u]]}, c{points[triangles[t + 2u]]};
        before.push_back(before.back() + .5 * Length(Cross(b - a, c - a)));
    }
    return before;
}
} // namespace ml
