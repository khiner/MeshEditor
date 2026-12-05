#pragma once

#include "numeric/VectorMath.h"

#include <cmath>

// Its axes are the derived normal, the corner's first non-degenerate polygon edge projected off it, and their cross product.
// Degenerate inputs take fixed fallback axes, so encode and decode rebuild the same frame.
struct CornerNormalFrame {
    vec3 Normal, Ref, Ortho;
};

inline CornerNormalFrame ComputeCornerFrame(vec3 normal, vec3 p0, vec3 next, vec3 previous) {
    const auto n = Length(normal) > 0.f ? normal : vec3{0, 0, 1};
    const auto ref = [&]() -> vec3 {
        for (const auto p : {next, previous}) {
            const auto edge = p - p0;
            const auto rejected = edge - n * Dot(edge, n);
            const auto len = Length(rejected);
            if (len > 1e-3f * Length(edge)) return rejected / len;
        }
        const auto axis = std::abs(n.x) < 0.5f ? vec3{1, 0, 0} : vec3{0, 1, 0};
        return Normalize(Cross(n, axis));
    }();
    return {n, ref, Cross(n, ref)};
}

// A custom normal as (polar, azimuth) angles in the corner frame.
// The polar angle is the atan2 of the tangent-plane part's length and the normal part, which holds small angles that an acos of the dot loses.
inline vec2 EncodeNormalOffset(vec3 custom, const CornerNormalFrame &frame) {
    const auto x = Dot(custom, frame.Ref), y = Dot(custom, frame.Ortho);
    const auto polar = std::atan2(std::sqrt(x * x + y * y), Dot(custom, frame.Normal));
    // Azimuth is zero at the poles, where it is undefined.
    const auto azimuth = x == 0.f && y == 0.f ? 0.f : std::atan2(y, x);
    return {polar, azimuth};
}

inline vec3 DecodeNormalOffset(vec2 offset, const CornerNormalFrame &frame) {
    return std::cos(offset.x) * frame.Normal + std::sin(offset.x) * (std::cos(offset.y) * frame.Ref + std::sin(offset.y) * frame.Ortho);
}
