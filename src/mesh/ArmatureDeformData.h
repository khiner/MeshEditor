#pragma once

#include "gpu/Types.h"

#include <cmath>
#include <span>
#include <vector>

// Pack joint influences vertex-major in groups of four and pad with zero weights.
struct ArmatureDeformData {
    uint32_t Groups{1};
    std::vector<uvec4> Joints;
    std::vector<vec4> Weights;
};

// Count through the last nonzero group, with a minimum of one.
inline uint32_t HeldGroups(const ArmatureDeformData &deform) {
    for (uint32_t g = deform.Groups; g-- > 1u;) {
        for (size_t i = g; i < deform.Weights.size(); i += deform.Groups) {
            if (deform.Weights[i] != vec4{0}) return g + 1u;
        }
    }
    return 1u;
}

// Return zero for zero total weight and preserve unit sums within rounding error.
inline float WeightScale(std::span<const vec4> weights) {
    float sum = 0.f;
    for (const auto &w : weights) sum = sum + w[0] + w[1] + w[2] + w[3];
    if (std::abs(sum - 1.f) <= float(4u * weights.size()) * std::numeric_limits<float>::epsilon()) return 1.f;
    return sum > 0.f ? 1.f / sum : 0.f;
}

inline void NormalizeWeights(std::span<vec4> weights) {
    const float inv = WeightScale(weights);
    for (auto &w : weights) w = vec4{w[0] * inv, w[1] * inv, w[2] * inv, w[3] * inv};
}
