#pragma once

#include "gpu/Types.h"

#include <cmath>
#include <span>
#include <vector>

// Each vertex's joint influences in Groups groups of four, vertex-major, with zero weights past its last influence.
struct ArmatureDeformData {
    uint32_t Groups{1};
    std::vector<uvec4> Joints;
    std::vector<vec4> Weights;
};

// The leading groups of four that hold every nonzero weight, and at least one.
inline uint32_t HeldGroups(const ArmatureDeformData &deform) {
    for (uint32_t g = deform.Groups; g-- > 1u;) {
        for (size_t i = g; i < deform.Weights.size(); i += deform.Groups) {
            if (deform.Weights[i] != vec4{0}) return g + 1u;
        }
    }
    return 1u;
}

// The scale that brings a vertex's weights summed in order to one, or zero when they sum to zero.
// Weights that sum to one up to the rounding of their sum keep a scale of one.
inline float WeightScale(std::span<const vec4> weights) {
    float sum = 0.f;
    for (const auto &w : weights) sum = sum + w[0] + w[1] + w[2] + w[3];
    if (std::abs(sum - 1.f) <= float(4u * weights.size()) * std::numeric_limits<float>::epsilon()) return 1.f;
    return sum > 0.f ? 1.f / sum : 0.f;
}

// Scales a vertex's weights by their WeightScale.
inline void NormalizeWeights(std::span<vec4> weights) {
    const float inv = WeightScale(weights);
    for (auto &w : weights) w = vec4{w[0] * inv, w[1] * inv, w[2] * inv, w[3] * inv};
}
