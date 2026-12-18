#pragma once

#include "Range.h"
#include "animation/AnimationData.h"
#include "animation/AnimationSchema.h"

// Each independent logical range reserves a count and up to two (layer, weight) pairs per channel.
inline constexpr uint32_t ShapeListOffset(uint32_t offset) { return 3u + 5u * offset; }

// One float per target in the shared morph weight buffer.
struct MorphWeightRange {
    Range Weights;
    // An object can bind the same shared shapes with different channel names.
    std::vector<std::string> Channels{};
};

inline ChannelTarget WeightTarget(uint32_t index) { return {state::Key<MorphWeightRange>(), uint32_t(index * sizeof(float)), 1, ValueKind::Float}; }

// Extract one weight, keeping cubic tangents interleaved with their keys.
inline AnimationChannel WeightComponent(const AnimationChannel &packed, uint32_t i) {
    AnimationChannel out{.Target = WeightTarget(packed.Target.Offset / sizeof(float) + i), .Interp = packed.Interp, .Times = packed.Times, .Blocks = packed.Blocks};
    if (i < packed.Rest.size()) out.Rest.push_back(packed.Rest[i]);
    out.Values.reserve(packed.Values.size() / packed.Target.Count);
    for (size_t k = i; k < packed.Values.size(); k += packed.Target.Count) out.Values.push_back(packed.Values[k]);
    return out;
}
