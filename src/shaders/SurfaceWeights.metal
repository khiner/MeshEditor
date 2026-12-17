#pragma once
#include "gpu/Types.h"

// Reuse topology provenance. Copies and midpoints fit in the header.
struct SurfaceWeights {
    device const uint *Headers;
    uint Span;
    bool Live(uint h) const { return Headers[2u*h] != InvalidOffset; }
    template<typename Fetch>
    float3 Evaluate(uint h, Fetch fetch) const {
        device const packed_uint2 *pairs = reinterpret_cast<device const packed_uint2 *>(Headers);
        const auto point = [&](uint i) { return float3(fetch(Headers[-1-int(i)])); };
        const uint2 entry = pairs[h];
        if (!(entry.y & 0x80000000u)) return .5f*(point(entry.x)+point(entry.y));
        float3 value = 0.f;
        for (uint i=0u; i<(entry.y & 0x7fffffffu); ++i) {
            const uint2 pair = pairs[Span+entry.x+i];
            value += point(pair.x)*as_type<float>(pair.y);
        }
        return value;
    }
};
