#pragma once
#include <metal_stdlib>
using namespace metal;
#include "gpu/Hash.h"

inline uint RayHash(uint x) { return HashMix(x); }
inline float RayRandom(thread uint &state) {
    state = RayHash(state + 0x9e3779b9u);
    return float(state >> 8) * (1.0f / 16777216.0f);
}
// Three values with ten bits each.
inline float3 RayRandom3(thread uint &state) {
    state = RayHash(state + 0x9e3779b9u);
    return float3(uint3(state, state >> 10u, state >> 20u) & 1023u) * (1.f / 1024.f);
}
inline float3x3 RayFrame(float3 n) {
    const float3 t = normalize(cross(abs(n.z) < 0.999f ? float3(0, 0, 1) : float3(1, 0, 0), n));
    return float3x3(t, cross(n, t), n);
}
