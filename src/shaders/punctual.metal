#pragma once
// Adapted from KhronosGroup/glTF-Sample-Renderer punctual.glsl.
#include "Bindless.metal"

constant float LIGHT_EPSILON = 1e-4f;

// Returns `fallback` for a near-zero vector, avoiding NaN and infinity.
inline float3 safeNormalize(float3 v, float3 fallback) {
    const float len = length(v);
    return len > LIGHT_EPSILON ? (v / len) : fallback;
}

inline LightRecord LightBindingAt(device const BindlessSet &b, constant SceneViewUBO &view, uint i) {
    device const LightBinding &binding = BindlessBuffer(LightBinding, b, view.LightSlot)[view.LightOffset + i];
    return {binding, BindlessBuffer(LightSource, b, view.LightSourceSlot)[binding.Source]};
}

inline LightRecord LightAt(device const BindlessSet &b, constant SceneViewUBO &view, uint i) {
    return LightBindingAt(b, view, view.MeshLightCount + i);
}

inline float LightFalloff(float range, float distance) {
    return range > 0.f ? saturate(1.f - pow(distance / range, 4.f)) : 1.f;
}

inline float3 getLightEmissionDirection(Affine wt) {
    return -safeNormalize(wt.Linear.Unpack()[2], float3(0, 0, 1));
}
