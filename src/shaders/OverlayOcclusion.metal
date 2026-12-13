#pragma once
#include "Bindless.metal"
#include "ScreenSpace.metal"

// A surface's one-pixel depth step along an axis, from its depth differences to the pixels on each side.
// Use the nearer neighbor or the smaller difference at a local depth minimum to preserve outlines.
inline float SurfaceDepthStep(float next, float previous) {
    const float nearer = max(next, previous);
    return nearer > 0.0f ? nearer : min(abs(next), abs(previous));
}

// The depth below which an overlay centered in `pixel` is behind the scene surface.
// Bound planar depth variation from the pixel center by half the one-pixel step on each axis.
template<typename SetT>
inline float SceneDepthFloor(const thread SceneT<SetT> &scene, int2 pixel) {
    // Combine two 2×2 blocks sharing the center to sample four axial neighbors.
    constexpr sampler texels(coord::pixel, address::clamp_to_edge, filter::nearest);
    const float4 before = scene.B.Sampler[scene.View.SceneDepthSamplerSlot].Texture.gather(texels, float2(pixel), int2(0), component::x);
    const float4 after = scene.B.Sampler[scene.View.SceneDepthSamplerSlot].Texture.gather(texels, float2(pixel) + 1.0f, int2(0), component::x);
    const float depth = after.w;
    const float step_x = SurfaceDepthStep(after.z - depth, before.x - depth);
    const float step_y = SurfaceDepthStep(after.x - depth, before.z - depth);
    return (depth - 0.5f * (step_x + step_y)) * (1.0f - DepthRounding);
}

// An element behind the scene surface takes the view's behind-surface opacity.
template<typename SetT>
inline float OverlayOpacity(const thread SceneT<SetT> &scene, float2 center_px, float depth) {
    const float behind = scene.View.OverlayBehindOpacity;
    if (behind >= 1.0f) return 1.0f;
    return depth < SceneDepthFloor(scene, int2(center_px)) ? behind : 1.0f;
}

// Shift overlay clip positions to early depth and test original depth in OverlayOpacity.
template<typename SetT>
inline float4 AtEarlyDepth(const thread SceneT<SetT> &scene, float4 clip) {
    clip.z = clip.z * scene.View.EarlyDepthScale + clip.w * scene.View.EarlyDepthOffset;
    return clip;
}
// The depth of an overlay fragment from the early depth it rasterized with.
template<typename SetT>
inline float OverlayDepth(const thread SceneT<SetT> &scene, float early_depth) {
    return (early_depth - scene.View.EarlyDepthOffset) / scene.View.EarlyDepthScale;
}
