#pragma once
#include "Bindless.metal"
#include "ScreenSpace.metal"

// A surface's one-pixel depth step along an axis, from its depth differences to the pixels on each side.
// The step is toward the nearer neighbor, and at a pixel nearer than both it is the smaller difference, which stays on the pixel's own surface at an outline.
inline float SurfaceDepthStep(float next, float previous) {
    const float nearer = max(next, previous);
    return nearer > 0.0f ? nearer : min(abs(next), abs(previous));
}

// The depth below which an overlay centered in `pixel` is behind the scene surface.
// A flat surface's depth anywhere in a pixel differs from its depth at the pixel center by at most half its one-pixel step on each axis.
template<typename SetT>
inline float SceneDepthFloor(const thread SceneT<SetT> &scene, int2 pixel) {
    // The 2x2 blocks that end and start at the pixel hold it and its four axis neighbors.
    constexpr sampler texels(coord::pixel, address::clamp_to_edge, filter::nearest);
    const float4 before = scene.B.Sampler[scene.View.SceneDepthSamplerSlot].Texture.gather(texels, float2(pixel), int2(0), component::x);
    const float4 after = scene.B.Sampler[scene.View.SceneDepthSamplerSlot].Texture.gather(texels, float2(pixel) + 1.0f, int2(0), component::x);
    const float depth = after.w;
    const float step_x = SurfaceDepthStep(after.z - depth, before.x - depth);
    const float step_y = SurfaceDepthStep(after.x - depth, before.z - depth);
    return (depth - 0.5f * (step_x + step_y)) * (1.0f - DepthRounding);
}

// The opacity of an overlay element centered at `center_px` with `depth` there.
// An element behind the scene surface takes the view's behind-surface opacity.
template<typename SetT>
inline float OverlayOpacity(const thread SceneT<SetT> &scene, float2 center_px, float depth) {
    const float behind = scene.View.OverlayBehindOpacity;
    if (behind >= 1.0f) return 1.0f;
    return depth < SceneDepthFloor(scene, int2(center_px)) ? behind : 1.0f;
}

// `clip` at the same pixel and the view's early depth, the position an overlay draws at while its shader tests the scene depth with `OverlayOpacity`.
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
