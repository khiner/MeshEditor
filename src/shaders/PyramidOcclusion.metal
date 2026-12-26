#pragma once
#include "Bindless.metal"
#include "ScreenSpace.metal"

inline float ProjectedDiameterPixels(const thread Scene &scene, float3 center, float radius) {
    if (scene.View.ScreenPixelScale <= 0.0f) return 2.0f * radius / -scene.View.ScreenPixelScale;
    const float distance = max(length(center - float3(scene.View.CameraPosition)) - radius, scene.View.CameraNear);
    return 2.0f * radius / (distance * scene.View.ScreenPixelScale);
}

// Check full occlusion of a pixel rectangle at `depth`.
// With `nearest`, whether it lies wholly in front of a nearest-depth pyramid.
inline bool RectPastPyramid(const thread Scene &scene, uint pyramid_slot, float2 min_px, float2 max_px, float depth, bool nearest = false) {
    const float2 viewport_size = float2(scene.View.ViewportSize);
    // The pyramid's first level is half resolution.
    min_px = clamp(min_px, 0.0f, viewport_size) * 0.5f;
    max_px = clamp(max_px, 0.0f, viewport_size) * 0.5f;
    const float max_dim = max(max_px.x - min_px.x, max_px.y - min_px.y);
    const int mip_count = int(scene.B.Sampler[pyramid_slot].Texture.get_num_mip_levels());
    const int level = clamp(int(ceil(log2(max(max_dim * 0.5f, 1.0f)))), 0, mip_count - 1);
    const int2 data_max = (int2(viewport_size) - 1) >> (level + 1);
    const int2 lo = clamp(int2(min_px) >> level, int2(0), data_max);
    const int2 hi = clamp(int2(max_px) >> level, int2(0), data_max);
    if (hi.x - lo.x > 3 || hi.y - lo.y > 3) return false;
    float occluder = nearest ? 0.0f : 1.0f;
    for (int y = lo.y; y <= hi.y; ++y) {
        for (int x = lo.x; x <= hi.x; ++x) {
            const float held = scene.FetchTex(pyramid_slot, int2(x, y), uint(level)).r;
            occluder = nearest ? max(occluder, held) : min(occluder, held);
        }
    }
    return nearest ? depth >= occluder : DepthBehind(depth, occluder);
}

// Check full occlusion of the projected world-space box after expanding it by margin pixels.
inline bool BoxPastPyramid(
    const thread Scene &scene, uint pyramid_slot, float3 center, float3 ax, float3 ay, float3 az, float margin, bool nearest = false
) {
    const float4x4 view_proj = scene.ViewProj();
    float2 uv_min = float2(1e30f), uv_max = float2(-1e30f);
    float nearest_depth = 0.0f, farthest_depth = 1e30f;
    for (uint c = 0; c < 8; ++c) {
        const float3 corner = center + ((c & 1u) ? ax : -ax) + ((c & 2u) ? ay : -ay) + ((c & 4u) ? az : -az);
        const float4 clip = view_proj * float4(corner, 1.0f);
        if (clip.w <= 0.0f) return false;
        const float3 ndc = clip.xyz / clip.w;
        const float2 uv = ndc_to_uv(ndc.xy);
        uv_min = min(uv_min, uv);
        uv_max = max(uv_max, uv);
        nearest_depth = max(nearest_depth, ndc.z);
        farthest_depth = min(farthest_depth, ndc.z);
    }
    if (nearest_depth >= 1.0f) return false;
    const float2 viewport_size = float2(scene.View.ViewportSize);
    return RectPastPyramid(scene, pyramid_slot, uv_min * viewport_size - margin, uv_max * viewport_size + margin, nearest ? farthest_depth : nearest_depth, nearest);
}
