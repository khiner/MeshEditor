#pragma once
// Adapted from KhronosGroup/glTF-Sample-Renderer tonemapping.glsl.
#include <metal_stdlib>
using namespace metal;

constant float GAMMA = 2.2f;
constant float INV_GAMMA = 1.0f / GAMMA;

inline float3 linearTosRGB(float3 color) { return pow(color, float3(INV_GAMMA)); }
inline float3 sRGBToLinear(float3 color) { return pow(color, float3(GAMMA)); }

constant float startCompression = 0.8f - 0.04f;
constant float desaturation = 0.15f;

inline float3 toneMapPBRNeutral(float3 color) {
    const float x = min(color.r, min(color.g, color.b));
    const float offset = x < 0.08f ? x - 6.25f * x * x : 0.04f;
    color -= offset;

    const float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return color;

    const float d = 1.0f - startCompression;
    const float newPeak = 1.0f - d * d / (peak + d - startCompression);
    color *= newPeak / peak;

    const float g = 1.0f - 1.0f / (desaturation * (peak - newPeak) + 1.0f);
    return mix(color, float3(newPeak), g);
}

// Tone mapping reaches no bright saturated colors. Lower their peak until it does.
inline float3 inverseToneMapPBRNeutral(float3 color) {
    const float d = 1.0f - startCompression;
    const float low = min(color.r, min(color.g, color.b)), high = max(color.r, max(color.g, color.b));
    if (high >= startCompression) {
        // The highest peak at which a color with this lowest channel is in range.
        const float q = low / (desaturation * max(0.9f - low, 1e-3f)), b = 2.0f * d + q;
        const float room = 2.0f * d * d / (b + sqrt(b * b - 4.0f * d * d));
        const float newPeak = min(high, 1.0f - max(room, 0.02f));
        const float peak = d * d / (1.0f - newPeak) - d + startCompression;
        const float g = 1.0f - 1.0f / (desaturation * (peak - newPeak) + 1.0f);
        color = max((min(color, newPeak) - newPeak * g) / (1.0f - g), 0.0f) * (peak / newPeak);
    }
    const float x = min(color.r, min(color.g, color.b));
    return color + (x < 0.04f ? 0.4f * sqrt(x) - x : 0.04f);
}

inline float3 linearToDisplay(float3 color) { return linearTosRGB(toneMapPBRNeutral(color)); }

// Display values from scene values and back, with tone mapping in rendered views.
inline float3 SceneToDisplay(float3 color, bool toneMap) { return toneMap ? linearToDisplay(color) : linearTosRGB(color); }
inline float3 DisplayToScene(float3 color, bool toneMap) {
    const float3 linear = sRGBToLinear(clamp(color, 0.0f, 1.0f));
    return toneMap ? inverseToneMapPBRNeutral(linear) : linear;
}

// The scene light of a premultiplied layer with display colors.
// Blending the light matches blending the display colors over middle gray.
inline float3 LayerLight(float4 layer, bool toneMap) {
    const float3 below = (1.0f - layer.a) * float3(0.18f);
    return max(DisplayToScene(layer.rgb + (1.0f - layer.a) * SceneToDisplay(float3(0.18f), toneMap), toneMap) - below, 0.0f);
}

// Blend a layer with display colors over a scene color. Both are premultiplied.
inline float4 BlendDisplay(float4 layer, float4 scene, bool toneMap, float holdout = 0.f) {
    const float alpha = layer.a + (1.0f - layer.a) * scene.a - holdout;
    if (layer.a <= 0.0f) return scene;
    if (alpha <= 0.f) return float4(0);
    const float3 below = scene.a > 0.0f ? SceneToDisplay(scene.rgb / scene.a, toneMap) * scene.a : float3(0.0f);
    return float4(DisplayToScene((layer.rgb + (1.0f - layer.a) * below) / alpha, toneMap) * alpha, alpha);
}
