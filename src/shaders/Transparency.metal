#pragma once
#include "VisibilityDecode.metal"
#include "gpu/FragmentList.h"

// Sort the nearest four surfaces by raster depth, with larger values closer to the camera.
// Accumulate coverage and weighted mean radiance for deeper layers.
constant uint TransparencyLayers = 4u;
struct TransparencyValues {
    half4 Colors [[raster_order_group(0)]][TransparencyLayers];
    float Depths [[raster_order_group(0)]][TransparencyLayers];
    half4 Tail [[raster_order_group(0)]];
};
struct TransparencyStore {
    TransparencyValues Values [[imageblock_data]];
};

fragment TransparencyStore TransparencyInitFragment() {
    TransparencyStore out{};
    for (uint i = 0; i < TransparencyLayers; ++i) out.Values.Depths[i] = -INFINITY;
    return out;
}

// Composites the layers over `under`, and sets `transmittance` to the part of `under` they leave uncovered.
inline float4 CompositeTransparency(TransparencyValues values, float4 under, thread float &transmittance) {
    transmittance = exp(-float(values.Tail.a));
    const float tail_alpha = 1.0f - transmittance;
    float4 color = under;
    color = float4(float3(values.Tail.rgb) * (values.Tail.a > 0.h ? tail_alpha / float(values.Tail.a) : 1.f), tail_alpha) + transmittance * color;
    for (uint i = TransparencyLayers; i > 0u; --i) {
        const float4 layer = float4(values.Colors[i - 1u]);
        if (isfinite(values.Depths[i - 1u])) {
            const bool holdout = layer.a <= -2.f;
            const float coverage = holdout ? -2.f - layer.a : layer.a;
            color = (holdout ? float4(0) : layer) + (1.0f - coverage) * color;
            transmittance *= 1.0f - coverage;
        }
    }
    return color;
}

inline bool TransparencyBefore(float depth, half4 color, float other_depth, half4 other_color) {
    if (depth != other_depth) return depth > other_depth;
    for (uint i = 0; i < 4u; ++i)
        if (color[i] != other_color[i]) return color[i] < other_color[i];
    return false;
}

inline TransparencyStore StoreTransparencyLayer(TransparencyValues values, half4 incoming, float depth) {
    for (uint i = 0; i < TransparencyLayers; ++i) {
        if (TransparencyBefore(depth, incoming, values.Depths[i], values.Colors[i])) {
            const half4 displaced_color = values.Colors[i];
            const float displaced_depth = values.Depths[i];
            values.Colors[i] = incoming;
            values.Depths[i] = depth;
            incoming = displaced_color;
            depth = displaced_depth;
            if (!isfinite(depth)) return {values};
        }
    }
    if (isfinite(depth)) {
        const float alpha = incoming.a <= -2.h ? -2.f - float(incoming.a) : float(incoming.a);
        // Accumulate radiance times optical density. The weight/alpha limit at zero is one.
        const float weight = -log(max(1.f - alpha, 1e-6f));
        const float scale = alpha > 0.f ? weight / alpha : 1.f;
        values.Tail = half4(float4(values.Tail) + float4(float3(incoming.rgb) * scale, weight));
    }
    return {values};
}

inline TransparencyStore StoreTransparency(TransparencyValues values, float4 color, float depth) {
    if (color.a <= 0.0f) return {values};
    return StoreTransparencyLayer(values, half4(float4(color.rgb * color.a, color.a)), depth);
}

// List visible transparent triangle keys per pixel for pattern evaluation and shading.
// Count overflowing fragments even when the list has no space to store them.
[[early_fragment_tests]] fragment void TransparentListFragment(
    float4 position [[position]],
    uint key [[primitive_id]],
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]]
) {
    ListFragment(BindlessBufferMutable(uint, bindless, view.FragmentListSlot), view, uint2(position.xy), key);
}

kernel void FragmentListArguments(device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]], constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]]) {
    device uint *words = BindlessBufferMutable(uint, bindless, view.FragmentListSlot);
    words[1] = (min(words[0], view.FragmentCapacity) + FragmentThreadgroup - 1u) / FragmentThreadgroup;
    words[2] = words[3] = 1u;
}

// Resolve each triangle key in its pixel list and store the shaded color in the corresponding transparency layer.
// A negative alpha marks a fragment without coverage, and a fragment the lists left out stores nothing.
struct TransparentLayer {
    TransparencyValues Values [[imageblock_data]];
    float Depth [[depth(any)]];
};
fragment TransparentLayer TransparentCompositeFragment(
    float4 position [[position]],
    uint key [[primitive_id]],
    TransparencyValues values [[imageblock_data]],
    SCENE_ARGS,
    constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    device const uint *words = BindlessBuffer(uint, bindless, view.FragmentListSlot);
    for (uint entry = words[FragmentHead(view, uint2(position.xy))]; entry != FragmentListEnd; entry = words[FragmentEntryWord(view, entry) + 1u]) {
        device const uint *listed = words + FragmentEntryWord(view, entry);
        if (listed[0] != key) continue;
        const half4 color = as_type<half4>(uint2(listed[2], listed[3]));
        if (color.a == -1.0h) break;
        // A point proxy is projected onto the near plane. Use the surface depth for both testing and sorting.
        if (position.z == 1.f) {
            const auto resolved = ResolveVisibilityPrimitive(key, bindless, view, pc);
            if (resolved.Draw.PointData.Slot != InvalidSlot) {
                const uint v = resolved.Payloads.TriangleIds[resolved.Meshlet.TriangleOffset + resolved.LocalTriangle / 2u];
                const auto hit = TracePoint(Scene{bindless, view, theme, workspace}, resolved.Draw, v, position.xy);
                if (!hit.Valid) break;
                position.z = hit.Depth;
            }
        }
        return {StoreTransparencyLayer(values, color, position.z).Values, position.z};
    }
    return {values, position.z};
}

fragment half4 TransparencyResolveFragment(
    TransparencyValues values [[imageblock_data]],
    half4 background [[color(0), raster_order_group(0)]]
) {
    float transmittance;
    return half4(CompositeTransparency(values, float4(background), transmittance));
}

// Resolve over the background using mean layer lighting across refinement frames.
// Constant coverage makes the mean composite over black equal to compositing the mean light.
fragment half4 TransparencyResolveMeanFragment(
    TransparencyValues values [[imageblock_data]],
    half4 background [[color(0), raster_order_group(0)]],
    float4 position [[position]],
    texture2d<float, access::read_write> mean [[texture(0)]],
    constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]]
) {
    float transmittance;
    const float4 layers = CompositeTransparency(values, float4(0.0f), transmittance);
    const uint2 pixel = uint2(position.xy);
    const float weight = view.SampleWeight;
    // Show the mean as the texture stores it, so that frames after the last sample repeat its image.
    half3 light = half3(layers.rgb);
    if (weight < 1.0f) {
        const float3 previous = mean.read(pixel).rgb;
        light = half3(previous + (layers.rgb - previous) * weight);
    }
    if (weight > 0.0f) mean.write(float4(float3(light), 0.0f), pixel);
    return half4(float4(float3(light), layers.a) + transmittance * float4(background));
}
