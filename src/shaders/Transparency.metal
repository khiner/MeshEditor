#pragma once
#include "Varyings.metal"
#include "gpu/BindlessBindings.h"
#include "gpu/FragmentList.h"

// The nearest four surfaces stay in raster-depth order, where a greater depth is nearer.
// Deeper layers keep their coverage and mean radiance in a weighted tail.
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
    if (values.Tail.a > 0.0f) color = float4(float3(values.Tail.rgb) * tail_alpha, tail_alpha) + transmittance * color;
    for (uint i = TransparencyLayers; i > 0u; --i) {
        const float4 layer = float4(values.Colors[i - 1u]);
        if (layer.a > 0.0f) {
            color = layer + (1.0f - layer.a) * color;
            transmittance *= 1.0f - layer.a;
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

// Stores a layer of color premultiplied by its alpha.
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
        const float alpha = float(incoming.a);
        if (alpha > 0.0f) {
            // Optical density supplies both the color weight and total transmittance, keeping the explicit image block within Metal's 64-byte sample limit.
            const float weight = -log(max(1.0f - alpha, 1e-6f));
            const float total = float(values.Tail.a) + weight;
            const float3 mean = mix(float3(values.Tail.rgb), float3(incoming.rgb) / alpha, weight / total);
            values.Tail = half4(float4(mean, min(total, 65504.0f)));
        }
    }
    return {values};
}

inline TransparencyStore StoreTransparency(TransparencyValues values, float4 color, float depth) {
    if (color.a <= 0.0f) return {values};
    return StoreTransparencyLayer(values, half4(float4(color.rgb * color.a, color.a)), depth);
}

// Lists each transparent fragment in front of the opaque surfaces by its triangle's key under its pixel, for the kernels that compute its pattern's inputs and shade it.
// The count includes a fragment past the lists' capacity, which the lists leave out.
[[early_fragment_tests]] fragment void TransparentListFragment(
    float4 position [[position]],
    uint key [[primitive_id]],
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]]
) {
    ListFragment(BindlessBufferMutable(uint, bindless, view.FragmentListSlot), view, uint2(position.xy), key);
}

// Writes the dispatch arguments of the entries the fragment lists hold.
kernel void FragmentListArguments(device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]], constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]]) {
    device uint *words = BindlessBufferMutable(uint, bindless, view.FragmentListSlot);
    words[1] = (min(words[0], view.FragmentCapacity) + FragmentThreadgroup - 1u) / FragmentThreadgroup;
    words[2] = words[3] = 1u;
}

// Stores the color the shading kernel wrote to a transparent fragment's entry, which its triangle's key finds in its pixel's list, in its pixel's transparency layers.
// A negative alpha marks a fragment without coverage, and a fragment the lists left out stores nothing.
fragment TransparencyStore TransparentCompositeFragment(
    float4 position [[position]],
    uint key [[primitive_id]],
    TransparencyValues values [[imageblock_data]],
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]]
) {
    device const uint *words = BindlessBuffer(uint, bindless, view.FragmentListSlot);
    for (uint entry = words[FragmentHead(view, uint2(position.xy))]; entry != FragmentListEnd; entry = words[FragmentEntryWord(view, entry) + 1u]) {
        device const uint *listed = words + FragmentEntryWord(view, entry);
        if (listed[0] != key) continue;
        const half4 color = as_type<half4>(uint2(listed[2], listed[3]));
        return color.a < 0.0h ? TransparencyStore{values} : StoreTransparencyLayer(values, color, position.z);
    }
    return {values};
}

fragment half4 TransparencyResolveFragment(
    TransparencyValues values [[imageblock_data]],
    half4 background [[color(0), raster_order_group(0)]]
) {
    float transmittance;
    return half4(CompositeTransparency(values, float4(background), transmittance));
}

// Resolves the transparent layers over the background, with their light the mean of the refinement frames' light, which `mean` holds.
// The layers' coverage is the same in every frame, so the mean of their composite over black is the composite of their mean light.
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
    const float weight = view.ShadowSampleWeight;
    float3 light = layers.rgb;
    if (weight < 1.0f) {
        const float3 previous = mean.read(pixel).rgb;
        light = previous + (light - previous) * weight;
    }
    if (weight > 0.0f) mean.write(float4(light, 0.0f), pixel);
    return half4(float4(light, layers.a) + transmittance * float4(background));
}
