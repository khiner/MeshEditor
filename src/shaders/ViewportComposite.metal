#pragma once
#include "Bindless.metal"
#include "Varyings.metal"
#include "gpu/ViewportCompositePushConstants.h"
#include "tonemapping.metal"

// `layer` holds premultiplied display colors in front of the scene.
inline float4 CompositeViewport(const thread Scene &scene, constant ViewportCompositePushConstants &pc, QuadVaryings in, float4 layer) {
    const float4 overlay = pc.HasOverlay != 0u ? scene.SampleTex(pc.OverlayColorSamplerSlot, in.TexCoord) : float4(0.0f);

    // The view transform acts on unassociated radiance, and premultiplied coverage returns after it.
    const float4 scene_color = scene.SampleTex(pc.SceneColorSamplerSlot, in.TexCoord);
    // At zero coverage the foreground can still contribute reflected or emitted light.
    const float association = scene_color.a > 0.f ? scene_color.a : 1.f;
    const float3 radiance = scene_color.rgb / association;
    const float3 scene_display = pc.ViewTransform == 2u ? radiance : SceneToDisplay(radiance, pc.ViewTransform == 1u);
    const float3 below = scene_display * association + float3(scene.Theme.Colors.Background) * (1.0f - scene_color.a);
    const float3 base = below * (1.0f - layer.a) + layer.rgb;
    return float4(base * (1.0f - overlay.a) + overlay.rgb, 1.0f);
}

fragment float4 ViewportCompositeFragment(
    QuadVaryings in [[stage_in]],
    SCENE_ARGS,
    constant ViewportCompositePushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    return CompositeViewport(Scene{bindless, view, theme, workspace}, pc, in, float4(0.0f));
}

fragment float4 ViewportCompositeSplatsFragment(
    QuadVaryings in [[stage_in]],
    SCENE_ARGS,
    constant ViewportCompositePushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    texture2d<float, access::read> splats [[texture(0)]]
) {
    return CompositeViewport(Scene{bindless, view, theme, workspace}, pc, in, splats.read(uint2(in.Position.xy)));
}
