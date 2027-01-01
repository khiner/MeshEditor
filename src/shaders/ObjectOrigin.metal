#pragma once
#include "Bindless.metal"
#include "gpu/ObjectOriginPushConstants.h"

struct ObjectOriginVaryings {
    float4 Position [[position]];
    float2 Offset [[user(Offset)]]; // From the dot's center, in render pixels.
    float3 Color [[user(Color)]] [[flat]];
};

constant float2 OriginCorners[4] = {float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1)};

// Clip unselected and inactive origin dots.
// Use instance draw order to resolve overlaps independently of slot layout.
vertex ObjectOriginVaryings ObjectOriginVertex(
    uint vertex_id [[vertex_id]],
    uint order [[instance_id]],
    SCENE_ARGS,
    constant ObjectOriginPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const uint slot = BindlessBuffer(uint, bindless, pc.InstanceMapSlot)[order];
    const ObjectOriginVaryings culled{float4(2.0f, 2.0f, 2.0f, 1.0f), float2(0.0f), float3(0.0f)};
    const uint state = uint(scene.InstanceStates(view.InstanceStateSlot)[slot]);
    if ((state & (STATE_SELECTED | STATE_ACTIVE)) == 0u || (state & InstancePrimaryHidden) != 0u) return culled;
    const uint mesh = scene.Instance(slot).Mesh;
    constexpr uint skip = uint(MeshletInstanceFlag::OverlayOnly) | uint(MeshletInstanceFlag::SharedSurface);
    if (mesh != InvalidOffset && (scene.Mesh(mesh).Display.Flags & skip) != 0u) return culled;
    const float4 clip = scene.ViewProj() * float4(float3(scene.Model(slot).P), 1.0f);
    if (clip.w <= 0.0f) return culled;
    const float2 offset = OriginCorners[vertex_id] * (pc.RadiusPx + 1.0f);
    constant ViewportThemeColors &colors = scene.Theme.Colors;
    return {
        float4(clip.xy / clip.w + offset * 2.0f / float2(view.ViewportSize), 0.0f, 1.0f),
        offset,
        (state & STATE_ACTIVE) != 0u ? float3(colors.ObjectActive) : float3(colors.ObjectSelected),
    };
}

fragment float4 ObjectOriginFragment(
    ObjectOriginVaryings in [[stage_in]],
    constant ObjectOriginPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const float distance = length(in.Offset);
    const float coverage = saturate(pc.RadiusPx + 0.5f - distance);
    if (coverage <= 0.0f) discard_fragment();
    const float fill = saturate(pc.RadiusPx - pc.OutlinePx + 0.5f - distance);
    return float4(in.Color * fill * coverage, coverage);
}
