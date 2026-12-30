#pragma once
#include "Dome.h"
#include "SceneUBO.metal"
#include "Varyings.metal"
#include "gpu/BackgroundConstant.h"

constant bool TransmissionPrepass [[function_constant(uint(BackgroundConstant::TransmissionPrepass))]];

constant float2 BackgroundPositions[4] = {float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1)};

vertex NdcVaryings BackgroundVertex(uint vertex_id [[vertex_id]]) {
    const float2 p = BackgroundPositions[vertex_id];
    // Place the quad on the far plane for depth-tested geometry to cover.
    return {float4(p, 1.0f, 1.0f), p};
}

fragment float4 BackgroundFragment(
    NdcVaryings in [[stage_in]],
    SCENE_ARGS
) {
    const Scene scene{bindless, view, theme, workspace};
    if (view.WorldOpacity <= 0.0f || view.Ibl.SpecularEnvSamplerSlot == InvalidSlot) discard_fragment();

    const float3 world_dir = normalize(WorldBackgroundDirection(scene, in.Ndc));
    const float3 env_dir = view.EnvRotation.Unpack() * world_dir;
    const uint mip_count = max(view.Ibl.SpecularEnvMipCount, 1u);
    const float lod = clamp(view.BackgroundBlur, 0.0f, 1.0f) * float(mip_count - 1u);
    const float3 linear_color = scene.SampleCubeLod(view.Ibl.SpecularEnvSamplerSlot, env_dir, lod).rgb * view.EnvIntensity + DomeBackground(scene, world_dir, saturate(view.BackgroundBlur), InvalidOffset, false, !TransmissionPrepass);
    return float4(TransmissionPrepass ? linear_color : linear_color * view.Exposure, view.WorldOpacity);
}
