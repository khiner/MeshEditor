#pragma once
#include "Bindless.metal"
#include "gpu/AABB.h"

#include "TRSUtils.metal"

template<typename SetT>
inline float4 MeshletPosition(const thread SceneT<SetT> &scene, DrawData draw, Affine world, uint vertex_id) {
    const float3 world_pos = TransformPoint(world, scene.GetLocalPosition(draw, vertex_id));
    return scene.ViewProj() * float4(world_pos, 1.0f);
}

struct OrientedBounds {
    float3 Center;
    float3 Ax, Ay, Az;
    bool Valid;
};

inline OrientedBounds TransformBounds(AABB bounds, Affine world) {
    const float3 lo = float3(bounds.Min), hi = float3(bounds.Max);
    if (lo.x > hi.x) return {};
    const float3 half_local = (hi - lo) * 0.5f;
    const auto linear = world.Linear.Unpack();
    return {
        TransformPoint(world, (lo + hi) * 0.5f),
        linear[0] * half_local.x,
        linear[1] * half_local.y,
        linear[2] * half_local.z,
        true,
    };
}

inline float2 TransformUvGradient(float2 gradient, float2 uv_scale, float uv_rotation) {
    const float s = sin(uv_rotation);
    const float c = cos(uv_rotation);
    const float2 scaled = gradient * uv_scale;
    return float2(c * scaled.x + s * scaled.y, c * scaled.y - s * scaled.x);
}

// KHR_texture_transform applies scale, then rotation, then offset.
inline float2 ApplyUvTransform(float2 uv, float2 uv_offset, float2 uv_scale, float uv_rotation) { return TransformUvGradient(uv, uv_scale, uv_rotation) + uv_offset; }
