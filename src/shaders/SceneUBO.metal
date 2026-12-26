#pragma once
#include "Bindless.metal"

constant float PointSize = 8.0f;

inline bool CullBackfaces(constant SceneViewUBO &view, uint double_sided) {
    return view.BackfaceCulling == BackfaceCullingMode::Always ||
        (view.BackfaceCulling == BackfaceCullingMode::Material && double_sided == 0u);
}

inline uint VisibilityDoubleSided(constant SceneViewUBO &view, PBRMaterial material) {
    return material.DoubleSided || (view.RayActive && SolidMedium(material));
}

inline int BackfaceCullFacing(constant SceneViewUBO &view, uint double_sided, float3 scale) {
    if (!CullBackfaces(view, double_sided)) return 0;
    return scale.x * scale.y * scale.z < 0.0f ? -1 : 1;
}

inline uint2 NoisePixel(constant SceneViewUBO &view, uint2 pixel) {
    return (pixel + uint2(view.NoiseOrigin)) % 64u;
}

inline bool CameraClipped(const thread Scene &scene, float3 point, float radius = 0.f) {
    if (!scene.View.ClipPlaneCount) return false;
    const float3 local = scene.View.ViewRotation.Unpack() * (point - float3(scene.View.ClipOrigin));
    for (uint i = 0; i < scene.View.ClipPlaneCount; ++i) {
        const float4 plane = float4(BindlessBuffer(packed_float4, scene.B, scene.View.ClipPlaneSlot)[scene.View.ClipPlaneOffset + i]);
        if (dot(plane.xyz, local) + plane.w < -radius * length(plane.xyz)) return true;
    }
    return false;
}

// The unnormalized direction from a world point toward the viewer.
inline float3 TowardViewer(constant SceneViewUBO &view, float3 world_pos) {
    return view.ScreenPixelScale < 0.0f ? transpose(view.ViewRotation.Unpack()) * float3(-float2(view.CameraSlope), 1) : float3(view.CameraPosition) - world_pos;
}

template<typename SetT>
inline bool IsFrontFacing(const thread SceneT<SetT> &scene, float3 normal, float3 world_pos) {
    return dot(normal, TowardViewer(scene.View, world_pos)) >= 0.0f;
}

// Background rays have no camera translation.
// Orthographic pixels share one direction.
inline float3 WorldBackgroundDirection(const thread Scene &scene, float2 ndc) {
    const float3x3 rotation = scene.View.ViewRotation.Unpack();
    const float4x4 vp = scene.ViewProj();
    const float3x3 projection = float3x3(vp[0].xyz, vp[1].xyz, vp[2].xyz) * transpose(rotation);
    const float3 direction = scene.View.ScreenPixelScale < 0.0f ? float3(0, 0, -1) :
        float3(ndc.x / projection[0][0], ndc.y / projection[1][1], -1.0f);
    const float3 ray = transpose(rotation) * direction;
    const float2 slope = float2(scene.View.CameraSlope);
    return any(slope != 0.0f) ? ray + transpose(rotation) * float3(slope, 0) : ray;
}
// Return where the camera ray through a position in NDC starts.
inline float3 CameraRayOrigin(const thread Scene &scene, float2 ndc) {
    const float3 camera = float3(scene.View.CameraPosition);
    if (scene.View.ScreenPixelScale > 0.0f) return camera;
    const float3x3 rotation = scene.View.ViewRotation.Unpack();
    const float4x4 vp = scene.ViewProj();
    const float3x3 projection = float3x3(vp[0].xyz, vp[1].xyz, vp[2].xyz) * transpose(rotation);
    const float2 center = (vp * float4(camera, 1.0f)).xy;
    return camera + transpose(rotation) * float3((ndc - center) / float2(projection[0][0], projection[1][1]), 0.0f);
}

template<typename SetT>
inline float4 WireBaseColor(const thread SceneT<SetT> &scene) {
    constant ViewportThemeColors &colors = scene.Theme.Colors;
    return float4(float3(scene.View.InteractionMode == InteractionMode::Edit ? colors.WireEdit : colors.Wire), 1.0f);
}
