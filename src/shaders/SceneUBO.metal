#pragma once
#include "Bindless.metal"

constant float PointSize = 8.0f;

inline bool CullBackfaces(constant SceneViewUBO &view, uint double_sided) {
    return view.BackfaceCulling == BackfaceCullingMode::Always ||
        (view.BackfaceCulling == BackfaceCullingMode::Material && double_sided == 0u);
}

inline uint VisibilityDoubleSided(constant SceneViewUBO &view, PBRMaterial material) {
    return material.DoubleSided || (view.RayActive && !material.Unlit && material.Transmission.Factor > 0.0f && material.Volume.ThicknessFactor > 0.0f);
}

inline int BackfaceCullFacing(constant SceneViewUBO &view, uint double_sided, float3 scale) {
    if (!CullBackfaces(view, double_sided)) return 0;
    return scale.x * scale.y * scale.z < 0.0f ? -1 : 1;
}

// The unnormalized direction from a world point toward the viewer, which is the view axis in an orthographic view.
inline float3 TowardViewer(constant SceneViewUBO &view, float3 world_pos) {
    return view.ScreenPixelScale < 0.0f ? transpose(view.ViewRotation.Unpack()) * float3(0, 0, 1) : float3(view.CameraPosition) - world_pos;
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
    return transpose(rotation) * direction;
}

template<typename SetT>
inline float4 WireBaseColor(const thread SceneT<SetT> &scene) {
    constant ViewportThemeColors &colors = scene.Theme.Colors;
    return float4(float3(scene.View.InteractionMode == InteractionMode::Edit ? colors.WireEdit : colors.Wire), 1.0f);
}
