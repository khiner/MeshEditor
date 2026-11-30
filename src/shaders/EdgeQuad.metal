#pragma once
#include "gpu/EditOverlayConstant.h"
#include "OverlayOcclusion.metal"
#include "Varyings.metal"

constant bool IncludeOuter [[function_constant(uint(EditOverlayConstant::IncludeOuter))]];
// Whether the scene surface hides or fades the stroke.
constant bool SceneOccluded [[function_constant(uint(EditOverlayConstant::SceneOccluded))]];

// Matches Blender's overlay_shader_shared.hh constant values.
constant float EdgeQuadDiscRadius = 0.5641895835477563f * 1.05f;
inline float EdgeQuadSmoothWeight(float distance) {
    return smoothstep(0.5f - EdgeQuadDiscRadius, 0.5f + EdgeQuadDiscRadius, distance);
}

inline OverlayTargets ShadeEdgeQuad(EdgeQuadVaryings in, const thread Scene &scene, bool include_outer, bool scene_occluded) {
    // The fragment's offset from the nearest point of the stroke's center line, and the depth the stroke rasterized with at that point.
    const float2 tangent = float2(dfdx(in.EdgeCoord.x), dfdy(in.EdgeCoord.x)), normal = float2(dfdx(in.EdgeCoord.y), dfdy(in.EdgeCoord.y));
    const float2 from_center = tangent * (in.EdgeCoord.x - clamp(in.EdgeCoord.x, 0.0f, in.EdgeLength)) + normal * in.EdgeCoord.y;
    const float center_depth = in.Position.z - dot(float2(dfdx(in.Position.z), dfdy(in.Position.z)), from_center);
    const float edge_width = scene.Theme.EdgeWidth;
    const float cap = max(max(-in.EdgeCoord.x, in.EdgeCoord.x - in.EdgeLength), 0.0f);
    const float dist = length(float2(cap, in.EdgeCoord.y)) - max(edge_width - 0.5f, 0.0f);
    const float mix_w = EdgeQuadSmoothWeight(dist);
    float4 color = in.Color;
    if (include_outer && in.OuterColor.a > 0.0f) {
        color = mix(in.OuterColor, color, 1.0f - mix_w);
        color.a *= 1.0f - EdgeQuadSmoothWeight(dist - max(edge_width, 1.0f));
    } else {
        color.a *= 1.0f - mix_w;
    }
    if (color.a <= 0.0f) discard_fragment();
    if (scene_occluded) color.a *= OverlayOpacity(scene, in.Position.xy - from_center, OverlayDepth(scene, center_depth));
    if (color.a <= 0.0f) discard_fragment();
    return {float4(color.rgb * color.a, color.a)};
}

fragment OverlayTargets EdgeQuadFragment(
    EdgeQuadVaryings in [[stage_in]],
    SCENE_ARGS
) {
    const Scene scene{bindless, view, theme, workspace};
    return ShadeEdgeQuad(in, scene, IncludeOuter, SceneOccluded);
}
