#pragma once
#include "LineQuad.metal"
#include "EditSelection.metal"
#include "OverlayOcclusion.metal"
#include "SceneUBO.metal"

inline float4 EditEdgeColor(const thread Scene &scene, uint state, bool direct_selection) {
    constant ViewportThemeColors &colors = scene.Theme.Colors;
    if ((state & STATE_ACTIVE) != 0u) return float4(float4(colors.ElementActive).rgb, 1.0f);
    if ((state & STATE_SELECTED) == 0u) return WireBaseColor(scene);
    return direct_selection ? float4(float3(colors.EdgeSelected), 1.0f) :
                              float4(float3(colors.EdgeSelectedIncidental), 1.0f);
}

inline float4 EditVertexColor(const thread Scene &scene, uint state) {
    constant ViewportThemeColors &colors = scene.Theme.Colors;
    if ((state & STATE_ACTIVE) != 0u) return float4(float4(colors.ElementActive).rgb, 1.0f);
    if ((state & STATE_SELECTED) != 0u) return float4(float3(colors.VertexSelected), 1.0f);
    return float4(float3(colors.Vertex), 1.0f);
}

struct EditEdgeOverlay {
    float4 Clip0, Clip1;
    float4 Color0, Color1;
    bool Sharp;
};

inline EdgeQuadVaryings EditEdgeQuadCorner(
    const thread Scene &scene, float4 clip0, float4 clip1, float4 color, bool sharp, uint corner
) {
    constant ViewportThemeColors &colors = scene.Theme.Colors;
    const float edge_width = scene.Theme.EdgeWidth;
    // EdgeWidth is a half-width.
    // Sharp marks add one band and every edge adds a 0.5px AA fringe.
    const float half_width = edge_width + (sharp ? max(edge_width, 1.0f) : 0.0f) + 0.5f;

    auto out = StrokeQuadCorner(scene, clip0, clip1, color, sharp ? float4(float3(colors.EdgeSharp), 1.0f) : float4(0.0f), half_width, corner);
    out.Position = AtEarlyDepth(scene, out.Position);
    return out;
}

inline EdgeQuadVaryings EditEdgeQuadCorner(
    const thread Scene &scene, const thread EditEdgeOverlay &edge, uint corner
) {
    const float4 color = line_quad_endpoint(corner) == 0u ? edge.Color0 : edge.Color1;
    return EditEdgeQuadCorner(scene, edge.Clip0, edge.Clip1, color, edge.Sharp, corner);
}

// A point behind the scene surface at its center hides or fades as a whole.
inline PointVaryings EditPointSprite(const thread Scene &scene, float4 position, float4 color) {
    const float opacity = position.w > 0.0f ?
        OverlayOpacity(scene, ndc_to_uv(position.xy / position.w) * float2(scene.View.ViewportSize), position.z / position.w) :
        0.0f;
    return {AtEarlyDepth(scene, position), opacity > 0.0f ? PointSize : 0.0f, float4(color.rgb, color.a * opacity)};
}

inline PointVaryings ElementPointSprite(
    const thread Scene &scene, DrawData draw, float4 position, uint vertex_id
) {
    const uint state = EditVertexState(scene, draw, vertex_id);
    constant ViewportThemeColors &colors = scene.Theme.Colors;
    const float4 color = scene.View.InteractionMode == InteractionMode::Object && scene.View.ShowOverlays != 0u ?
        scene.ObjectSelectionColor(scene.InstanceState(draw), float4(float3(colors.Vertex), 1.0f)) :
        EditVertexColor(scene, state);
    PointVaryings out = EditPointSprite(scene, position, color);
    if (scene.View.InteractionMode == InteractionMode::Excite &&
        (state & (STATE_SELECTED | STATE_ACTIVE)) == 0u) {
        out.PointSize = 0.0f;
    }
    return out;
}
