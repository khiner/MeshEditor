#pragma once
#include "LineQuad.metal"
#include "MeshletResolve.metal"
#include "PointSurface.metal"
#include "SceneUBO.metal"

inline float2 PointQuadCorner(uint corner) {
    return float2((corner & 2u) != 0u ? 1.0f : -1.0f, (corner & 1u) != 0u ? -1.0f : 1.0f);
}

inline float4 PointQuadPosition(const thread Scene &scene, float4 clip, uint corner) {
    clip.xy += PointQuadCorner(corner) * (PointSize * 0.5f) / float2(scene.View.ViewportSize) * 2.0f * clip.w;
    return clip;
}

inline uint NonTriangleVertexId(MeshletPayloads payloads, MeshletRecord meshlet, uint topology, uint element, uint corner) {
    const uint endpoint = topology == uint(MeshPrimitiveTopology::Line) ? line_quad_endpoint(corner) : 0u;
    const uint stride = topology == uint(MeshPrimitiveTopology::Line) ? 2u : 1u;
    return MeshletSourceVertex(payloads, meshlet, element * stride + endpoint);
}

inline float4 NonTrianglePosition(
    const thread Scene &scene, MeshletPayloads payloads,
    DrawData draw, MeshletRecord meshlet, uint topology, uint element, uint corner
) {
    const Transform world = MeshletWorld(scene, draw);
    const uint source_vertex = NonTriangleVertexId(payloads, meshlet, topology, element, corner);
    if (draw.PointData.Slot != InvalidSlot) return PointProxy(scene, draw, world, source_vertex, PointQuadCorner(corner));
    const float4 clip = MeshletPosition(scene, draw, world, source_vertex);
    if (topology == uint(MeshPrimitiveTopology::Point)) return PointQuadPosition(scene, clip, corner);
    const uint other = NonTriangleVertexId(payloads, meshlet, topology, element, corner ^ 2u);
    const float4 other_clip = MeshletPosition(scene, draw, world, other);
    const bool first = line_quad_endpoint(corner) == 0u;
    return line_quad_position(
        scene, first ? clip : other_clip, first ? other_clip : clip, corner, scene.Theme.EdgeWidth + 0.5f
    );
}
