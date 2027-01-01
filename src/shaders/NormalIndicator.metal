#pragma once
#include "LineQuad.metal"
#include "MeshletResolve.metal"
#include "SceneUBO.metal"
#include "VertexBlocks.metal"
#include "gpu/MeshletLimit.h"

constant float NormalIndicatorLengthScale = 0.25f;
constant uint NormalIndicatorThreads = uint(MeshletLimit::MaxVertices);
constant uint NormalIndicatorSimdGroups = NormalIndicatorThreads / 32u;
using NormalIndicatorOutput = metal::mesh<EdgeQuadVaryings, void, NormalIndicatorThreads * 4u, NormalIndicatorThreads * 2u, metal::topology::triangle>;

inline float MeanIncidentEdgeLength(const thread Scene &scene, DrawData draw, uint vertex_id, float3 position) {
    const ConnectivityView conn{scene.B, draw.Connectivity};
    float total = 0.0f;
    uint count = 0u;
    const auto add = [&](uint corner) {
        total += length(scene.GetLocalPosition(draw, scene.CornerVertex(draw, corner)) - position);
        ++count;
    };
    // Read the start of each incoming edge at the opposite corner or the previous corner on boundaries.
    for (const auto item : conn.Fan(vertex_id)) {
        const uint h = item.x;
        if (conn.IncomingEdge(h) != InvalidOffset) {
            const uint opposite = conn.Opposite(h);
            add(opposite != InvalidOffset ? opposite : conn.Previous(h));
        }
        if (conn.BoundaryOutgoingEdge(h) != InvalidOffset) add(conn.Next(h));
    }
    return count ? total / float(count) : 0.0f;
}

inline void VertexNormalSegment(const thread Scene &scene, DrawData draw, uint vertex_id, thread float3 &start, thread float3 &end) {
    start = scene.GetLocalPosition(draw, vertex_id);
    const float3 normal = scene.GetVertexNormal(draw, vertex_id);
    end = start + NormalIndicatorLengthScale * MeanIncidentEdgeLength(scene, draw, vertex_id, start) * normal;
}

inline void FaceNormalSegment(const thread Scene &scene, DrawData draw, uint element, thread float3 &start, thread float3 &end) {
    const ConnectivityView conn{scene.B, draw.Connectivity};
    const uint2 loop = conn.FaceHalfedges(element);
    float3 sum = float3(0);
    for (uint h = loop.x; h < loop.y; ++h) sum += scene.GetLocalPosition(draw, scene.CornerVertex(draw, h));
    float area = 0.f;
    const uint first = scene.FaceTriangles(scene.View.FaceTriangleStartSlot)[scene.FaceAddress(draw, element)];
    for (uint i = 0u; i < loop.y - loop.x - 2u; ++i) {
        const uint3 h = uint3(BindlessBuffer(packed_uint3, scene.B, draw.TriangleSlot)[draw.Connectivity.Bases.Triangles + first + i]);
        const float3 a = scene.GetLocalPosition(draw, scene.CornerVertex(draw, h.x));
        const float3 b = scene.GetLocalPosition(draw, scene.CornerVertex(draw, h.y));
        const float3 c = scene.GetLocalPosition(draw, scene.CornerVertex(draw, h.z));
        area += 0.5f * length(cross(b - a, c - a));
    }
    start = sum / float(loop.y - loop.x);
    end = start + NormalIndicatorLengthScale * sqrt(area) * scene.GetFaceNormal(draw, element);
}

// Capture the same segments before the transient polygon reader releases its connectivity.
kernel void SurfaceIndicators(SCENE_ARGS, constant SurfaceIndicatorJob &pc [[buffer(BufferIndex_PushConstants)]], uint i [[thread_position_in_grid]]) {
    const Scene scene{bindless, view, theme, workspace};
    InstanceRecord instance{};
    instance.FirstPosition = instance.FirstNormal = InvalidOffset;
    const auto draw = ComposeDraw(pc.Mesh, instance, 0);
    const auto element = BindlessBuffer(uint, bindless, pc.Handles)[i];
    float3 start, end;
    if (i < pc.Faces) FaceNormalSegment(scene, draw, element, start, end);
    else VertexNormalSegment(scene, draw, element, start, end);
    auto dst = BindlessBufferMutable(packed_float3, bindless, pc.Output) + 2 * (pc.First + i);
    dst[0] = packed_float3(start);
    dst[1] = packed_float3(end);
}

inline void EmitNormalIndicator(
    thread NormalIndicatorOutput output, uint thread_index, uint lane, threadgroup uint *simd_counts,
    const thread Scene &scene, DrawData draw, uint element, bool faces, SlotOffset indicators = {InvalidSlot, 0u}
) {
    const bool sampled = indicators.Slot != InvalidSlot;
    const uint present = element != InvalidOffset && (sampled || !EditElementHidden(scene, draw, faces ? Element::Face : Element::Vertex, element)) ? 1u : 0u;
    const uint2 compact = CompactPresent(present, thread_index, lane, simd_counts, NormalIndicatorSimdGroups);
    if (thread_index == 0u) output.set_primitive_count(compact.y * 2u);
    if (present == 0u) return;

    const Affine world = MeshletWorld(scene, draw);
    float3 start, end;
    if (sampled) {
        const auto p = BindlessBuffer(packed_float3, scene.B, indicators.Slot) + 2u * (indicators.Offset + element);
        start = p[0];
        end = p[1];
    } else if (faces) FaceNormalSegment(scene, draw, element, start, end);
    else VertexNormalSegment(scene, draw, element, start, end);

    constant ViewportThemeColors &colors = scene.Theme.Colors;
    const float4 color = float4(float3(faces ? colors.FaceNormal : colors.VertexNormal), 1.0f);
    float4 clip[2];
    for (uint endpoint = 0u; endpoint < 2u; ++endpoint) {
        const float3 world_pos = TransformPoint(world, endpoint == 0u ? start : end);
        clip[endpoint] = scene.ViewProj() * float4(world_pos, 1.0f);
    }
    EmitStroke(output, compact.x, scene, clip[0], clip[1], color, true);
}

// Emits each face from the finest cluster containing its first triangle.
[[mesh]] void FaceNormalIndicatorMesh(
    NormalIndicatorOutput output,
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 threadgroup_position [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    threadgroup uint simd_counts[NormalIndicatorSimdGroups];
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc, threadgroup_position.x);
    if (!work.Valid) {
        output.set_primitive_count(0u);
        return;
    }
    uint element = InvalidOffset;
    if (!MeshletCoarse(work.Meshlet) && thread_index < work.Meshlet.TriangleCount) {
        const uint triangle = work.Payloads.TriangleIds[work.Meshlet.TriangleOffset + thread_index];
        const uint face = scene.TriangleFace(work.Draw, triangle);
        if (face != InvalidOffset && triangle == scene.FaceTriangles(scene.View.FaceTriangleStartSlot)[scene.FaceAddress(work.Draw, face)]) element = face;
    }
    EmitNormalIndicator(output, thread_index, lane, simd_counts, scene, work.Draw, element, true);
}

[[mesh]] void VertexNormalIndicatorMesh(
    NormalIndicatorOutput output,
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 threadgroup_position [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant VertexBlockPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    threadgroup uint simd_counts[NormalIndicatorSimdGroups];
    const Scene scene{bindless, view, theme, workspace};
    if (pc.Indicators.Slot != InvalidSlot) {
        const auto draw = scene.InstanceDraw(pc.Instance);
        const uint index = threadgroup_position.x * NormalIndicatorThreads + thread_index;
        const bool live = (scene.InstanceState(draw) & InstancePrimaryHidden) == 0u && index < pc.IndicatorCount;
        EmitNormalIndicator(output, thread_index, lane, simd_counts, scene, draw, live ? index : InvalidOffset, pc.FaceIndicators != 0u, pc.Indicators);
        return;
    }
    const VertexBlockLane work = ResolveVertexBlockLane(scene, pc, threadgroup_position.x, thread_index, scene.Theme.EdgeWidth + 0.5f);
    EmitNormalIndicator(output, thread_index, lane, simd_counts, scene, work.Draw, work.VertexId, false);
}
