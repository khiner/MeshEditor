#pragma once
#include "ElementOverlay.metal"
#include "MeshletEditGeometry.metal"
#include "gpu/MeshletLimit.h"

constant uint MeshletEditSimdGroups = 5u;
using MeshletEditEdgeOutput = metal::mesh<EdgeQuadVaryings, void, uint(MeshletLimit::MaxTriangles) * 4u, uint(MeshletLimit::MaxTriangles) * 2u, metal::topology::triangle>;
using MeshletSelectEdgeOutput = metal::mesh<ElementIdFragmentVaryings, void, uint(MeshletLimit::MaxTriangles) * 2u, uint(MeshletLimit::MaxTriangles), metal::topology::line>;
using MeshletSelectEdgePointOutput = metal::mesh<ElementIdVaryings, void, uint(MeshletLimit::MaxTriangles) * 2u, uint(MeshletLimit::MaxTriangles) * 2u, metal::topology::point>;
using MeshletSelectFacePointOutput = metal::mesh<ElementIdVaryings, void, uint(MeshletLimit::MaxTriangles) * 3u, uint(MeshletLimit::MaxTriangles) * 3u, metal::topology::point>;
using MeshletSelectFaceOutput = metal::mesh<FaceIdFragmentVaryings, void, uint(MeshletLimit::MaxTriangles) * 3u, uint(MeshletLimit::MaxTriangles), metal::topology::triangle>;

inline uint EditFacePickId(const thread Scene &scene, const thread MeshletWork &work, uint face) {
    device const auto &mesh = scene.MeshRecords(scene.View.MeshRecordSlot)[work.Instance.Mesh];
    const SlotOffset parents = mesh.CageFaces;
    if (parents.Slot == InvalidSlot || face == InvalidOffset) return scene.FacePickId(work.Draw, face);
    const uint source = BindlessBuffer(uint, scene.B, parents.Slot)[parents.Offset + face];
    return scene.MeshRecords(scene.View.MeshRecordSlot)[mesh.CageMesh].Connectivity.Bases.Faces + source + 1u;
}

[[mesh]] void MeshletSelectFaceMesh(
    MeshletSelectFaceOutput output, uint thread_index [[thread_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc, group.x);
    if (!work.Valid || MeshletPrimitiveTopology(work.Meshlet) != uint(MeshPrimitiveTopology::Triangle)) {
        output.set_primitive_count(0u);
        return;
    }
    output.set_primitive_count(work.Meshlet.TriangleCount);
    if (thread_index >= work.Meshlet.TriangleCount) return;
    const uint triangle = work.Payloads.TriangleIds[work.Meshlet.TriangleOffset + thread_index];
    const auto corners = ResolveMeshletCorners(scene, work.Draw, work.Payloads, work.Meshlet, triangle, thread_index);
    const uint face = scene.TriangleFace(work.Draw, triangle);
    const bool hidden = EditElementHidden(scene, work.Draw, Element::Face, face);
    const Affine world = MeshletWorld(scene, work.Draw);
    const float3 scale = AxisScale(world);
    const uint material = MeshletFaceMaterialIndex(scene, work.Draw, face);
    const int facing = BackfaceCullFacing(view, scene.Materials(view.MaterialSlot)[material].DoubleSided, scale);
    for (uint corner = 0u; corner < 3u; ++corner) {
        const uint index = thread_index * 3u + corner;
        output.set_vertex(index, FaceIdFragmentVaryings{
                                     hidden ? float4(0.0f) : MeshletPosition(scene, work.Draw, world, corners.VertexIds[corner]),
                                     EditFacePickId(scene, work, face),
                                     facing,
                                 });
        output.set_index(index, index);
    }
}

[[mesh]] void MeshletEditEdgeMesh(
    MeshletEditEdgeOutput output, uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    threadgroup uint simd_counts[MeshletEditSimdGroups];
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc, group.x);
    if (!work.Valid) {
        output.set_primitive_count(0u);
        return;
    }
    MeshletEditEdgeGeometry geometry;
    const auto present = [&] {
        if (work.Draw.PointData.Slot == InvalidSlot) return ResolveMeshletEditEdgeCandidate(scene, work, bindless, thread_index, pc.EditEdgeCorner, geometry);
        if (thread_index >= work.Meshlet.VertexCount) return false;
        const auto v = MeshletSourceVertex(work.Payloads, work.Meshlet, thread_index);
        const auto span = ReadPoint(scene, work.Draw, v);
        device const auto &shape = span.Shape();
        if (!shape.Curves || EditElementHidden(scene, work.Draw, Element::Vertex, v)) return false;
        if (pc.EditEdgeCorner) {
            if (!shape.Tangents) return false;
            const float3 tangent = reinterpret_cast<device const packed_float3 *>(span.Words + shape.Tangents)[v];
            const float3 tip = scene.GetLocalPosition(work.Draw, v) + tangent * (pc.EditEdgeCorner == 1u ? 1.f / 3.f : -1.f / 3.f);
            const float4 clip = scene.ViewProj() * float4(TransformPoint(MeshletWorld(scene, work.Draw), tip), 1);
            geometry = {ControlClip(scene, work.Draw, v), clip, InvalidOffset, v, v};
            return true;
        }
        const auto strand = StrandAt(span.Words, shape, span.Owner);
        const bool last = v + 1 == strand.First + strand.Count;
        if (last && shape.Wrap != CurveWrap::Periodic) return false;
        const auto next = last ? strand.First : v + 1;
        if (EditElementHidden(scene, work.Draw, Element::Vertex, next)) return false;
        geometry = {ControlClip(scene, work.Draw, v), ControlClip(scene, work.Draw, next), InvalidOffset, v, next};
        return true;
    }();
    const uint2 compact = CompactPresent(present, thread_index, lane, simd_counts, MeshletEditSimdGroups);
    if (thread_index == 0u) output.set_primitive_count(compact.y * 2u);
    if (!present) return;

    const uint vertex_base = compact.x * 4u;
    const bool edit_edge = scene.View.EditElement == Element::Edge;
    const auto color = [&](uint vertex_id) {
        if (geometry.Edge == InvalidOffset) return EditEdgeColor(scene, EditVertexState(scene, work.Draw, vertex_id), false);
        return EditEdgeColor(scene, EditEdgeEndpointState(scene, work.Draw, geometry.Edge, vertex_id), edit_edge);
    };
    const EditEdgeOverlay edge{
        geometry.Clip0,
        geometry.Clip1,
        color(geometry.Vertex0),
        color(geometry.Vertex1),
        geometry.Edge != InvalidOffset && pc.RequiredInstanceFlags == uint(MeshletInstanceFlag::EditOverlay) && LayerBit(scene.B, work.Draw.SharpEdges, geometry.Edge),
    };
    for (uint corner = 0u; corner < 4u; ++corner) {
        output.set_vertex(vertex_base + corner, EditEdgeQuadCorner(scene, edge, corner));
    }
    for (uint i = 0u; i < 6u; ++i) {
        output.set_index(compact.x * 6u + i, vertex_base + line_quad_corner(i));
    }
}

[[mesh]] void MeshletSelectEdgeMesh(
    MeshletSelectEdgeOutput output, uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 group [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    threadgroup uint simd_counts[MeshletEditSimdGroups];
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc, group.x);
    if (!work.Valid) {
        output.set_primitive_count(0u);
        return;
    }
    MeshletEditEdgeGeometry edge;
    const auto present = ResolveMeshletEditEdgeCandidate(scene, work, bindless, thread_index, pc.EditEdgeCorner, edge);
    const uint2 compact = CompactPresent(present, thread_index, lane, simd_counts, MeshletEditSimdGroups);
    if (thread_index == 0u) output.set_primitive_count(compact.y);
    if (!present) return;
    ElementIdFragmentVaryings out{.Position = edge.Clip0, .ElementId = scene.ElementPickId(work.Draw, true, edge.Edge)};
    output.set_vertex(compact.x * 2u, out);
    out.Position = edge.Clip1;
    output.set_vertex(compact.x * 2u + 1u, out);
    output.set_index(compact.x * 2u, compact.x * 2u);
    output.set_index(compact.x * 2u + 1u, compact.x * 2u + 1u);
}

[[mesh]] void MeshletSelectEdgePointMesh(
    MeshletSelectEdgePointOutput output, uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 group [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    threadgroup uint simd_counts[MeshletEditSimdGroups];
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc, group.x);
    if (!work.Valid) {
        output.set_primitive_count(0u);
        return;
    }
    MeshletEditEdgeGeometry edge;
    const auto present = ResolveMeshletEditEdgeCandidate(scene, work, bindless, thread_index, pc.EditEdgeCorner, edge);
    const uint2 compact = CompactPresent(present, thread_index, lane, simd_counts, MeshletEditSimdGroups);
    if (thread_index == 0u) output.set_primitive_count(compact.y * 2u);
    if (!present) return;
    ElementIdVaryings out{.Position = edge.Clip0, .PointSize = 2.0f, .ElementId = scene.ElementPickId(work.Draw, true, edge.Edge)};
    output.set_vertex(compact.x * 2u, out);
    output.set_index(compact.x * 2u, compact.x * 2u);
    out.Position = edge.Clip1;
    output.set_vertex(compact.x * 2u + 1u, out);
    output.set_index(compact.x * 2u + 1u, compact.x * 2u + 1u);
}

[[mesh]] void MeshletSelectFacePointMesh(
    MeshletSelectFacePointOutput output, uint thread_index [[thread_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc, group.x);
    if (!work.Valid || MeshletPrimitiveTopology(work.Meshlet) != uint(MeshPrimitiveTopology::Triangle) || MeshletCoarse(work.Meshlet)) {
        output.set_primitive_count(0u);
        return;
    }
    if (thread_index == 0u) output.set_primitive_count(work.Meshlet.TriangleCount * 3u);
    if (thread_index >= work.Meshlet.TriangleCount) return;
    const uint source_triangle = work.Payloads.TriangleIds[work.Meshlet.TriangleOffset + thread_index];
    const MeshletTriangleCorners corners = ResolveMeshletCorners(scene, work.Draw, work.Payloads, work.Meshlet, source_triangle, thread_index);
    const uint face_id = scene.TriangleFace(work.Draw, source_triangle);
    const Affine world = MeshletWorld(scene, work.Draw);
    for (uint corner = 0u; corner < 3u; ++corner) {
        ElementIdVaryings out{.Position = MeshletPosition(scene, work.Draw, world, corners.VertexIds[corner]), .PointSize = 1.0f, .ElementId = EditFacePickId(scene, work, face_id)};
        if (EditElementHidden(scene, work.Draw, Element::Face, face_id)) {
            out.Position = float4(0.f);
            out.PointSize = 0.f;
            out.ElementId = 0u;
        }
        const uint output_index = thread_index * 3u + corner;
        output.set_vertex(output_index, out);
        output.set_index(output_index, output_index);
    }
}
