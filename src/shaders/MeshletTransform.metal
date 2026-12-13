#include "MeshletNonTriangle.metal"
#include "VertexTransform.metal"
#include "gpu/MeshletLimit.h"
#include "gpu/VisibilityId.h"

// Emit one attribute-carrying vertex per corner because indexed mesh output produces nondeterministic attributes on this driver.
// Opaque meshlets emit welded positions and fetch attributes during shading.
using MeshletOutput = metal::mesh<MeshletVertexVaryings, void, uint(MeshletLimit::MaxTriangles) * 3u, uint(MeshletLimit::MaxTriangles), metal::topology::triangle>;
using MeshletVisibilityOutput = metal::mesh<MeshletPositionVaryings, MeshletVisibilityPrimitiveVaryings, uint(MeshletLimit::MaxVertices), uint(MeshletLimit::MaxTriangles), metal::topology::triangle>;

inline uint MeshletVisibilityId(uint visible_index, uint triangle) {
    return (visible_index << uint(VisibilityId::TriangleBits)) | triangle;
}

[[mesh]] void MeshletForwardMesh(
    MeshletOutput output,
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threadgroup_position [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc, threadgroup_position.x);
    if (!work.Valid) {
        output.set_primitive_count(0u);
        return;
    }
    output.set_primitive_count(work.Meshlet.TriangleCount);
    if (thread_index >= work.Meshlet.TriangleCount * 3u) return;
    MeshletVertexVaryings out;
    const bool coarse = MeshletCoarse(work.Meshlet);
    const uint local_triangle = thread_index / 3u;
    // Coarse triangles have no source-triangle identity.
    const uint triangle = coarse ? 0u : work.Payloads.TriangleIds[work.Meshlet.TriangleOffset + local_triangle];
    const MeshletTriangleCorners corners = ResolveMeshletCorners(scene, work.Draw, work.Payloads, work.Meshlet, triangle, local_triangle);
    const uint vertex_index = corners.CornerIds[thread_index % 3u];
    const uint vertex_id = corners.VertexIds[thread_index % 3u];
    const bool flat_face = (work.Payloads.LocalTriangles[work.Meshlet.LocalTriangleOffset + local_triangle][0] & uint(MeshletGeometryEncoding::FlatTriangleBit)) != 0u;
    SetVertexVaryings(out, TransformVertex(scene, work.Draw, vertex_index, vertex_index, vertex_id, false, !flat_face, coarse, corners.CoarseNormal));
    const Transform world = MeshletWorld(scene, work.Draw);
    const auto face = coarse ? MeshletCoarseFace(scene, work.Primitive, work.Instance, work.Draw, world) :
                               MeshletFace(scene, work.Draw, work.Instance, world, triangle, flat_face);
    out.FlatWorldNormal = face.FlatWorldNormal;
    out.FaceOverlayFlags = face.FaceOverlayFlags;
    out.MaterialIndex = face.MaterialIndex;
    out.WorldScale = face.WorldScale;
    out.PickId = work.Draw.FirstInstance + 1u;
    out.ElementId = face.ElementId;
    out.Facing = BackfaceCullFacing(view, VisibilityDoubleSided(view, scene.Materials(view.MaterialSlot)[face.MaterialIndex]), float3(world.S));
    out.Topology = uint(MeshPrimitiveTopology::Triangle);
    out.PointCoord = float2(0.0f);
    out.InstanceSlot = work.Draw.FirstInstance;
    if (MeshletElementHidden(scene, work, pc, thread_index / 3u)) out.Position = float4(0.f);
    output.set_vertex(thread_index, out);
    output.set_index(thread_index, thread_index);
}

[[mesh]] void MeshletVisibilityMesh(
    MeshletVisibilityOutput output,
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threadgroup_position [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc, threadgroup_position.x);
    if (!work.Valid) {
        output.set_primitive_count(0u);
        return;
    }
    const uint topology = MeshletPrimitiveTopology(work.Meshlet);
    if (topology == uint(MeshPrimitiveTopology::Triangle) && thread_index < work.Meshlet.VertexCount) {
        const uint source_vertex = MeshletSourceVertex(work.Payloads, work.Meshlet, thread_index);
        const uint vertex_id = MeshletVertexId(scene, work.Draw, topology, source_vertex);
        output.set_vertex(thread_index, MeshletPositionVaryings{MeshletPosition(scene, work.Draw, MeshletWorld(scene, work.Draw), vertex_id)});
    } else if (topology != uint(MeshPrimitiveTopology::Triangle) && thread_index < work.Meshlet.TriangleCount * 4u) {
        const uint element = thread_index / 4u;
        const uint corner = thread_index & 3u;
        output.set_vertex(thread_index, MeshletPositionVaryings{NonTrianglePosition(scene, work.Payloads, work.Draw, work.Meshlet, topology, element, corner)});
    }
    const bool triangles_topology = topology == uint(MeshPrimitiveTopology::Triangle);
    const uint primitive_count = work.Meshlet.TriangleCount * (triangles_topology ? 1u : 2u);
    if (thread_index < primitive_count) {
        const uint element = triangles_topology ? thread_index : thread_index / 2u;
        const bool hidden = MeshletElementHidden(scene, work, pc, element);
        for (uint corner = 0u; corner < 3u; ++corner) {
            uint index = 0u;
            if (!hidden) {
                if (triangles_topology) index = work.Payloads.LocalTriangles[work.Meshlet.LocalTriangleOffset + thread_index][corner] & uint(MeshletGeometryEncoding::LocalIndexMask);
                else index = element * 4u + line_quad_corner((thread_index & 1u) * 3u + corner);
            }
            output.set_index(thread_index * 3u + corner, index);
        }
        output.set_primitive(thread_index, MeshletVisibilityPrimitiveVaryings{MeshletVisibilityId(work.VisibleIndex, thread_index)});
    }
    output.set_primitive_count(primitive_count);
}
