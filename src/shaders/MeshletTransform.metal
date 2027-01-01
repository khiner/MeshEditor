#include "MeshletNonTriangle.metal"
#include "gpu/MeshletLimit.h"
#include "gpu/VisibilityId.h"
#include "gpu/MeshletVisibilityConstant.h"

constant bool CanonicalOpaquePass [[function_constant(uint(MeshletVisibilityConstant::CanonicalOpaque))]];
constant bool CanonicalOpaque = is_function_constant_defined(CanonicalOpaquePass) && CanonicalOpaquePass;

using MeshletVisibilityOutput = metal::mesh<MeshletPositionVaryings, MeshletVisibilityPrimitiveVaryings, uint(MeshletLimit::MaxVertices), uint(MeshletLimit::MaxTriangles), metal::topology::triangle>;

inline uint MeshletVisibilityId(uint visible_index, uint triangle) {
    return (visible_index << uint(VisibilityId::TriangleBits)) | triangle;
}

[[mesh]] void MeshletVisibilityMesh(
    MeshletVisibilityOutput output,
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threadgroup_position [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc, threadgroup_position.x, CanonicalOpaque);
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
