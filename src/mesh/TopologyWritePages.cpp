#include "mesh/TopologyWritePages.h"

#include "mesh/MeshStore.h"
#include "mesh/PageFootprint.h"
#include "state/Registry.h"

void CaptureTopologyEmitWrites(state::Registry &r, uint32_t id, const MeshTopologyJob &job, uint32_t triangle_count, std::span<const uint32_t> vertex_blocks, std::span<const uint32_t> face_blocks, bool selection) {
    if (uint64_t(job.DstFaceCount) * 3u > job.DstHalfedgeCount) throw std::invalid_argument("Topology output faces require at least three corners.");
    if (uint64_t(job.DstCornerOffset) + job.DstHalfedgeCount > UINT32_MAX) throw std::length_error("Topology output exceeds its handle space.");
    const auto &meshes = r.Resources.get<MeshStore>();
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    const auto corner_blocks = RunBlocks(job.DstCornerOffset, job.DstHalfedgeCount);
    PageFootprint pages;
    pages.Add(a.Vertices, record.Vertices, vertex_blocks);
    if (!job.DstFaceCount) {
        pages.Add(a.BaseVertexNormals, record.Vertices, vertex_blocks);
    }
    if (selection) pages.Layer(a.VertexSelection, record.Vertices.Blocks.Values, vertex_blocks);
    pages.Layer(a.VertexHidden, record.Vertices.Blocks.Values, vertex_blocks);
    pages.Layer(a.Skin.Values, record.Skin, vertex_blocks, record.StoredSkinGroups());
    pages.Layer(a.Morph.Values, record.Morph, vertex_blocks, record.StoredTargets());
    pages.Add(a.FaceCorners, record.FaceCorners, corner_blocks);
    pages.Add(a.HalfedgeFaces, record.FaceCorners, corner_blocks);
    pages.Add(a.OppositeHalfedges, record.FaceCorners, corner_blocks);
    pages.Add(a.FaceRanges, record.FaceData, face_blocks);
    pages.Add(a.FaceTriangles, record.FaceData, face_blocks);
    if (selection) pages.Layer(a.FaceSelection, record.FaceData.Blocks.Values, face_blocks);
    pages.Layer(a.FaceHidden, record.FaceData.Blocks.Values, face_blocks);
    pages.Add(a.Triangles, record.TriangleData, RunBlocks(job.DstTriangleOffset, triangle_count));
    pages.CaptureWrites();
}

void CaptureTopologyEdgeWrites(state::Registry &r, uint32_t id, std::span<const uint32_t> edge_blocks, bool selection) {
    const auto &meshes = r.Resources.get<MeshStore>();
    const auto &a = meshes.Arenas();
    const auto &edges = meshes.Get(id).EdgeData;
    PageFootprint pages;
    pages.Add(a.EdgeHalfedges, edges, edge_blocks);
    if (selection) pages.Layer(a.EdgeSelection, edges.Blocks.Values, edge_blocks);
    pages.Layer(a.EdgeHidden, edges.Blocks.Values, edge_blocks);
    pages.CaptureWrites();
}

void CaptureTopologyNormalWrites(state::Registry &r, uint32_t id, const MeshTopologyJob &job, const BufferArena<uint32_t> &retained) {
    if (!(job.CornerAttributes & MeshAttributeBit_Normal)) return;
    const auto &meshes = r.Resources.get<MeshStore>();
    const auto &a = meshes.Arenas();
    PageFootprint pages;
    const auto values = meshes.GetAttribute(meshes.FindAttribute(id, CustomNormalName)).Values;
    pages.Layer(a.Named.Vec2s, values, RunBlocks(job.DstCornerOffset, job.DstHalfedgeCount));
    pages.Layer(a.Named.Vec2s, values, WorkBlocks(retained, job.RetainedNormalCorners, job.RetainedNormalCornerCount));
    pages.CaptureWrites();
}
