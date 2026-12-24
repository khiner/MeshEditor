#include "mesh/ConnectivityWritePages.h"

#include "mesh/MeshStore.h"
#include "mesh/PageFootprint.h"
#include "state/Registry.h"

void CaptureConnectivityPrepareWrites(state::Registry &r, uint32_t id, const MeshConnectivityJob &job, std::span<const uint32_t> vertex_blocks, std::span<const uint32_t> halfedge_blocks, std::span<const uint32_t> face_blocks) {
    const auto &meshes = r.Resources.get<MeshStore>();
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    PageFootprint pages;
    pages.Add(a.OutgoingHalfedges, record.Vertices, vertex_blocks);
    for (const auto *values : {&a.HalfedgeFaces, &a.OppositeHalfedges, &a.HalfedgeEdges}) pages.Add(*values, record.FaceCorners, halfedge_blocks);
    if (!job.FaceStarts) pages.Add(a.FaceRanges, record.FaceData, face_blocks);
    pages.CaptureWrites();
}
