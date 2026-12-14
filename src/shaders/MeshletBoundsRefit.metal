#include "ElementWorkShared.metal"
#include "EnclosingSphere.metal"
#include "PointSpan.metal"
#include "gpu/MeshletBoundsJob.h"

kernel void MeshletBoundsRefit(JOB_TABLE_ARGS(MeshletBoundsJob)) {
    JOB_TILE_THREAD(job, i, MeshletBoundsTile);
    if (i >= job.Count) return;
    const uint address = job.MeshletAddresses.Storage.Slot == InvalidSlot ? job.First + i : WorkGroupElement(b, job.MeshletAddresses, i);
    if (address == InvalidOffset) return;
    device MeshletRecord *records = BindlessBufferMutable(MeshletRecord,b,job.MeshletSlot);
    MeshletRecord record = records[address];
    if (!record.VertexCount) return;
    device const uint *vertices = BindlessBuffer(uint,b,job.MeshletVertexSlot)+job.VertexBase+record.VertexOffset;
    device const uchar *local = BindlessBuffer(uchar,b,job.LocalTrianglesSlot)+(job.LocalTriangleBase+record.LocalTriangleOffset)*3u;
    if (job.PointData.Slot != InvalidSlot) FitPointBounds(record, b, job.PointData, vertices, [&](uint handle) {
        return float3(BindlessBuffer(Vertex, b, job.VertexSlot)[HandleAddress<MeshElementBlockSize>(b, job.VertexTable, handle)].Position);
    });
    else FitClusterBounds(record, local, [&](uint v) {
        const uint handle = record.Topology == 0u ? BindlessBuffer(uint,b,job.CornerSlot)[HandleAddress<MeshElementBlockSize>(b,job.CornerTable,vertices[v])] : vertices[v];
        return float3(BindlessBuffer(Vertex,b,job.VertexSlot)[HandleAddress<MeshElementBlockSize>(b,job.VertexTable,handle)].Position);
    });
    records[address] = record;
}
