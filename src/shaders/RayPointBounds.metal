#include "PointSpan.metal"
#include "gpu/RayTracingRecord.h"

kernel void RayPointBoundsKernel(
    uint i [[thread_position_in_grid]],
    device const BindlessSet &b [[buffer(0)]],
    constant uint &count [[buffer(1)]],
    constant SceneViewUBO &view [[buffer(2)]],
    device const RayPointJob *jobs [[buffer(3)]],
    device AABB *bounds [[buffer(4)]]
) {
    const auto job = jobs[PartitionPoint(count, [&](uint j) { return jobs[j].First <= i; }) - 1];
    const auto instance = BindlessBuffer(InstanceRecord, b, view.InstanceRecordSlot)[job.Slot];
    const auto mesh = BindlessBuffer(MeshRecord, b, view.MeshRecordSlot)[instance.Mesh];
    const auto draw = ComposeDraw(mesh, instance, job.Slot, 2u);
    const auto position = [&](uint v) {
        const uint address = HandleAddress<MeshElementBlockSize>(b, draw.Connectivity.Tables.Vertices, v);
        if (draw.FirstPositionBlock != InvalidOffset)
            return float3(BindlessBuffer(packed_float3, b, view.PosedPositionSlot)[PosedIndex(BindlessBuffer(uint, b, view.VertexPlacesSlot), draw.FirstPositionBlock, address)]);
        return float3(BindlessBuffer(Vertex, b, draw.VertexSlot)[address].Position);
    };
    const auto span = ReadSpan(b, mesh.PointData, i - job.First, position);
    if (span.Stencil.Valid) bounds[i] = span.Bounds();
    else {
        const auto p = position(i - job.First);
        bounds[i] = {p, p};
    }
}
