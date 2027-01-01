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
    const auto instance = *SceneRow<InstanceRecord>(b, view.InstanceRecordSlot, view.SurfaceInstances, job.Slot);
    const auto mesh = *SceneRow<MeshRecord>(b, view.MeshRecordSlot, view.SurfaceMeshes, instance.Mesh);
    const auto draw = ComposeDraw(mesh, instance, job.Slot, 2u);
    const auto position = [&](uint v) {
        if (draw.FirstPosition != InvalidOffset) return float3(BindlessBuffer(packed_float3, b, view.PosedPositionSlot)[draw.FirstPosition + v]);
        return float3(BindlessBuffer(Vertex, b, draw.VertexSlot)[draw.Connectivity.Bases.Vertices + v].Position);
    };
    const auto span = ReadSpan(b, mesh.PointData, mesh.Splats.Shape, i - job.First, position);
    if (span.Stencil.Valid) {
        const float opacity = SplatOpacity(b, mesh.Splats.Opacities, i - job.First);
        bounds[i] = span.Bounds(min(SplatExtent, sqrt(2.f * log(max(opacity / LeastRayOpacity, 1.f)))));
    } else {
        const auto p = position(i - job.First);
        bounds[i] = {p, p};
    }
}
