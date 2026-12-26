#pragma once
#include "BoundsShared.metal"
#include "MeshletShared.metal"
#include "PointSpan.metal"
#include "gpu/PosedMeshletBoundsPushConstants.h"

kernel void PosedMeshletBoundsKernel(
    uint tid [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant PosedMeshletBoundsPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    device const PosedMeshletBoundsJob *jobs = BindlessBuffer(PosedMeshletBoundsJob, bindless, pc.JobsSlot);
    const auto job = jobs[PartitionPoint(pc.JobCount, [&](uint k) { return jobs[k].FirstGroup <= group_id; }) - 1u];
    const uint instance_id = job.Instance;
    const uint handle = job.First + group_id - job.FirstGroup;
    const InstanceRecord instance = scene.InstanceRecords(view.InstanceRecordSlot)[instance_id];
    const MeshRecord mesh = scene.MeshRecords(view.MeshRecordSlot)[instance.Mesh];
    const uint address = mesh.Display.Bases.Meshlets + handle;
    if (!(BindlessBuffer(uint, bindless, pc.MeshletLiveSlot)[address / RenderBlockSize] >> (address % RenderBlockSize) & 1u)) return;
    const MeshletRecord meshlet = BindlessBuffer(MeshletRecord, bindless, pc.MeshletSlot)[address];
    if (meshlet.RefinedGroup != InvalidOffset) return;
    const DrawData draw = ComposeDraw(mesh, instance, instance_id);
    float3 lo = AabbEmptyMin;
    float3 hi = AabbEmptyMax;
    // One 32-lane SIMD group reduces a meshlet, and each lane folds up to two vertices.
    for (uint v = tid; v < meshlet.VertexCount; v += 32u) {
        const uint source_vertex = BindlessBuffer(uint, bindless, pc.MeshletVertexSlot)[mesh.Display.Payloads.VertexCorners + meshlet.VertexOffset + v];
        const uint topology = meshlet.Topology;
        const uint vertex_id = MeshletVertexId(scene, draw, topology, source_vertex);
        if (draw.PointData.Slot != InvalidSlot) {
            const auto span = ReadSpan(bindless, draw.PointData, mesh.Splats.Shape, vertex_id, [&](uint v) { return scene.GetLocalPosition(draw, v); });
            if (!span.Stencil.Valid) continue;
            const auto box = span.Bounds();
            lo = min(lo, float3(box.Min));
            hi = max(hi, float3(box.Max));
            continue;
        }
        const float3 position = scene.GetLocalPosition(draw, vertex_id);
        lo = min(lo, position);
        hi = max(hi, position);
    }
    lo = simd_min(lo);
    hi = simd_max(hi);
    if (tid == 0u) {
        BindlessBufferMutable(AABB, bindless, view.PosedBoundsSlot)[instance.FirstBounds + handle] = {
            packed_float3(lo), packed_float3(hi)
        };
    }
}
