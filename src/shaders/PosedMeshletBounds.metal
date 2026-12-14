#pragma once
#include "BoundsShared.metal"
#include "MeshletShared.metal"
#include "PointSpan.metal"
#include "gpu/AABB.h"
#include "gpu/PosedMeshletBoundsPushConstants.h"

kernel void PosedMeshletBoundsKernel(
    uint tid [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant PosedMeshletBoundsPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    device const PosedMeshletBoundsJob *jobs = BindlessBuffer(PosedMeshletBoundsJob,bindless,pc.JobsSlot);
    const auto job = jobs[PartitionPoint(pc.JobCount, [&](uint k) { return jobs[k].FirstGroup <= group_id; }) - 1u];
    const uint instance_id = job.Instance;
    const uint member = Resolve<RenderBlockSize>(SetTable(bindless,pc.Members,job.MemberSet),job.Members+group_id-job.FirstGroup);
    const uint meshlet_address = Resolve<RenderBlockSize>(SetTable(bindless,pc.Meshlets,job.MeshletSet),BindlessBuffer(uint,bindless,pc.MemberSlot)[member]);
    if (meshlet_address == InvalidOffset) return;
    const InstanceRecord instance = scene.InstanceRecords(view.InstanceRecordSlot)[instance_id];
    const MeshRecord mesh = scene.MeshRecords(view.MeshRecordSlot)[instance.Mesh];
    const uint destination = PoseAttributeIndex(bindless,pc.PosedMeshletBoundsNodesSlot,PoseNamespace(instance.MeshletBoundsNamespace,mesh.Display.MeshletBoundsNamespace),meshlet_address);
    if (destination == InvalidOffset) return;
    const MeshletRecord meshlet = BindlessBuffer(MeshletRecord,bindless,pc.MeshletSlot)[meshlet_address];
    const DrawData draw = ComposeDraw(mesh, instance, instance_id);
    float3 lo = AabbEmptyMin;
    float3 hi = AabbEmptyMax;
    // One 32-lane SIMD group reduces a meshlet, and each lane folds up to two vertices.
    for (uint v = tid; v < meshlet.VertexCount; v += 32u) {
        const uint source_vertex = BindlessBuffer(uint, bindless, pc.MeshletVertexSlot)[mesh.Display.Payloads.VertexCorners + meshlet.VertexOffset + v];
        const uint topology = meshlet.Topology;
        const uint vertex_id = MeshletVertexId(scene, draw, topology, source_vertex);
        if (draw.PointData.Slot != InvalidSlot) {
            const auto span = ReadSpan(bindless, draw.PointData, vertex_id, [&](uint v) { return scene.GetLocalPosition(draw, v); });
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
        BindlessBufferMutable(AABB, bindless, pc.PosedMeshletBoundsSlot)[destination] = {
            packed_float3(lo), packed_float3(hi)
        };
    }
}
