#pragma once
#include "BoundsShared.metal"
#include "gpu/SelectionAggregate.h"
#include "VertexBounds.metal"

// Each group writes one entry's bounds to its instances, folding the vertex block boxes of a pose.
kernel void BoundsCombineKernel(
    uint tid [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    threadgroup float3 *shared_min [[threadgroup(0)]],
    threadgroup float3 *shared_max [[threadgroup(1)]],
    SCENE_ARGS,
    constant BoundsReducePushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const BoundsEntry entry=scene.BoundsEntries(pc.BoundsEntrySlot)[VertexBoundsTile(bindless,pc,group_id).x];
    float3 lo=AabbEmptyMin, hi=AabbEmptyMax;
    if (entry.FirstBoundsBlock!=InvalidOffset) {
        device const AABB *boxes=BindlessBuffer(AABB,bindless,view.PosedBoundsSlot)+entry.FirstBoundsBlock*RenderBlockSize;
        for (uint k=tid;k<entry.VertexBlockCount;k+=BoundsFoldLanes) {
            lo=min(lo,float3(boxes[k].Min));
            hi=max(hi,float3(boxes[k].Max));
        }
    } else if (entry.VertexRoot.Slot!=InvalidSlot) {
        const SelectionAggregate aggregate=BindlessBuffer(SelectionAggregate,bindless,entry.VertexRoot.Slot)[entry.VertexRoot.Offset];
        if (aggregate.LiveCount) {
            lo=float3(aggregate.Bounds.Min);
            hi=float3(aggregate.Bounds.Max);
        }
    }
    FoldSharedAabb(shared_min,shared_max,BoundsFoldLanes,tid,lo,hi);
    const AABB box{packed_float3(shared_min[0]),packed_float3(shared_max[0])};
    for (uint k=tid;k<entry.InstanceCount;k+=BoundsFoldLanes) {
        const uint slot=entry.Instances.Slot==InvalidSlot ? entry.FirstInstance+k : BindlessBuffer(uint,bindless,entry.Instances.Slot)[entry.Instances.Offset+k];
        BindlessBufferMutable(AABB,bindless,pc.BoundsSlot)[slot]=box;
    }
}
