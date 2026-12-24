#pragma once
#include "MorphDeform.metal"
#include "gpu/SurfacePose.h"
#include "SurfaceWeights.metal"
#include "TransformUtils.metal"
#include "BoundsShared.metal"
#include "VertexBounds.metal"

kernel void PosePrepassKernel(
    uint local_id [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    threadgroup float3 *shared_min [[threadgroup(0)]],
    threadgroup float3 *shared_max [[threadgroup(1)]],
    SCENE_ARGS,
    constant BoundsReducePushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const uint2 tile = VertexBoundsTile(bindless,pc,group_id);
    const BoundsEntry entry = scene.BoundsEntries(pc.BoundsEntrySlot)[tile.x];
    DrawData draw = scene.BoundsDraw(entry);
    const uint i = tile.y*256u+local_id;
    float3 lo=AabbEmptyMin, hi=AabbEmptyMax;
    if (pc.Level || MaskBit(BindlessBuffer(uint,bindless,entry.VertexLiveSlot),scene.VertexAddress(draw,i))) {
        float3 pos;
        float3 morph_normal_delta = 0.f;
        const auto deform = [&](DrawData data,float3 point) {
            return DeformPoint<true>(scene,data,point,i,morph_normal_delta);
        };
        if (pc.Displacement) {
            device const auto *points = reinterpret_cast<device const packed_float3 *>(BindlessBuffer(uint,bindless,pc.TileMapSlot)+pc.Displacement);
            pos = float3(points[group_id*MeshElementBlockSize+local_id]);
        } else if (entry.Surface == InvalidOffset) {
            pos = deform(draw, float3(scene.Vertices(draw.VertexSlot)[scene.VertexAddress(draw,i)].Position));
        } else {
            device uint *words = BindlessBufferMutable(uint,bindless,pc.TileMapSlot);
            device const SurfacePose &pose = reinterpret_cast<device const SurfacePose *>(words+pc.BoundsSlot)[entry.Surface];
            if (pc.Level > pose.Steps) return;
            const uint stage = pose.Steps-pc.Level;
            device packed_float3 *points = reinterpret_cast<device packed_float3 *>(words+pose.Scratch);
            if (stage == 0u) {
                if (i >= pose.Control.Span) return;
                draw.Morph = pose.Control.Morph;
                draw.Skin = pose.Control.Skin;
                pos = deform(draw,float3(scene.Vertices(pose.Control.Positions.Slot)[pose.Control.Positions.Offset+i].Position));
            } else {
                const SurfaceWeights weights{BindlessBuffer(uint,bindless,pose.Control.Positions.Slot)+pose.Headers[stage-1u],pose.Spans[stage-1u]};
                if (pc.Level && (i >= weights.Span || !weights.Live(i))) return;
                pos = weights.Evaluate(i,[&](uint v) { return points[((stage-1u)&1u)*pose.Stride + v]; });
            }
            if (pc.Level) points[(stage&1u)*pose.Stride+i] = packed_float3(pos);
        }
        if (pc.Level) return;
        BindlessBufferMutable(packed_float3,bindless,view.PosedPositionSlot)[draw.FirstPosition+i]=packed_float3(pos);
        if (pc.PositionsOnly) return;
        if (draw.MorphShadingAuthored != 0u)
            BindlessBufferMutable(packed_float3,bindless,view.PosedNormalSlot)[draw.FirstMorphNormal+i]=packed_float3(morph_normal_delta);
        lo=pos; hi=pos;
    }
    if (pc.Level || pc.PositionsOnly) return;
    FoldSharedAabb(shared_min,shared_max,BoundsFoldLanes,local_id,lo,hi);
    if (local_id == 0u) {
        BindlessBufferMutable(AABB,bindless,view.PosedBoundsSlot)[entry.FirstBounds+tile.y]={packed_float3(shared_min[0]),packed_float3(shared_max[0])};
    }
}
