#pragma once
#include "MeshTopologyContext.metal"

// Stop dissolution at enabled sharpness, material and UV boundaries.
inline bool TopoLimitedDelimiter(TopoContext ctx,device const MeshTopologyJob &job,uint h,uint opposite) {
    if ((job.Flags&TopologyFlagDelimitSharp) && LayerBit(ctx.B,job.SrcLayers.SharpEdges,ctx.SrcEdgeDomain(job).Handle(ctx.SrcEdge(job,h)))) return true;
    // Primitive indices are the mesh's material slots, including distinct slots that currently reference the same material.
    if ((job.Flags&TopologyFlagDelimitMaterial) &&
        ctx.SrcElementPrimitive(job,ctx.SrcFaceOf(job,h))!=ctx.SrcElementPrimitive(job,ctx.SrcFaceOf(job,opposite))) return true;
    if (job.Flags&TopologyFlagDelimitUV) {
        const uint previous=ctx.SrcPrev(job,h),other_previous=ctx.SrcPrev(job,opposite);
        const uint2 uvs=TopoAttributeRun(job,AttributeDomain::Corner);
        for (uint i=uvs.x;i<uvs.y;++i) {
            const TopologyAttribute uv=TopoAttribute(ctx,job,i);
            const auto value=[&](uint corner) { return as_type<float4>(TopoReadAttribute(ctx,uv,corner)).xy; };
            if (any(value(h)!=value(other_previous)) || any(value(previous)!=value(opposite))) return true;
        }
    }
    return false;
}
