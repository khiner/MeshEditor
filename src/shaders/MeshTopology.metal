#pragma once
#include "MeshTopologyLines.metal"
#include "MeshTopologyLimited.metal"
#include "MeshTopologyWireframe.metal"
#include "MeshTopologyConcave.metal"
#include "MeshTopologyWeld.metal"
#include "MeshTopologyBoolean.metal"
#include "MeshTopologyBezier.metal"
#include "MeshTopologyLevelSet.metal"
#include "ScreenSpace.metal"
#include "SimplifyQuadric.metal"
#include "gpu/Simplify.h"

// Return vertex, face and corner counts and write the number of provenance pairs to provenance.
inline uint3 TopoFaceOutputs(TopoContext ctx, device const MeshTopologyJob &job, uint f, thread uint &provenance) {
    provenance = 0u;
    if (TopologyIsMerge(job.Op)) return TopoWeldCounts(ctx,job,f);
    const uint2 range = ctx.SrcFaceRange(job, f);
    const uint n = range.y - range.x;
    const bool selected = ctx.SrcSelectedFace(job, f);
    switch (TopologyBaseOp(job.Op)) {
        case MeshTopologyOp::ReplaceFaces: {
            const auto list=ctx.Lists(job);
            const auto record=list+list[2u+list[0]+f];
            uint cursor=2u,corners=0u;
            for (uint i=0u;i<record[1];++i) { const uint n=record[cursor++]; corners+=n; cursor+=2u*n; }
            return uint3(0u,record[1],corners);
        }
        case MeshTopologyOp::Wireframe: return TopoWireFaceCounts(ctx, job, f);
        case MeshTopologyOp::SplitNonplanarFaces: return TopoNonplanarCount(ctx, job, f);
        case MeshTopologyOp::Triangulate:
            return selected && n > 3u ? uint3(0u, n - 2u, 3u * (n - 2u)) : uint3(0u, 1u, n);
        case MeshTopologyOp::TrisToQuads: {
            const uint partner = ctx.FaceLabels(job)[f];
            if (partner == InvalidOffset) return uint3(0u, 1u, n);
            return partner > f ? uint3(0u, 1u, 4u) : uint3(0u);
        }
        case MeshTopologyOp::Poke:
            return selected ? uint3(1u, n, 3u * n) : uint3(0u, 1u, n);
        case MeshTopologyOp::SplitConcaveFaces:
        case MeshTopologyOp::FlipNormals:
        case MeshTopologyOp::EdgeSplit:
        case MeshTopologyOp::AddPrimitives:
            return uint3(0u, 1u, n);
        case MeshTopologyOp::ExtrudeRegion:
            if (job.Op==MeshTopologyOp::ExtrudeRegion && selected) {
                const uint faces=uint(!ctx.DelOrig(job))+(TopoRegionHasSides(ctx,job) ? 1u : job.Steps);
                return uint3(0u,faces,n*faces);
            }
        case MeshTopologyOp::DuplicateGeometry:
            return selected && TopoRegionDuplicates(ctx, job) ? uint3(0u, 1u + job.Steps, n * (1u + job.Steps)) : uint3(0u, 1u, n);
        case MeshTopologyOp::ExtrudeFacesIndividual:
            return selected ? uint3(n, 1u + n, 5u * n) : uint3(0u, 1u, n);
        case MeshTopologyOp::Subdivide: {
            SubdivideEmitter emitter{ctx, job, f, false, 0u, 0u, 0u, 0u, 0u};
            const uint interior = TopoSubdivideFace(ctx, job, f, emitter);
            provenance = emitter.Pair;
            return uint3(interior, emitter.Faces, emitter.Corners);
        }
        case MeshTopologyOp::ConnectVertices:
        case MeshTopologyOp::RotateEdges: {
            const bool own_loop = job.Op == MeshTopologyOp::ConnectVertices || TopoDissolveOwnLoop(ctx, job, f);
            if (!own_loop && ctx.FaceLabels(job)[f] != f) return uint3(0u);
            const uint2 output = TopoConnectOutputs(TopoMeasureConnect(ctx, job, f, own_loop));
            return uint3(0u, output.x, output.y);
        }
        case MeshTopologyOp::BevelEdges:
        case MeshTopologyOp::BevelVertices: {
            uint corners = 0u;
            for (uint h = range.x; h < range.y; ++h) corners += TopoBevelCornerPoints(ctx, job, h).Count;
            return corners >= 3u ? uint3(0u, 1u, corners) : uint3(0u);
        }
        case MeshTopologyOp::DissolveVertices:
        case MeshTopologyOp::DissolveEdges:
        case MeshTopologyOp::DissolveFaces:
        case MeshTopologyOp::DissolveLimited: {
            if (TopoDissolveOwnLoop(ctx, job, f)) {
                const uint length = TopoMappedLoopLength(ctx, job, f);
                return length >= 3u ? uint3(0u, 1u, length) : uint3(0u);
            }
            const uint length = ctx.FaceLabels(job)[f] == f ? ctx.WalkLength(job)[f] : 0u;
            return length >= 3u ? uint3(0u, 1u, length) : uint3(0u);
        }
        default: {
            // Discard loops below three corners after marking final merge targets.
            if (ctx.FlagFaces(job)[f] == 0u) return uint3(0u);
            const uint length = TopoMappedLoopLength(ctx, job, f);
            return length >= 3u ? uint3(0u, 1u, length) : uint3(0u);
        }
    }
}

// Derive compact edge and face selection from vertices in vertex mode.
kernel void TopologySelection(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(i);
    device uint *selected=ctx.Scratch()+job.SelectionOffset;
    const auto contains=[&](ElementWork work, uint h) { return WorkRank(bindless,work,h)!=InvalidOffset; };
    if (pc.PassParameter==0u) {
        if (i<job.SrcVertexCount) selected[i]=contains(job.VertexSelection,ctx.SrcVertexDomain(job).Handle(i));
    } else if (pc.PassParameter==1u) {
        const auto h=ctx.SrcHalfedgeDomain(job).Handle(i);
        if (h==InvalidOffset || !ctx.SrcEdgeFirst(job,h)) return;
        const auto e=ctx.SrcEdge(job,h);
        if (job.SelectionElement!=Element::Vertex) selected[job.SrcVertexCount+e]=contains(job.EdgeSelection,ctx.SrcEdgeDomain(job).Handle(e));
        else {
            const auto corners=ctx.SrcCorners(job);
            selected[job.SrcVertexCount+e]=selected[corners[h]] && selected[ctx.SrcFrom(job, h)];
        }
    } else if (i<job.SrcFaceCount) {
        uint value=0u;
        if (job.SelectionElement!=Element::Vertex) value=contains(job.FaceSelection,ctx.SrcFaceDomain(job).Handle(i));
        else {
            value=1u;
            const auto range=ctx.SrcFaceRange(job,i); const auto corners=ctx.SrcCorners(job);
            for (uint h=range.x;h<range.y;++h) value &= selected[corners[h]];
        }
        selected[job.SrcVertexCount+job.SrcHalfedgeCount+i]=value;
    }
}

kernel void TopologyZero(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(v);
    if (v >= job.SrcVertexCount) return;
    uint flags = job.Op == MeshTopologyOp::DissolveVertices && !(job.Flags & TopologyFlagListSelects) && ctx.SrcSelectedVertex(job, v) ? TopoDissolvable : 0u;
    if (job.Op==MeshTopologyOp::DeleteEdges && job.SelectionElement==Element::Vertex && ctx.SrcSelectedVertex(job,v)) flags |= TopoTagged;
    if (job.Op==MeshTopologyOp::DeleteLoose) flags |= TopoTagged;
    if ((TopologyCopiesSelection(job.Op) || job.Op==MeshTopologyOp::ExtrudeRegion) && ctx.SrcSelectedVertex(job,v)) flags |= TopoInRegion;
    ctx.FlagVertices(job)[v] = flags;
    ctx.VertexTargets(job)[v] = job.Op == MeshTopologyOp::MergeAtTarget && ctx.SrcSelectedVertex(job, v) ? job.TargetVertex : v;
    if (job.Op==MeshTopologyOp::Decimate) *ctx.Inward(job,v,0u)=packed_float3(ctx.SrcPosition(job,v));
    if (TopologyIsDissolve(job.Op)) {
        const auto src=ctx.Src(job);
        uint total=0u;
        for (const auto item:src.Fan(ctx.SrcVertexDomain(job).Handle(v))) {
            if (item.y==InvalidOffset) ++total;
            else {
                flags|=TopoSurfaceVertex;
                total+=uint(src.EdgeFirst(item.x))+uint(src.EdgeFirst(src.Next(item.x,item.y)));
            }
        }
        ctx.FlagVertices(job)[v]=flags;
        ctx.VertexEdgeTotal(job)[v] = total;
        ctx.VertexEdgeDissolved(job)[v] = 0u;
    }
    if (v == 0u) ctx.State(job)[0] = 0u;
}

inline void TopoMarkDissolvedEdge(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    const auto corners = ctx.SrcCorners(job);
    const uint to = corners[h], from = ctx.SrcFrom(job, h);
    const uint opposite = ctx.SrcOpposite(job, h);
    const bool wire=ctx.Src(job).HalfedgeFace(h)==InvalidOffset;
    const bool wire_removed=wire && job.Op==MeshTopologyOp::DissolveVertices &&
        ((ctx.SrcSelectedVertex(job,to) && (ctx.FlagVertices(job)[to]&TopoSurfaceVertex)) ||
         (ctx.SrcSelectedVertex(job,from) && (ctx.FlagVertices(job)[from]&TopoSurfaceVertex)));
    bool dissolved = !wire && opposite != InvalidOffset;
    if (dissolved) {
        switch (job.Op) {
            case MeshTopologyOp::DissolveVertices: dissolved = ctx.SrcSelectedVertex(job, to) || ctx.SrcSelectedVertex(job, from); break;
            case MeshTopologyOp::DissolveEdges:
            case MeshTopologyOp::RotateEdges: dissolved = ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, h)); break;
            case MeshTopologyOp::DissolveLimited: {
                const uint f = ctx.SrcFaceOf(job, h), g = ctx.SrcFaceOf(job, opposite);
                dissolved = job.Param0>0.f && ctx.SrcSelectedEdge(job,ctx.SrcEdge(job,h)) &&
                    (!(job.Flags&TopologyFlagFaceSelection) || (ctx.SrcSelectedFace(job,f) && ctx.SrcSelectedFace(job,g))) &&
                    !TopoLimitedDelimiter(ctx,job,h,opposite) &&
                    dot(normalize(float3(ctx.SrcFaceNormals(job)[f])),normalize(float3(ctx.SrcFaceNormals(job)[g])))>cos(job.Param0);
                break;
            }
            default: dissolved = ctx.SrcSelectedFace(job, ctx.SrcFaceOf(job, h)) && ctx.SrcSelectedFace(job, ctx.SrcFaceOf(job, opposite)); break;
        }
    }
    if (dissolved) ctx.FlagHalfedges(job)[h] |= TopoDissolved;
    if (wire_removed) ctx.FlagHalfedges(job)[h] |= TopoWireRemoved;
    if (!ctx.SrcEdgeFirst(job, h)) return;
    if (!dissolved && !wire_removed) return;
    device atomic_uint *removed = AtomicWord(ctx.VertexEdgeDissolved(job));
    atomic_fetch_add_explicit(&removed[to], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&removed[from], 1u, memory_order_relaxed);
    if (!dissolved || job.Op != MeshTopologyOp::DissolveEdges || (job.Flags & TopologyFlagKeepVertices)) return;
    device atomic_uint *flags = AtomicWord(ctx.FlagVertices(job));
    atomic_fetch_or_explicit(&flags[to], TopoDissolvable, memory_order_relaxed);
    atomic_fetch_or_explicit(&flags[from], TopoDissolvable, memory_order_relaxed);
}

kernel void TopologyMarkHalfedges(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(hi);
    if (job.Op == MeshTopologyOp::BevelEdges && hi < job.SrcEdgeCount) ctx.EdgeParams(job)[hi] = TopoEdgeTwoFaced(ctx, job, ctx.SrcEdgeHalfedge(job, hi)) ? 1u : 0u;
    const uint h = ctx.SrcHalfedgeDomain(job).Handle(hi);
    if (h == InvalidOffset) return;
    // Map edges by endpoints until wire scatter except for deletion and copy counts that use the map for classification.
    if (TopologyMapsWireEdges(job.Op) && !TopologyIsDelete(job.Op) && !TopologyCopiesSelection(job.Op) && hi<job.SrcEdgeCount) ctx.WireEdgeMap(job)[hi]=0u;
    if (job.Op==MeshTopologyOp::ExtrudeRegion && hi<job.SrcEdgeCount) {
        ctx.EdgeParams(job)[2u*hi]=0u;
        ctx.EdgeParams(job)[2u*hi+1u]=InvalidOffset;
    } else if (TopologyClassifiesEdges(job.Op) && hi<job.SrcEdgeCount)
        ctx.EdgeParams(job)[hi]=TopoEdgeDeleted(ctx,job,ctx.SrcEdgeHalfedge(job,hi)) ? 0u : InvalidOffset;
    device atomic_uint *flags = AtomicWord(ctx.FlagVertices(job));
    const auto corners = ctx.SrcCorners(job);
    const uint to = corners[h], from = ctx.SrcFrom(job, h);
    const auto mark_ends = [&](uint bits) {
        atomic_fetch_or_explicit(&flags[to], bits, memory_order_relaxed);
        atomic_fetch_or_explicit(&flags[from], bits, memory_order_relaxed);
    };
    uint halfedge_flags = 0u;
    switch (TopologyBaseOp(job.Op)) {
        case MeshTopologyOp::KeepSelectedFaces:
            if (ctx.Src(job).HalfedgeFace(h)==InvalidOffset && ctx.SrcSelectedEdge(job,ctx.SrcEdge(job,h))) mark_ends(TopoKept);
            break;
        case MeshTopologyOp::SplitGeometry:
        case MeshTopologyOp::DuplicateGeometry:
            if (TopologyCopiesSelection(job.Op) && ctx.SrcSelectedEdge(job,ctx.SrcEdge(job,h))) mark_ends(TopoInRegion);
            else if (job.Op==MeshTopologyOp::Solidify && ctx.SrcSelectedFace(job,ctx.SrcFaceOf(job,h)) && !ctx.SrcSelectedFace(job,ctx.SrcFaceOf(job,ctx.SrcOpposite(job,h)))) halfedge_flags=TopoSide;
            break;
        case MeshTopologyOp::DeleteEdges:
            if (ctx.SrcEdgeFirst(job, h) && ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, h))) mark_ends(TopoTagged);
            break;
        case MeshTopologyOp::RotateEdges:
            if (ctx.SrcOpposite(job, h) != InvalidOffset && ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, h))) ctx.Scratch()[job.SelectionOffset + corners[ctx.SrcNext(job, h)]] = 1u;
            break;
        case MeshTopologyOp::ExtrudeRegion: {
            if (job.Op==MeshTopologyOp::ExtrudeRegion) {
                if (ctx.SrcSelectedEdge(job,ctx.SrcEdge(job,h))) mark_ends(TopoInRegion|TopoRegionEdge);
                break;
            }
            if (!ctx.SrcSelectedFace(job, ctx.SrcFaceOf(job, h))) break;
            const uint opposite = ctx.SrcOpposite(job, h);
            const bool neighbor_selected = opposite != InvalidOffset && ctx.SrcSelectedFace(job, ctx.SrcFaceOf(job, opposite));
            if (neighbor_selected) break;
            halfedge_flags = TopoSide;
            if (opposite == InvalidOffset) {
                mark_ends(TopoOnBoundary);
            } else {
                mark_ends(TopoNeedsCopy);
                atomic_fetch_or_explicit(AtomicWord(ctx.State(job)), TopoDelOrig, memory_order_relaxed);
            }
            break;
        }
        case MeshTopologyOp::ExtrudeEdges:
            if (ctx.SrcEdgeFirst(job, h) && ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, h))) {
                halfedge_flags = TopoSide | TopoSideFlip;
                mark_ends(TopoNeedsCopy);
            }
            break;
        default:
            break;
    }
    ctx.FlagHalfedges(job)[h] = halfedge_flags;
    if (TopologyIsDissolve(job.Op) && TopoLineJoins(job) && job.SrcFaceCount) ctx.DissolvePrevious(job)[h]=InvalidOffset;
    if (job.Op == MeshTopologyOp::Wireframe && hi < job.SrcEdgeCount) {
        TopoWireEdges(ctx, job)[2u * hi] = 0u;
        TopoWireEdges(ctx, job)[2u * hi + 1u] = InvalidOffset;
    }
    if (TopologyIsDissolve(job.Op)) TopoMarkDissolvedEdge(ctx, job, h);
    else if (job.Op == MeshTopologyOp::EdgeSplit) {
        if (ctx.SrcEdgeFirst(job,h) && ctx.SrcSelectedEdge(job,ctx.SrcEdge(job,h))) mark_ends(TopoTagged);
        ctx.HalfedgeAux(job)[h] = TopoSectorRep(ctx, job, h);
    }
    else if (job.Op == MeshTopologyOp::Subdivide && (job.Flags & (TopologyFlagScreenCuts | TopologyFlagListJunctions)) && hi < job.SrcEdgeCount) ctx.EdgeParams(job)[hi] = InvalidOffset;
    else if (job.Op == MeshTopologyOp::Subdivide && (job.Flags & TopologyFlagListCounts) && hi < job.SrcEdgeCount) ctx.EdgeParams(job)[hi] = 0u;
}

kernel void TopologyMarkFaces(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(f);
    if (f >= job.SrcFaceCount) return;
    if (pc.PassParameter!=0u) {
        if (pc.PassParameter==4u) {
            if (TopologyIsDissolve(job.Op) && TopoLineJoins(job)) TopoDissolveBoundary(ctx,job,f);
            else if (TopologyIsMerge(job.Op)) TopoWeldSurfaceEdges(ctx,job,f);
        } else if (TopologyIsMerge(job.Op)) {
            if (pc.PassParameter==1u) { TopoPlanWeld(ctx,job,f); TopoWeldKeys(ctx,job,f); }
            else if (pc.PassParameter==2u) TopoWeldInsert(ctx,job,f);
            else TopoWeldDeduplicate(ctx,job,f);
        }
        return;
    }
    const bool deleted = TopoFaceDeleted(ctx, job, f);
    ctx.FlagFaces(job)[f] = deleted ? 0u : 1u;
    if (TopologyIsDissolve(job.Op)) {
        ctx.FaceLabels(job)[f] = f;
        ctx.RegionBoundary(job)[f] = 0u;
        ctx.RegionStart(job)[f] = InvalidOffset;
        ctx.WalkLength(job)[f] = 0u;
    }
    if (job.Op == MeshTopologyOp::TrisToQuads) {
        ctx.FaceLabels(job)[f] = InvalidOffset;
        ctx.WalkLength(job)[f] = InvalidOffset;
    }
    const uint2 range = ctx.SrcFaceRange(job, f);
    device atomic_uint *flags = AtomicWord(ctx.FlagVertices(job));
    const auto corners = ctx.SrcCorners(job);
    // Limit bevel regions to beveled vertices regardless of selected faces.
    const uint mark = (deleted ? TopoTagged : TopoKept) | (!TopologyIsBevel(job.Op) && ctx.SrcSelectedFace(job, f) ? TopoInRegion : 0u);
    for (uint h = range.x; h < range.y; ++h) atomic_fetch_or_explicit(&flags[corners[h]], mark, memory_order_relaxed);
    if (job.Op == MeshTopologyOp::Wireframe && ctx.SrcSelectedFace(job, f)) {
        for (uint h = range.x; h < range.y; ++h) {
            device atomic_uint *edge = AtomicWord(TopoWireEdges(ctx, job)) + 2u * ctx.SrcEdge(job, h);
            atomic_fetch_add_explicit(edge, 1u, memory_order_relaxed);
            atomic_store_explicit(edge + 1u, h, memory_order_relaxed);
        }
    }
    if (TopologyIsBevel(job.Op)) {
        for (uint h = range.x; h < range.y; ++h) {
            if (TopoVertexBeveled(ctx, job, corners[h])) atomic_fetch_or_explicit(&flags[corners[h]], TopoInRegion, memory_order_relaxed);
        }
    }
}

// Each affected vertex visits its complete fan once, including faces outside the edit core.
kernel void TopologyMarkRetainedEdges(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(v);
    if (!TopologyClassifiesEdges(job.Op) || v>=job.SrcVertexCount) return;
    const auto src=ctx.Src(job);
    bool kept=false;
    for (const auto item:src.Fan(ctx.SrcVertexDomain(job).Handle(v))) {
        const uint f=ctx.SrcFaceDomain(job).Index(item.y);
        const bool surface=item.y!=InvalidOffset && (f==InvalidOffset || ctx.FlagFaces(job)[f]);
        const uint2 corners={item.x,item.y==InvalidOffset ? item.x : src.Next(item.x,item.y)};
        for (uint k=0u;k<(item.y==InvalidOffset ? 1u : 2u);++k) {
            const auto e=ctx.SrcEdge(job,corners[k]);
            if (job.Op==MeshTopologyOp::ExtrudeRegion) {
                if (e==InvalidOffset || item.y==InvalidOffset ||
                    v!=min(ctx.SrcCorners(job)[corners[k]],ctx.SrcCorners(job)[src.Previous(corners[k])])) continue;
                if (ctx.SrcSelectedFace(job,f)) {
                    atomic_fetch_add_explicit(AtomicWord(ctx.EdgeParams(job))+2u*e,1u,memory_order_relaxed);
                    atomic_fetch_min_explicit(AtomicWord(ctx.EdgeParams(job))+2u*e+1u,corners[k],memory_order_relaxed);
                } else {
                    atomic_fetch_or_explicit(AtomicWord(ctx.EdgeParams(job))+2u*e,TopoRegionUnselected,memory_order_relaxed);
                    if (ctx.SrcSelectedEdge(job,e)) atomic_fetch_or_explicit(AtomicWord(ctx.State(job)),TopoDelOrig,memory_order_relaxed);
                }
                continue;
            }
            if (TopologyCopiesSelection(job.Op)) {
                const bool selected_face=ctx.SrcSelectedFace(job,f);
                if (e!=InvalidOffset && selected_face) atomic_store_explicit(AtomicWord(ctx.EdgeParams(job))+e,0u,memory_order_relaxed);
                kept |= item.y!=InvalidOffset ? !selected_face : !ctx.SrcSelectedEdge(job,e);
                continue;
            }
            if (TopoEdgeDeleted(ctx,job,corners[k])) continue;
            kept |= job.Op!=MeshTopologyOp::DeleteFaces || item.y==InvalidOffset || surface;
            if (surface && e!=InvalidOffset) atomic_store_explicit(AtomicWord(ctx.EdgeParams(job))+e,0u,memory_order_relaxed);
        }
    }
    if (kept) {
        const uint flags=job.Op==MeshTopologyOp::SplitGeometry && (ctx.FlagVertices(job)[v]&TopoInRegion) ? TopoNeedsCopy : TopoKept;
        atomic_fetch_or_explicit(AtomicWord(ctx.FlagVertices(job))+v,flags,memory_order_relaxed);
    }
}

// Propagate lower face labels across dissolved edges and lower vertex targets across collapsed edges.
kernel void TopologyLink(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(hi);
    const uint h = ctx.SrcHalfedgeDomain(job).Handle(hi);
    const bool dissolve = TopologyIsDissolve(job.Op), degenerate = job.Op == MeshTopologyOp::DissolveDegenerate;
    if (h == InvalidOffset || !(dissolve || degenerate || job.Op == MeshTopologyOp::MergeCollapse)) return;
    if (dissolve ? !TopoEdgeDissolved(ctx, job, h) : !ctx.SrcEdgeFirst(job, h)) return;
    const auto corners = ctx.SrcCorners(job);
    const uint a = dissolve ? ctx.SrcFaceOf(job, h) : ctx.SrcFrom(job, h);
    const uint b = dissolve ? ctx.SrcFaceOf(job, ctx.SrcOpposite(job, h)) : corners[h];
    if (!dissolve && (!ctx.SrcSelectedVertex(job, a) || !ctx.SrcSelectedVertex(job, b))) return;
    // Join endpoints of short edges to merge each connected set of coincident vertices.
    if (degenerate && distance(ctx.SrcPosition(job, a), ctx.SrcPosition(job, b)) >= job.Param0) return;
    device uint *labels = dissolve ? ctx.FaceLabels(job) : ctx.VertexTargets(job);
    device atomic_uint *atomic_labels = AtomicWord(labels);
    const uint m = min(labels[a], labels[b]);
    const bool changed = atomic_fetch_min_explicit(&atomic_labels[a], m, memory_order_relaxed) > m || atomic_fetch_min_explicit(&atomic_labels[b], m, memory_order_relaxed) > m;
    if (changed) ctx.State(job)[1] = 1u;
}

// Pass 0 jumps dissolve face labels, pass 1 merge vertex targets, and pass 2 limited-dissolve labels.
kernel void TopologyJump(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(i);
    if (pc.PassParameter==2u) {
        if (job.Op==MeshTopologyOp::DissolveLimited && i<job.SrcVertexCount) TopoLimitedJump(ctx,job,i);
        return;
    }
    const bool faces = pc.PassParameter == 0u;
    const bool merge = job.Op == MeshTopologyOp::MergeByDistance || job.Op == MeshTopologyOp::MergeCollapse || job.Op == MeshTopologyOp::DissolveDegenerate;
    if (faces ? !TopologyIsDissolve(job.Op) || i >= job.SrcFaceCount : !merge || i >= job.SrcVertexCount) return;
    device uint *labels = faces ? ctx.FaceLabels(job) : ctx.VertexTargets(job);
    const uint label = labels[i], root = labels[label];
    if (root == label) return;
    labels[i] = root;
    ctx.State(job)[1] = 1u;
}

// Clear job change flags each round and zero indirect dispatch arguments when no labels change.
// The pass parameter packs the job count above the domain count.
kernel void TopologyConverge(
    uint lane [[thread_index_in_threadgroup]],
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant MeshTopologyPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    if (lane != 0u) return;
    const TopoContext ctx{bindless, pc};
    const uint jobs = pc.PassParameter >> 8u, domains = pc.PassParameter & 255u;
    bool changed = false;
    for (uint j = 0u; j < jobs; ++j) {
        device uint *state = ctx.State(ctx.Jobs()[j]);
        changed = changed || state[1] != 0u;
        state[1] = 0u;
    }
    if (changed) return;
    for (uint j=0u;j<jobs;++j) if (ctx.Jobs()[j].Op==MeshTopologyOp::DissolveLimited)
        ctx.State(ctx.Jobs()[j])[0]|=TopoLabelsConverged;
    device uint *arguments = ctx.Scratch();
    for (uint w = 0u; w < 3u * domains; ++w) arguments[w] = 0u;
}

kernel void TopologyDissolveRegions(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(f);
    if (!TopologyIsDissolve(job.Op) || f >= job.SrcFaceCount) return;
    const uint root = ctx.FaceLabels(job)[f];
    const uint2 range = ctx.SrcFaceRange(job, f);
    uint boundary = 0u, first = InvalidOffset;
    for (uint h = range.x; h < range.y; ++h) {
        if (TopoEdgeDissolved(ctx, job, h)) continue;
        // The extra count keeps a pinched region's walk from closing in its boundary count.
        boundary += TopoRegionPinched(ctx, job, root, h) ? 2u : 1u;
        first = min(first, h);
    }
    if (boundary == 0u) return;
    atomic_fetch_add_explicit(&AtomicWord(ctx.RegionBoundary(job))[root], boundary, memory_order_relaxed);
    atomic_fetch_min_explicit(&AtomicWord(ctx.RegionStart(job))[root], first, memory_order_relaxed);
}

// Pass 1 counts again, since the restored edges of one region can keep vertices of its neighbors.
kernel void TopologyDissolveWalk(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(f);
    if (!TopologyIsDissolve(job.Op) || f >= job.SrcFaceCount || ctx.FaceLabels(job)[f] != f) return;
    if (pc.PassParameter == 1u && (!(ctx.State(job)[0] & TopoRegionsRestored) || ctx.WalkLength(job)[f] == 0u)) return;
    ctx.WalkLength(job)[f] = TopoWalkRegion(ctx, job, f, InvalidOffset, InvalidOffset);
}

// Restore edges on failed boundary traversal to preserve original faces.
kernel void TopologyDissolveRevert(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(hi);
    const uint h = ctx.SrcHalfedgeDomain(job).Handle(hi);
    if (!TopologyIsDissolve(job.Op) || h == InvalidOffset || !TopoEdgeDissolved(ctx, job, h)) return;
    if (ctx.WalkLength(job)[ctx.FaceLabels(job)[ctx.SrcFaceOf(job, h)]] != 0u) return;
    ctx.FlagHalfedges(job)[h] &= ~TopoDissolved;
    if (!ctx.SrcEdgeFirst(job, h)) return;
    atomic_fetch_or_explicit(AtomicWord(ctx.State(job)), TopoRegionsRestored, memory_order_relaxed);
    const auto corners = ctx.SrcCorners(job);
    device atomic_uint *removed = AtomicWord(ctx.VertexEdgeDissolved(job));
    atomic_fetch_sub_explicit(&removed[corners[h]], 1u, memory_order_relaxed);
    atomic_fetch_sub_explicit(&removed[ctx.SrcFrom(job, h)], 1u, memory_order_relaxed);
}

kernel void TopologyMergeTable(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(i);
    if (i > job.TableMask) return;
    ctx.Table(job)[i] = InvalidOffset;
}

kernel void TopologyMergeInsert(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(v);
    if (job.Op != MeshTopologyOp::MergeByDistance || v >= job.SrcVertexCount || !ctx.SrcSelectedVertex(job, v)) return;
    device atomic_uint *table = AtomicWord(ctx.Table(job));
    uint slot = TopoCellHash(TopoMergeCell(ctx.SrcPosition(job, v), job.Param0)) & job.TableMask;
    for (uint probe = 0u; probe <= job.TableMask; ++probe) {
        uint empty = InvalidOffset;
        if (atomic_compare_exchange_weak_explicit(&table[slot], &empty, v, memory_order_relaxed, memory_order_relaxed)) return;
        slot = (slot + 1u) & job.TableMask;
    }
}

// Choose the lowest selected vertex within merge distance across neighboring cells.
kernel void TopologyMergeQuery(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(v);
    if (job.Op != MeshTopologyOp::MergeByDistance || v >= job.SrcVertexCount || !ctx.SrcSelectedVertex(job, v)) return;
    const float3 p = ctx.SrcPosition(job, v);
    const float distance_sq = job.Param0 * job.Param0;
    const int3 cell = TopoMergeCell(p, job.Param0);
    device const uint *table = ctx.Table(job);
    uint target = v;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int3 neighbor = cell + int3(dx, dy, dz);
                uint slot = TopoCellHash(neighbor) & job.TableMask;
                for (uint probe = 0u; probe <= job.TableMask; ++probe) {
                    const uint other = table[slot];
                    if (other == InvalidOffset) break;
                    if (other < target && all(TopoMergeCell(ctx.SrcPosition(job, other), job.Param0) == neighbor) && distance_squared(ctx.SrcPosition(job, other), p) <= distance_sq) target = other;
                    slot = (slot + 1u) & job.TableMask;
                }
            }
        }
    }
    ctx.VertexTargets(job)[v] = target;
}

kernel void TopologyLineKeys(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(hi);
    const uint h = ctx.SrcHalfedgeDomain(job).Handle(hi);
    if (h == InvalidOffset || !TopoLineJoins(job)) return;
    const bool face=ctx.Src(job).HalfedgeFace(h)!=InvalidOffset;
    if (!TopoLineSurface(ctx,job,h) && !(TopologyIsDissolve(job.Op) && face) && !ctx.SrcEdgeFirst(job,h)) return;
    const TopoLine line = TopoLineOutput(ctx, job, h);
    if (!line.Kept) return;
    const uint priority=TopoLinePriority(ctx,job,h,line);
    const uint2 key = TopoLineKey(line);
    device atomic_uint *table = AtomicWord(ctx.Table(job));
    uint slot = TopoLineHash(key) & job.TableMask;
    for (uint probe = 0u; probe <= job.TableMask;) {
        uint occupant = InvalidOffset;
        if (atomic_compare_exchange_weak_explicit(&table[slot], &occupant, hi, memory_order_relaxed, memory_order_relaxed)) return;
        if (occupant == InvalidOffset) continue; // Weak CAS may fail spuriously.
        if (all(TopoLineKey(TopoLineOutput(ctx, job, ctx.SrcHalfedgeDomain(job).Handle(occupant))) == key)) {
            const uint other=ctx.SrcHalfedgeDomain(job).Handle(occupant);
            const uint other_priority=TopoLinePriority(ctx,job,other,TopoLineOutput(ctx,job,other));
            if (other_priority<priority || (priority==other_priority && occupant<=hi)) return;
            if (atomic_compare_exchange_weak_explicit(&table[slot],&occupant,hi,memory_order_relaxed,memory_order_relaxed)) return;
            continue;
        }
        slot = (slot + 1u) & job.TableMask;
        ++probe;
    }
}

// A limited dissolve drops vertices left with two edges that nearly continue each other.
kernel void TopologyFinalizeVertices(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(v);
    if (v>=job.SrcVertexCount) return;
    if (pc.PassParameter==1u) {
        if (job.Op==MeshTopologyOp::DissolveLimited) TopoLimitedSimplify(ctx,job,v);
        return;
    }
    if (job.Op==MeshTopologyOp::ExtrudeRegion) {
        uint flags=ctx.FlagVertices(job)[v];
        if (!(flags&TopoInRegion)) return;
        const auto src=ctx.Src(job);
        for (const auto item:src.Fan(ctx.SrcVertexDomain(job).Handle(v))) {
            const uint2 corners={item.x,item.y==InvalidOffset ? item.x : src.Next(item.x,item.y)};
            for (uint k=0u;k<(item.y==InvalidOffset ? 1u : 2u);++k) {
                const uint e=ctx.SrcEdge(job,corners[k]);
                if (!ctx.SrcSelectedEdge(job,e)) { flags|=TopoNeedsCopy; continue; }
                if (ctx.EdgeParams(job)[2u*e]&TopoRegionUnselected) flags|=TopoNeedsCopy;
                if (TopoRegionEdgeFaces(ctx,job,e)<2u) {
                    flags|=TopoOnBoundary|TopoNeedsCopy;
                    atomic_fetch_or_explicit(AtomicWord(ctx.State(job)),TopoRegionSides,memory_order_relaxed);
                }
            }
        }
        if (!(flags&TopoRegionEdge)) flags|=TopoOnBoundary|TopoNeedsCopy;
        ctx.FlagVertices(job)[v]=flags;
        return;
    }
    if (job.Op==MeshTopologyOp::DissolveLimited) TopoLimitedPrepare(ctx,job,v);
}

kernel void TopologyListFill(TOPOLOGY_ARGS) {
    TOPOLOGY_CONTEXT;
    if (pc.PassParameter==1u && job.Op!=MeshTopologyOp::DissolveVertices) return;
    const uint i = tile.y * ScanTileSize + lane;
    if (job.Flags & TopologyFlagScreenCuts) {
        if (i >= job.SrcEdgeCount) return;
        const auto corners = ctx.SrcCorners(job);
        const uint h = ctx.SrcEdgeHalfedge(job, i);
        const float t = KnifeEdgeParameter(job.ScreenTransform.Unpack(), float2(job.Extent), ctx.SrcPosition(job, ctx.SrcFrom(job, h)), ctx.SrcPosition(job, corners[h]), float2(job.KnifeStart), float2(job.KnifeEnd));
        if (t < 0.f) return;
        ctx.EdgeParams(job)[i] = as_type<uint>(t);
        return;
    }
    if (job.ListOffset == InvalidOffset) return;
    device const uint *list = ctx.Lists(job);
    if (i >= list[0]) return;
    if ((job.Flags & TopologyFlagListSelects) || job.Op == MeshTopologyOp::ReplaceFaces) {
        const uint element = list[1u + i];
        if (element < job.SrcVertexCount) {
            atomic_fetch_or_explicit(&AtomicWord(ctx.FlagVertices(job))[element], TopoListed | (job.Op == MeshTopologyOp::DissolveVertices ? TopoDissolvable : 0u), memory_order_relaxed);
        }
        return;
    }
    if (!(job.Flags & TopologyFlagEdgeLists) || job.Op != MeshTopologyOp::Subdivide) return;
    const uint edge = list[1u + 2u * i];
    if (edge < job.SrcEdgeCount) ctx.EdgeParams(job)[edge] = list[2u + 2u * i];
}

// Prefer the cheapest unmatched neighbor and break ties by halfedge.
kernel void TopologyJoinBest(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(f);
    if (job.Op != MeshTopologyOp::TrisToQuads || f >= job.SrcFaceCount) return;
    device uint *best = ctx.WalkLength(job);
    best[f] = InvalidOffset;
    const uint2 range = ctx.SrcFaceRange(job, f);
    if (range.y - range.x != 3u || !ctx.SrcSelectedFace(job, f) || ctx.FaceLabels(job)[f] != InvalidOffset) return;
    float best_cost = 3.4e38f;
    for (uint h = range.x; h < range.y; ++h) {
        const uint opposite = ctx.SrcOpposite(job, h);
        const uint neighbor = ctx.SrcFaceOf(job, opposite);
        if (neighbor == InvalidOffset || ctx.FaceLabels(job)[neighbor] != InvalidOffset) continue;
        const float cost = TopoJoinCost(ctx, job, h);
        if (cost >= 0.f && cost < best_cost) {
            best_cost = cost;
            best[f] = h;
        }
    }
}

// Two triangles that recorded each other join, and their other neighbors record again next round.
kernel void TopologyJoinMatch(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(f);
    if (job.Op != MeshTopologyOp::TrisToQuads || f >= job.SrcFaceCount) return;
    const uint h = ctx.WalkLength(job)[f];
    if (h == InvalidOffset) return;
    const uint opposite = ctx.SrcOpposite(job, h);
    const uint g = ctx.SrcFaceOf(job, opposite);
    if (g == InvalidOffset || ctx.WalkLength(job)[g] != opposite) return;
    ctx.FaceLabels(job)[f] = g;
    ctx.RegionStart(job)[f] = h;
    ctx.State(job)[1] = 1u;
}

kernel void TopologyZeroVertices(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(d);
    if (!TopologyDisplaces(job.Op, job.Flags) || job.Op==MeshTopologyOp::Decimate || d >= job.DstVertexCount) return;
    *ctx.Inward(job, d, 0u) = packed_float3(0.f);
    *ctx.Inward(job, d, 1u) = packed_float3(0.f);
}

// Collapse the higher endpoint onto the lower and combine quadrics at the elected position.
kernel void TopologySimplifyTargets(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(v);
    if (job.Op != MeshTopologyOp::Decimate || v >= job.SrcVertexCount) return;
    device uint *words = BindlessBufferMutable(uint, bindless, job.Simplify.Slot);
    device const SimplifyJob &record = *reinterpret_cast<device const SimplifyJob *>(words + job.Simplify.Offset);
    const auto src = ctx.Src(job);
    const uint handle = ctx.SrcVertexDomain(job).Handle(v);
    src.ForEachIncidentEdge(handle, [&](uint e) {
        if (!words[record.Winners + e]) return;
        const uint2 ends = src.EdgeEnds(e);
        const uint a = min(ends.x, ends.y), b = max(ends.x, ends.y);
        ctx.FlagVertices(job)[v] |= TopoListed;
        if (handle == b) {
            ctx.VertexTargets(job)[v] = ctx.SrcVertexDomain(job).Index(a);
            return;
        }
        device const float *floats = reinterpret_cast<device const float *>(words);
        *ctx.Inward(job, v, 0u) = packed_float3(floats[record.Positions + 3u * e], floats[record.Positions + 3u * e + 1u], floats[record.Positions + 3u * e + 2u]);
        device float *quadric = reinterpret_cast<device float *>(words + record.Quadrics) + SimplifyQuadricWords * a;
        SimplifyQuadric q = SimplifyQuadric::Load(quadric);
        q.Add(SimplifyQuadric::Load(reinterpret_cast<device const float *>(words + record.Quadrics) + SimplifyQuadricWords * b));
        q.Store(quadric);
    });
}

kernel void TopologyCountVertices(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(v);
    if (v >= job.SrcVertexCount) return;
    const uint entry = ctx.VertexEntry(v);
    if (job.Op == MeshTopologyOp::LevelSet) {
        ctx.WriteCounts(job, entry, TopoLevelSetOutputs(ctx, job, v));
        return;
    }
    uint own = job.Op == MeshTopologyOp::EdgeSplit ? TopoSectorCount(ctx, job, v) : (TopoVertexKept(ctx, job, v) ? 1u : 0u);
    if (job.Op == MeshTopologyOp::Wireframe && (job.Flags & TopologyFlagWireBoundary) && (ctx.FlagVertices(job)[v] & TopoInRegion)) {
        uint2 edges;
        if (TopoWireBoundaryEdges(ctx, job, v, edges)) ctx.FlagVertices(job)[v] |= TopoOnBoundary;
    }
    uint faces = 0u, corners = 0u;
    if (TopologyIsBevel(job.Op) && (ctx.FlagVertices(job)[v] & TopoInRegion)) {
        // The ring's boundary corners index halfedge outputs, and its interior profile rings count under this vertex entry.
        corners = TopoBevelRing(ctx, job, v, [](uint2, uint, uint) {}).Length;
        if (corners >= 3u) {
            const uint rings = job.Op == MeshTopologyOp::BevelVertices ? TopoBevelSegments(job) - 1u : 0u;
            own = rings * corners;
            faces = 1u + rings * corners;
            corners *= 1u + 4u * rings;
        } else corners = 0u;
    }
    uint copies = TopoVertexCopies(ctx, job, v);
    // Copy an inset rim vertex once per region part meeting there.
    if (job.Op == MeshTopologyOp::InsetRegion && copies) {
        const uint parts = TopoRimEntries(ctx, job, v);
        if (parts > 1u) {
            ctx.FlagVertices(job)[v] |= TopoRegionMeets;
            copies = parts;
        }
    }
    const uint wires=job.Op==MeshTopologyOp::ExtrudeRegion ? (TopoRegionConnectsVertex(ctx,job,v) ? 2u*job.Steps : 0u) :
        (TopoLineCore(job) && !TopologyCopiesSelection(job.Op) && !TopologyExtrudesSides(job.Op) ? 2u*copies : 0u);
    uint provenance = job.Op == MeshTopologyOp::Subdivide && TopoSurface(job) && own ? TopoSubdivideVertexMask(ctx, job, v, [](uint, uint, float) {}) : 0u;
    // Crease attributes become available after the count pass. Reserve the larger of the two masks.
    if (provenance && (job.Flags & TopologyFlagLimit) && (job.Flags & TopologyFlagCreased)) provenance = max(provenance,2u*ctx.SrcFan(job,v).y+2u);
    ctx.WriteCounts(job, entry, uint3(own + copies, faces, corners), wires, provenance);
}

kernel void TopologyCountHalfedges(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(hi);
    const uint h = ctx.SrcHalfedgeDomain(job).Handle(hi);
    if (h == InvalidOffset) return;
    const uint entry = ctx.HalfedgeEntry(job, h);
    const bool side = TopoHalfedgeMakesSide(ctx, job, h);
    if (TopologyCopiesSelection(job.Op)) {
        const uint e=ctx.SrcEdge(job,h);
        const bool own=ctx.Src(job).HalfedgeFace(h)==InvalidOffset && (job.Op!=MeshTopologyOp::SplitGeometry || !ctx.SrcSelectedEdge(job,e));
        const bool copy=ctx.SrcSelectedEdge(job,e) && ctx.EdgeParams(job)[e]==InvalidOffset;
        ctx.WriteCounts(job,entry,uint3(0),ctx.SrcEdgeFirst(job,h) ? 2u*(uint(own)+uint(copy)) : 0u);
        return;
    }
    if (TopologyIsDelete(job.Op)) {
        const bool wire=job.Op!=MeshTopologyOp::DeleteFaces && ctx.SrcEdgeFirst(job,h) && ctx.EdgeParams(job)[ctx.SrcEdge(job,h)]==InvalidOffset;
        ctx.WriteCounts(job,entry,uint3(0),wire ? 2u : 0u);
        return;
    }
    if (job.Op==MeshTopologyOp::AddPrimitives && ctx.Src(job).HalfedgeFace(h)==InvalidOffset) {
        ctx.WriteCounts(job,entry,uint3(0));
        return;
    }
    const bool cut = job.Op == MeshTopologyOp::Subdivide && ctx.SrcEdgeFirst(job, h) && TopoEdgeCut(ctx, job, h);
    const uint added = cut && !TopoJunctions(job) ? TopoEdgeCuts(ctx, job, h) : 0u;
    if (TopologyIsMerge(job.Op) || (TopologyIsDissolve(job.Op) && (TopoLineJoins(job) || ctx.Src(job).HalfedgeFace(h)==InvalidOffset)) || TopoOwnLine(ctx, job, h)) {
        ctx.WriteCounts(job, entry, uint3(added, 0u, 0u), (ctx.SrcEdgeFirst(job,h) || (TopologyIsDissolve(job.Op) && ctx.Src(job).HalfedgeFace(h)!=InvalidOffset)) ? TopoLineCorners(ctx,job,h) : 0u);
        return;
    }
    if (TopologyIsBevel(job.Op)) {
        const BevelHalfedgeOutputs o = TopoBevelOutputs(ctx, job, h);
        const bool strip = ctx.SrcEdgeFirst(job, h) && TopoEdgeBeveled(ctx, job, h);
        const uint segments = strip ? TopoBevelSegments(job) : 0u;
        ctx.WriteCounts(job, entry, uint3(o.Count(), segments, 4u * segments));
        return;
    }
    const uint provenance = !added ? 0u : TopoSurface(job) ? TopoSubdivideEdgeMask(ctx, job, h, [](uint, uint, float) {}) : (job.Flags & TopologyFlagBezier) ? 2u * TopoEdgeCuts(ctx, job, h) : 0u;
    ctx.WriteCounts(job, entry, uint3(added, side ? job.Steps : 0u, side ? 4u * job.Steps : 0u), 0u, provenance);
}

// Flag the source edges of listed primitive `q`.
inline void TopoMarkListedEdges(TopoContext ctx, device const MeshTopologyJob &job, uint q) {
    device const uint *list = ctx.Lists(job);
    device const uint *rows = list + TopologyPrimitiveHeaderWords + list[1];
    if (q >= rows[0]) return;
    const uint cursor = rows[1u + TopologyPrimitiveRowWords * q];
    const auto src = ctx.Src(job);
    const uint n = list[cursor];
    for (uint k = 0u; k < n; ++k) {
        const uint h = list[cursor + 2u * k + 2u];
        if (h != InvalidOffset) atomic_fetch_or_explicit(AtomicWord(&ctx.FlagHalfedges(job)[src.EdgeHalfedge(src.Edge(h))]), TopoListed, memory_order_relaxed);
    }
}
kernel void TopologyCountFaces(TOPOLOGY_ARGS, uint simd_lane [[thread_index_in_simdgroup]], uint simd_width [[threads_per_simdgroup]]) {
    TOPOLOGY_THREAD(f);
    if (job.Op == MeshTopologyOp::SplitConcaveFaces) {
        const bool split = f < job.SrcFaceCount && TopoConcaveSplits(ctx, job, f);
        TopoTriangulateFaces(ctx, job, split, f, simd_lane, simd_width, [&](uint k) { return TopoConcaveTriangles(ctx, job, k); });
        if (split) {
            ctx.WriteCounts(job, ctx.FaceEntry(job, f), TopoConcaveCount(ctx, job, f));
            return;
        }
    }
    if (f > job.SrcFaceCount + 1u) {
        if (job.Op == MeshTopologyOp::AddPrimitives && job.ListOffset != InvalidOffset) TopoMarkListedEdges(ctx, job, f - job.SrcFaceCount - 2u);
        return;
    }
    const uint entry = ctx.FaceEntry(job, f);
    if (f < job.SrcFaceCount) {
        uint provenance = 0u;
        const uint3 outputs = TopoFaceOutputs(ctx, job, f, provenance);
        ctx.WriteCounts(job, entry, outputs, 0u, provenance);
        return;
    }
    // Count appended list elements in one entry followed by a zero terminator.
    uint3 listed = uint3(0u);
    uint wire_corners=0u;
    if (f == job.SrcFaceCount && job.Op == MeshTopologyOp::AddPrimitives && job.ListOffset != InvalidOffset) {
        device const uint *list = ctx.Lists(job);
        device const uint *rows = list + TopologyPrimitiveHeaderWords + list[1];
        const uint primitives = rows[0];
        device const uint *total = rows + 1u + TopologyPrimitiveRowWords * primitives;
        listed = uint3(list[0], total[1], total[2]);
        wire_corners = 2u * (primitives - total[1]);
    }
    ctx.WriteCounts(job, entry, listed, wire_corners);
}

struct TopoScan {
    device uint *Counts;
    uint Entries;
    device uint *Blocks;
    uint BlockCount;
};

inline TopoScan TopoScanOf(TopoContext ctx, device const MeshTopologyJob &job, uint quantity) {
    return {ctx.Counts(job, quantity), job.CountEntries, ctx.Scratch() + job.CountBlockOffset + quantity * job.CountBlockCount, job.CountBlockCount};
}
kernel void TopologyScanBlockSum(TOPOLOGY_ARGS, uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]], threadgroup uint *sums [[threadgroup(0)]]) {
    TOPOLOGY_CONTEXT;
    const TopoScan probe = TopoScanOf(ctx, job, 0u);
    const uint quantity = tile.y / probe.BlockCount, block = tile.y % probe.BlockCount;
    const TopoScan scan = TopoScanOf(ctx, job, quantity);
    ScanBlockSum(scan.Counts, scan.Entries, block, scan.Blocks, lane, simd_lane, simd_group, sums);
}

kernel void TopologyScanBlockPrefix(TOPOLOGY_ARGS, uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]], threadgroup uint *sums [[threadgroup(0)]]) {
    const TopoContext ctx{bindless, pc};
    device const MeshTopologyJob &job = ctx.Jobs()[group_id];
    // Scan one quantity at a time across count blocks.
    for (uint quantity = 0u; quantity < TopologyCountQuantities; ++quantity) {
        const TopoScan scan = TopoScanOf(ctx, job, quantity);
        ScanBlockPrefix(scan.Blocks, scan.BlockCount, lane, simd_lane, simd_group, sums);
    }
}

// Each thread overwrites only its own counts with their exclusive offsets, permitting an in-place scan.
kernel void TopologyScanOffsets(TOPOLOGY_ARGS, uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]], threadgroup uint *sums [[threadgroup(0)]]) {
    TOPOLOGY_CONTEXT;
    const TopoScan probe = TopoScanOf(ctx, job, 0u);
    const uint quantity = tile.y / probe.BlockCount, block = tile.y % probe.BlockCount;
    const TopoScan scan = TopoScanOf(ctx, job, quantity);
    ScanBlockOffsets(scan.Counts, scan.Entries, block, scan.Blocks, scan.Counts, lane, simd_lane, simd_group, sums);
}

inline float TopoCornerAngle(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    const auto corners = ctx.SrcCorners(job);
    const float3 p = ctx.SrcPosition(job, corners[h]);
    const float3 a = ctx.SrcPosition(job, ctx.SrcFrom(job, h)) - p, b = ctx.SrcPosition(job, corners[ctx.SrcNext(job, h)]) - p;
    const float product = length_squared(a) * length_squared(b);
    return product > 0.f ? acos(clamp(dot(a, b) * rsqrt(product), -1.f, 1.f)) : 0.f;
}

// Displace along selected face normals weighted by corner angle.
// Use angle-weighted mean shell distance for a unit offset behind planar regions.
inline float3 TopoSolidifyOffset(TopoContext ctx, device const MeshTopologyJob &job, uint v) {
    const uint2 fan = ctx.SrcFan(job, v);
    const auto face_normal = [&](uint h) { return TopoDirection(float3(ctx.SrcFaceNormals(job)[ctx.SrcFaceOf(job, h)])); };
    float angles = 0.f;
    float3 angled = 0.f, plain = 0.f;
    for (uint k = 0u; k < fan.y; ++k) {
        const uint h = ctx.SrcFanCorner(job, fan.x + k);
        if (!ctx.SrcSelectedFace(job, ctx.SrcFaceOf(job, h))) continue;
        const float angle = TopoCornerAngle(ctx, job, h);
        const float3 n = face_normal(h);
        angles += angle;
        angled += n * angle;
        plain += n;
    }
    const auto weight = [&](uint h) { return angles > 0.f ? TopoCornerAngle(ctx, job, h) : 1.f; };
    const float3 sum = angles > 0.f ? angled : plain;
    if (length_squared(sum) == 0.f) return TopoDirection(float3(ctx.SrcVertexNormals(job)[v]));
    const float3 normal = normalize(sum);
    float shell = 0.f, total = 0.f;
    for (uint k = 0u; k < fan.y; ++k) {
        const uint h = ctx.SrcFanCorner(job, fan.x + k);
        if (!ctx.SrcSelectedFace(job, ctx.SrcFaceOf(job, h))) continue;
        const float cosine = abs(dot(normal, face_normal(h))), w = weight(h);
        shell += (cosine < 1e-8f ? 1.f : 1.f / cosine) * w;
        total += w;
    }
    return normal * (shell / total);
}

kernel void TopologyScatterVertices(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(v);
    if (v >= job.SrcVertexCount) return;
    const uint entry = ctx.VertexEntry(v);
    if (job.Op == MeshTopologyOp::LevelSet) {
        TopoLevelSetEmit(ctx, job, v, entry);
        return;
    }
    device const uint *offsets = ctx.Counts(job, TopoCountVertices);
    const uint count = offsets[entry + 1u] - offsets[entry];
    if (TopologyIsBevel(job.Op) && (ctx.FlagVertices(job)[v] & TopoInRegion)) {
        // The last ring receives the cap, wound against the surrounding quads.
        device const uint *face_offsets = ctx.Counts(job, TopoCountFaces);
        if (face_offsets[entry + 1u] == face_offsets[entry]) return;
        const uint segments = job.Op == MeshTopologyOp::BevelVertices ? TopoBevelSegments(job) : 1u;
        const uint fd = face_offsets[entry], base = ctx.Counts(job, TopoCountCorners)[entry];
        const uint length = (ctx.Counts(job, TopoCountCorners)[entry + 1u] - base) /
            (1u + 4u * (segments - 1u));
        uint2 first_id = uint2(InvalidOffset), previous_id = uint2(InvalidOffset);
        uint first_source = InvalidOffset, previous_source = InvalidOffset;
        const auto quad = [&](uint2 current, uint current_source, uint current_index, uint2 previous, uint previous_source) {
            for (uint ring = 0u; ring + 1u < segments; ++ring) {
                const uint current_outer = TopoBevelVertexRingIndex(ctx, job, entry, current, current_index, length, ring);
                const uint previous_outer = TopoBevelVertexRingIndex(ctx, job, entry, previous, (current_index + length - 1u) % length, length, ring);
                const uint current_inner = TopoBevelVertexRingIndex(ctx, job, entry, current, current_index, length, ring + 1u);
                const uint previous_inner = TopoBevelVertexRingIndex(ctx, job, entry, previous, (current_index + length - 1u) % length, length, ring + 1u);
                const uint face = fd + ring * length + (current_index + length - 1u) % length;
                const uint corner = base + 4u * (ring * length + (current_index + length - 1u) % length);
                ctx.WriteCorner(job, corner, current_outer, current_source, current_source, 0.f, InvalidOffset, true);
                ctx.WriteCorner(job, corner + 1u, previous_outer, previous_source, previous_source, 0.f, InvalidOffset, true);
                ctx.WriteCorner(job, corner + 2u, previous_inner, previous_source, previous_source, 0.f, InvalidOffset, true);
                ctx.WriteCorner(job, corner + 3u, current_inner, current_source, current_source, 0.f, InvalidOffset, true);
                TopoEmitFace(ctx, job, face, corner, 4u, ctx.SrcFaceOf(job, current_source), true, 1u);
            }
        };
        const BevelRingInfo boundary = TopoBevelRing(ctx, job, v, [&](uint2 id, uint source, uint index) {
            if (index >= length) return; // A closed fan reports its first point twice before dropping the duplicate.
            if (index == 0u) { first_id = id; first_source = source; }
            else quad(id, source, index, previous_id, previous_source);
            for (uint ring = 1u; ring < segments; ++ring) {
                const uint d = TopoBevelVertexRingIndex(ctx, job, entry, id, index, length, ring);
                ctx.WriteVertexMap(job, d, v, v, 0.f);
                *ctx.Inward(job, d, 0u) = packed_float3(TopoBevelVertexRingDirection(ctx, job, v, id, source, ring));
                ctx.SelectDstVertex(job, d);
            }
            const uint cap = TopoBevelVertexRingIndex(ctx, job, entry, id, index, length, segments - 1u);
            ctx.WriteCorner(job, base + 4u * (segments - 1u) * length + length - 1u - index,
                cap, source, source, 0.f, InvalidOffset, true);
            previous_id = id; previous_source = source;
        });
        if (segments > 1u) quad(first_id, first_source, 0u, previous_id, previous_source);
        TopoEmitFace(ctx, job, fd + (segments - 1u) * length,
            base + 4u * (segments - 1u) * length, length, ctx.SrcFaceOf(job, boundary.FirstSource), true, 1u);
        return;
    }
    if (count == 0u) return;
    // Emit the original vertex before its copy and select only the copy on extrusion.
    const uint d = offsets[entry];
    const bool kept = TopoVertexKept(ctx, job, v);
    const uint first_copy = d + (kept ? 1u : 0u);
    const bool rip = job.Op == MeshTopologyOp::EdgeSplit && (job.Flags & TopologyFlagSelectCopies) != 0u;
    if (kept) {
        device const uint *pair_offsets = ctx.Counts(job, TopoCountProvenance);
        if (job.Op == MeshTopologyOp::Subdivide && TopoSurface(job) && pair_offsets[entry + 1u] > pair_offsets[entry]) {
            const uint pairs = TopoWritePairs(ctx, job, pair_offsets[entry], [&](auto write) { return TopoSubdivideVertexMask(ctx, job, v, write, ctx.Provenance(job)+pair_offsets[entry]); });
            ctx.WriteVertexProvenance(job, d, pair_offsets[entry], pairs, InvalidOffset);
        } else ctx.WriteVertexMap(job, d, v, v, 0.f);
        ctx.SelectDstVertex(job, d, TopoOriginalVertexSelected(ctx, job, v) && !(rip && count > 1u));
    }
    // Mark extrusion tops and duplicate copies in the first node output.
    for (uint copy = first_copy; copy < d + count; ++copy) {
        ctx.WriteVertexMap(job, copy, v, v, 0.f, 1u);
        if ((!rip || copy == d + 1u) && (job.Op!=MeshTopologyOp::ExtrudeRegion || copy==d+count-1u)) ctx.SelectDstVertex(job, copy);
    }
    if (job.Op == MeshTopologyOp::Wireframe && first_copy < d + count) TopoWireVertices(ctx, job, v, first_copy);
    if (job.Op==MeshTopologyOp::ExtrudeRegion) {
        if (TopoRegionConnectsVertex(ctx,job,v)) {
            const uint corner=ctx.SrcAnyCornerAt(job,v), base=ctx.WireCornerOffset(job,entry);
            for (uint layer=1u;layer<=job.Steps;++layer)
                TopoEmitLine(ctx,job,base+2u*(layer-1u),d+layer-1u,d+layer,corner,corner,InvalidOffset,false);
        }
        if (TopoTransformsCopies(job) && (ctx.FlagVertices(job)[v]&TopoInRegion)) {
            const float3 p=ctx.SrcPosition(job,v);
            float3 q=p;
            for (uint layer=1u;layer<=job.Steps;++layer) {
                q=ctx.TransformCopy(job,q);
                if (layer==job.Steps || !TopoRegionHasSides(ctx,job) || (ctx.FlagVertices(job)[v]&TopoOnBoundary))
                    *ctx.Inward(job,TopoRegionLayerVertex(ctx,job,v,layer),0u)=packed_float3(q-p);
            }
        }
        return;
    }
    if (TopoLineCore(job) && !TopologyCopiesSelection(job.Op) && !TopologyExtrudesSides(job.Op) && first_copy < d + count) {
        const uint corner = ctx.SrcAnyCornerAt(job, v);
        TopoEmitLine(ctx, job, ctx.WireCornerOffset(job, entry), d, first_copy, corner, corner, InvalidOffset, false, 2u);
    }
    const bool transform = TopoTransformsCopies(job), solid = job.Op == MeshTopologyOp::Solidify;
    if (transform || solid) {
        const float3 p = ctx.SrcPosition(job, v);
        float3 q = p;
        for (uint copy = first_copy; copy < d + count; ++copy) {
            if (solid) {
                *ctx.Inward(job, copy, 0u) = packed_float3(TopoSolidifyOffset(ctx, job, v) * -TopoUnit0Vertex(ctx, job, v));
                continue;
            }
            q = ctx.TransformCopy(job, q);
            *ctx.Inward(job, copy, 0u) = packed_float3(q - p);
        }
        if (transform && kept && count == 1u && TopoRegionMoves(ctx, job) && (ctx.FlagVertices(job)[v] & TopoInRegion)) {
            for (uint layer = 0u; layer < job.Steps; ++layer) q = ctx.TransformCopy(job, q);
            *ctx.Inward(job, d, 0u) = packed_float3(q - p);
        }
    }
}

kernel void TopologyScatterHalfedges(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(hi);
    const uint h = ctx.SrcHalfedgeDomain(job).Handle(hi);
    if (h == InvalidOffset) return;
    const uint entry = ctx.HalfedgeEntry(job, h);
    if (TopologyIsDissolve(job.Op) && (TopoLineJoins(job) || ctx.Src(job).HalfedgeFace(h)==InvalidOffset)) {
        const bool wire=ctx.Src(job).HalfedgeFace(h)==InvalidOffset;
        const bool kept=ctx.Span(job, TopoCountWireCorners, entry) != 0u;
        if (kept || (wire && ctx.SrcEdgeFirst(job,h)))
            ctx.WireEdgeMap(job)[ctx.SrcEdge(job,h)]=kept ? ctx.WireEdgeCorner(job, entry) : InvalidOffset;
        if (kept) TopoScatterLine(ctx,job,h,entry);
        return;
    }
    if (TopologyIsMerge(job.Op)) {
        if (!ctx.SrcEdgeFirst(job,h)) return;
        const auto line=TopoLineOutput(ctx,job,h);
        uint mapped=InvalidOffset;
        if (line.Kept) {
            const uint rep=TopoLineRepresentative(ctx,job,line);
            const uint corner=ctx.SrcHalfedgeDomain(job).Handle(rep);
            mapped=TopoLineSurface(ctx,job,corner) ? 0u : ctx.WireEdgeCorner(job, ctx.HalfedgeEntry(job,corner));
            TopoScatterLine(ctx,job,h,entry);
        }
        ctx.WireEdgeMap(job)[ctx.SrcEdge(job,h)]=mapped;
        return;
    }
    if (TopologyCopiesSelection(job.Op)) {
        // Map face edges by endpoints after the copy count pass reuses wire map storage for classification.
        if (hi<job.SrcEdgeCount && ctx.Src(job).HalfedgeFace(ctx.SrcEdgeHalfedge(job,hi))!=InvalidOffset) ctx.WireEdgeMap(job)[hi]=0u;
        const uint count=ctx.Span(job, TopoCountWireCorners, entry);
        if (!count) return;
        TopoScatterLine(ctx, job, h, entry);
        if (ctx.Src(job).HalfedgeFace(h) == InvalidOffset)
            ctx.WireEdgeMap(job)[ctx.SrcEdge(job, h)] = ctx.WireEdgeCorner(job, entry);
        return;
    }
    if (TopologyIsDelete(job.Op)) {
        const uint edge=ctx.SrcEdge(job,h);
        if (ctx.SrcEdgeFirst(job,h) && TopoEdgeDeleted(ctx,job,h)) ctx.WireEdgeMap(job)[edge]=InvalidOffset;
        if (ctx.Span(job, TopoCountWireCorners, entry) != 0u) {
            TopoScatterLine(ctx, job, h, entry);
            ctx.WireEdgeMap(job)[edge] = ctx.WireEdgeCorner(job, entry);
        }
        return;
    }
    if (job.Op==MeshTopologyOp::AddPrimitives && ctx.Src(job).HalfedgeFace(h)==InvalidOffset) return;
    if (TopoOwnLine(ctx, job, h)) {
        if (!ctx.SrcEdgeFirst(job, h)) return;
        TopoScatterLine(ctx, job, h, entry);
        if (TopologyMapsWireEdges(job.Op)) ctx.WireEdgeMap(job)[ctx.SrcEdge(job,h)]=ctx.Span(job, TopoCountWireCorners, entry)==0u || (job.Op==MeshTopologyOp::Subdivide && TopoEdgeCut(ctx,job,h)) ? InvalidOffset : ctx.WireEdgeCorner(job, entry);
        return;
    }
    if (TopologyIsBevel(job.Op)) {
        const auto corners = ctx.SrcCorners(job);
        const BevelHalfedgeOutputs o = TopoBevelOutputs(ctx, job, h);
        const uint v = corners[h], u = ctx.SrcFrom(job, h);
        const uint base = ctx.Counts(job, TopoCountVertices)[entry];
        const auto place = [&](uint d, uint anchor, float3 direction) {
            ctx.WriteVertexMap(job, d, anchor, anchor, 0.f);
            *ctx.Inward(job, d, 0u) = packed_float3(direction);
            ctx.SelectDstVertex(job, d);
        };
        float3 direction;
        if (o.EndFrom && TopoBevelEdgeDirection(ctx, job, h, false, direction)) place(base + o.EndIndex(false), u, direction);
        if (o.EndTo && TopoBevelEdgeDirection(ctx, job, h, true, direction)) place(base + o.EndIndex(true), v, direction);
        if (o.Corner) place(base + o.CornerIndex(), v, TopoBevelCornerDirection(ctx, job, h));
        if (!(ctx.SrcEdgeFirst(job, h) && TopoEdgeBeveled(ctx, job, h))) return;
        const uint opposite = ctx.SrcOpposite(job, h);
        const uint segments = TopoBevelSegments(job);
        const float3 side_from_a = TopoBevelSideDirection(ctx, job, h, false), side_to_a = TopoBevelSideDirection(ctx, job, h, true);
        const float3 side_from_b = TopoBevelSideDirection(ctx, job, opposite, true), side_to_b = TopoBevelSideDirection(ctx, job, opposite, false);
        // Use the original endpoint as the middle quadratic Bezier control point between strip sides.
        for (uint j = 1u; j < segments; ++j) {
            const float t = float(j) / float(segments), a = (1.f - t) * (1.f - t), c = t * t;
            place(base + o.ProfileIndex(false, j - 1u, segments), u, side_from_a * a + side_from_b * c);
            place(base + o.ProfileIndex(true, j - 1u, segments), v, side_to_a * a + side_to_b * c);
        }
        device const uint *face_offsets = ctx.Counts(job, TopoCountFaces);
        uint fd = face_offsets[entry];
        uint corner_base = ctx.Counts(job, TopoCountCorners)[entry];
        const uint side_u_a = TopoBevelVertexOf(ctx, job, TopoBevelSideVertex(ctx, job, h, false)), side_v_a = TopoBevelVertexOf(ctx, job, TopoBevelSideVertex(ctx, job, h, true));
        const uint side_u_b = TopoBevelVertexOf(ctx, job, TopoBevelSideVertex(ctx, job, opposite, true)), side_v_b = TopoBevelVertexOf(ctx, job, TopoBevelSideVertex(ctx, job, opposite, false));
        const uint corner_u_a = ctx.SrcPrev(job, h), corner_v_a = h;
        const uint corner_u_b = opposite, corner_v_b = ctx.SrcPrev(job, opposite);
        const auto row_u = [&](uint j) { return j == 0u ? side_u_a : j == segments ? side_u_b : base + o.ProfileIndex(false, j - 1u, segments); };
        const auto row_v = [&](uint j) { return j == 0u ? side_v_a : j == segments ? side_v_b : base + o.ProfileIndex(true, j - 1u, segments); };
        // Assign bevel strip faces to edge faces, outer rows to outer edges and the rounded-down middle row to the mid edge.
        // Corner 1 ends the quad's lower row and corner 3 its upper row.
        const auto row_marks = [&](uint row) { return (row == 0u || row == segments ? 4u : 0u) | (row == segments / 2u ? 8u : 0u); };
        for (uint j = 0u; j < segments; ++j) {
            const uint4 loop = uint4(row_v(j), row_u(j), row_u(j + 1u), row_v(j + 1u));
            const float t0 = float(j) / float(segments), t1 = float(j + 1u) / float(segments);
            const uint4 source_a = uint4(corner_v_a, corner_u_a, corner_u_a, corner_v_a), source_b = uint4(corner_v_b, corner_u_b, corner_u_b, corner_v_b);
            const float4 weights = float4(t0, t0, t1, t1);
            const uint4 marks = uint4(0u, row_marks(j), 0u, row_marks(j + 1u));
            for (uint k = 0u; k < 4u; ++k) ctx.WriteCorner(job, corner_base + k, loop[k], source_a[k], source_b[k], weights[k], InvalidOffset, true, marks[k]);
            TopoEmitFace(ctx, job, fd, corner_base, 4u, ctx.SrcFaceOf(job, h), true, 2u);
            ++fd;
            corner_base += 4u;
        }
        return;
    }
    if (job.Op == MeshTopologyOp::Subdivide) {
        device const uint *vertex_offsets = ctx.Counts(job, TopoCountVertices);
        const uint first = vertex_offsets[entry], count = vertex_offsets[entry + 1u] - first;
        if (count == 0u) return;
        const auto corners = ctx.SrcCorners(job);
        const uint from = ctx.SrcFrom(job, h), to = corners[h];
        device const uint *pair_offsets = ctx.Counts(job, TopoCountProvenance);
        if (TopoSurface(job) && pair_offsets[entry + 1u] > pair_offsets[entry]) {
            const uint pairs = TopoWritePairs(ctx, job, pair_offsets[entry], [&](auto write) { return TopoSubdivideEdgeMask(ctx, job, h, write); });
            ctx.WriteVertexProvenance(job, first, pair_offsets[entry], pairs, InvalidOffset);
            ctx.SelectDstVertex(job, first);
            return;
        }
        if (job.Flags & TopologyFlagBezier) {
            device packed_uint2 *pairs = ctx.Provenance(job) + pair_offsets[entry];
            for (uint i = 0u; i < count; ++i) {
                const float t = TopoCutParam(ctx, job, h, i, count);
                pairs[2u * i] = packed_uint2(from, as_type<uint>(1.f - t));
                pairs[2u * i + 1u] = packed_uint2(to, as_type<uint>(t));
                ctx.WriteVertexProvenance(job, first + i, pair_offsets[entry] + 2u * i, 2u, ctx.SrcFaceOf(job, h));
                ctx.SelectDstVertex(job, first + i);
            }
            return;
        }
        for (uint i = 0u; i < count; ++i) {
            ctx.WriteVertexMap(job, first + i, from, to, TopoCutParam(ctx, job, h, i, count));
            ctx.SelectDstVertex(job, first + i);
        }
        return;
    }
    device const uint *face_offsets = ctx.Counts(job, TopoCountFaces);
    if (face_offsets[entry + 1u] == face_offsets[entry]) return;
    const uint fd = face_offsets[entry];
    const uint base = ctx.Counts(job, TopoCountCorners)[entry];
    device const uint *vertex_offsets = ctx.Counts(job, TopoCountVertices);
    const auto corners = ctx.SrcCorners(job);
    const uint prev = ctx.SrcPrev(job, h);
    const uint a = corners[prev], b = corners[h];
    const bool flip = job.Op==MeshTopologyOp::ExtrudeRegion ? TopoRegionEdgeFaces(ctx,job,ctx.SrcEdge(job,h))==0u :
        (ctx.FlagHalfedges(job)[h] & TopoSideFlip) != 0u || job.Op == MeshTopologyOp::Solidify;
    const uint a_out = vertex_offsets[a], b_out = vertex_offsets[b];
    const uint4 sources = flip ? uint4(h, prev, prev, h) : uint4(prev, h, h, prev);
    // An inset rim quad joins the copies for this halfedge's region part.
    uint a_top = a_out + job.Steps, b_top = b_out + job.Steps;
    if (job.Op == MeshTopologyOp::InsetRegion) {
        a_top = a_out + TopoRegionCopy(ctx, job, a, prev);
        b_top = b_out + TopoRegionCopy(ctx, job, b, h);
        const float3 n = TopoDirection(float3(ctx.SrcFaceNormals(job)[ctx.SrcFaceOf(job, h)]));
        const float3 inward = TopoDirection(cross(n, ctx.SrcPosition(job, b) - ctx.SrcPosition(job, a)));
        *ctx.Inward(job, b_top, 0u) = packed_float3(inward);
        *ctx.Inward(job, a_top, 1u) = packed_float3(inward);
    }
    // One quad per layer, from the layer below to the layer's copies, and only the last layer's top edge is selected.
    // Assign quads to the second output for extrusion sides or rims and the final top edge to the edge extrusion top.
    const uint bottom = 1u, top = 3u;
    for (uint layer = 1u; layer <= job.Steps; ++layer) {
        const uint a_below = a_out + layer - 1u, b_below = b_out + layer - 1u;
        const uint a_copy = layer == job.Steps ? a_top : a_out + layer, b_copy = layer == job.Steps ? b_top : b_out + layer;
        const uint4 loop = flip ? uint4(b_below, a_below, a_copy, b_copy) : uint4(a_below, b_below, b_copy, a_copy);
        const uint quad = base + 4u * (layer - 1u);
        for (uint k = 0u; k < 4u; ++k) ctx.WriteCorner(job, quad + k, loop[k], sources[k], sources[k], 0.f, k == bottom || k == top ? h : InvalidOffset, k == top && layer == job.Steps, uint(k == top && layer == job.Steps));
        TopoEmitFace(ctx, job, fd + layer - 1u, quad, 4u, ctx.SrcFaceOf(job, h), false, 2u);
    }
}

// Emit listed element `q`: the primitives, then the grid's inner vertices.
inline void TopoEmitListed(TopoContext ctx, device const MeshTopologyJob &job, uint q) {
    device const uint *list = ctx.Lists(job);
    // Inherit new vertex attributes only from the listed source vertex.
    const uint listed = list[0];
    const uint attribute_source = list[3];
    const uint span=list[2],boundary=list[1],rows=boundary/2u-span;
    device const uint *row = list + TopologyPrimitiveHeaderWords + boundary;
    const uint primitives = row[0];
    if (!primitives || q >= primitives + listed) return;
    const uint entry = ctx.FaceEntry(job, job.SrcFaceCount);
    device const uint *vertex_offsets = ctx.Counts(job, TopoCountVertices);
    const uint new_vertices = vertex_offsets[entry];
    const uint4 grid_vertices=listed ? uint4(list[TopologyPrimitiveHeaderWords],list[TopologyPrimitiveHeaderWords+span],
        list[TopologyPrimitiveHeaderWords+boundary/2u],list[TopologyPrimitiveHeaderWords+boundary/2u+span]) : uint4(attribute_source);
    if (q >= primitives) {
        const uint i = q - primitives;
        const uint x=i%(span-1u)+1u,y=i/(span-1u)+1u;
        const float u=float(x)/float(span),v=float(y)/float(rows);
        const auto rail=[&](uint k) { return ctx.SrcPosition(job,list[TopologyPrimitiveHeaderWords+k%boundary]); };
        const float3 p=rail(x)*(1.f-v)+rail(2u*span+rows-x)*v+rail(span+y)*u+rail(boundary-y)*(1.f-u)-
            (rail(0u)*((1.f-u)*(1.f-v))+rail(span)*(u*(1.f-v))+rail(2u*span+rows)*((1.f-u)*v)+rail(span+rows)*(u*v));
        ctx.WriteVertexMap4(job,new_vertices+i,grid_vertices,u,v);
        const float3 base=mix(mix(ctx.SrcPosition(job,grid_vertices.x),ctx.SrcPosition(job,grid_vertices.y),u),
            mix(ctx.SrcPosition(job,grid_vertices.w),ctx.SrcPosition(job,grid_vertices.z),u),v);
        *ctx.Inward(job, new_vertices + i, 0u) = packed_float3(p-base);
        ctx.SelectDstVertex(job, new_vertices + i);
        return;
    }
    row += 1u + TopologyPrimitiveRowWords * q;
    const uint cursor = row[0] + 1u, length = list[row[0]];
    if (length==2u) {
        const auto out=[&](uint v) { return v<job.SrcVertexCount ? vertex_offsets[v] : new_vertices+v-job.SrcVertexCount; };
        TopoEmitLine(ctx,job,ctx.WireCornerOffset(job,entry)+2u*(q-row[1]),out(list[cursor]),out(list[cursor+2u]),InvalidOffset,InvalidOffset,InvalidOffset,true);
        return;
    }
    const uint fd = ctx.Counts(job, TopoCountFaces)[entry] + row[1], base = ctx.Counts(job, TopoCountCorners)[entry] + row[2];
    uint4 grid_corners=uint4(InvalidOffset);
    if (listed) for (uint k=0u;k<4u;++k) grid_corners[k]=ctx.SrcAnyCornerAt(job,grid_vertices[k]);
    uint any = job.SrcFaceCount ? ctx.SrcAnyCornerAt(job, attribute_source) : InvalidOffset;
    uint source_face = job.SrcFaceCount ? ctx.SrcFaceOf(job, any) : InvalidOffset;
    for (uint k = 0u; k < length; ++k) {
        if (list[cursor + 2u*k] < job.SrcVertexCount) {
            any = ctx.SrcAnyCornerAt(job, list[cursor + 2u*k]);
            if (job.SrcFaceCount) {
                const uint incident = ctx.SrcFaceOf(job, any);
                if (incident != InvalidOffset) source_face = incident;
            }
            break;
        }
    }
    for (uint k = 0u; k < length; ++k) {
        const uint v = list[cursor + 2u*k];
        const uint source_corner = v < job.SrcVertexCount ? ctx.SrcAnyCornerAt(job, v) : any;
        if (v<job.SrcVertexCount) ctx.WriteCorner(job,base+k,vertex_offsets[v],source_corner,source_corner,0.f,list[cursor+2u*k+1u],true);
        else {
            const uint i=v-job.SrcVertexCount,x=i%(span-1u)+1u,y=i/(span-1u)+1u;
            ctx.WriteCorner4(job,base+k,new_vertices+i,grid_corners,float(x)/float(span),float(y)/float(rows),list[cursor+2u*k+1u],true);
        }
    }
    TopoEmitFace(ctx, job, fd, base, length, source_face, true, 1u);
}
kernel void TopologyScatterFaces(TOPOLOGY_ARGS, uint simd_lane [[thread_index_in_simdgroup]], uint simd_width [[threads_per_simdgroup]]) {
    TOPOLOGY_THREAD(f);
    if (job.Op == MeshTopologyOp::Triangulate) {
        const uint2 range = f < job.SrcFaceCount ? ctx.SrcFaceRange(job, f) : uint2(0u);
        const bool split = range.y - range.x > 3u && ctx.SrcSelectedFace(job, f);
        // Each triangle corner keeps its source edge where it runs along the loop.
        TopoTriangulateFaces(ctx, job, split, f, simd_lane, simd_width, [&](uint k) {
            const uint2 loop = ctx.SrcFaceRange(job, k);
            const uint entry = ctx.FaceEntry(job, k);
            const uint fd = ctx.Counts(job, TopoCountFaces)[entry], base = ctx.Counts(job, TopoCountCorners)[entry];
            return [&, k, loop, fd, base](uvec3 triangle, uint t) {
                const uint corner_index[3] = {triangle.x, triangle.y, triangle.z};
                for (uint q = 0u; q < 3u; ++q) {
                    const uint c = corner_index[q], from = corner_index[(q + 2u) % 3u];
                    const uint h = loop.x + c;
                    const bool along = (from + 1u) % (loop.y - loop.x) == c;
                    ctx.WriteCorner(job, base + 3u * t + q, ctx.Counts(job, TopoCountVertices)[ctx.SrcCorners(job)[h]], h, h, 0.f, along ? h : InvalidOffset, true);
                }
                TopoEmitFace(ctx, job, fd + t, base + 3u * t, 3u, k, true);
            };
        });
        if (split) return;
    }
    if (f >= job.SrcFaceCount) {
        if (f > job.SrcFaceCount + 1u && job.Op == MeshTopologyOp::AddPrimitives && job.ListOffset != InvalidOffset) TopoEmitListed(ctx, job, f - job.SrcFaceCount - 2u);
        return;
    }
    const uint entry = ctx.FaceEntry(job, f);
    if (ctx.Span(job, TopoCountFaces, entry) == 0u &&
        ctx.Span(job, TopoCountWireCorners, entry) == 0u) return;
    uint fd = ctx.Counts(job, TopoCountFaces)[entry];
    uint base = ctx.Counts(job, TopoCountCorners)[entry];
    const uint new_vertices = ctx.Counts(job, TopoCountVertices)[entry];
    const uint2 range = ctx.SrcFaceRange(job, f);
    const uint n = range.y - range.x;
    const bool selected = ctx.SrcSelectedFace(job, f);
    device const uint *vertex_offsets = ctx.Counts(job, TopoCountVertices);
    const auto src_corners = ctx.SrcCorners(job);
    device const uint *targets = ctx.VertexTargets(job);
    if (TopologyIsMerge(job.Op)) {
        TopoEmitWeld(ctx,job,f,fd,base);
        return;
    }
    const auto source_loop = [&](uint layer, bool reverse, bool select, bool keep_edge_selection, uint marks) {
        for (uint k = 0u; k < n; ++k) {
            const uint h = range.x + (reverse ? n - 1u - k : k), v = src_corners[h];
            const uint edge = reverse ? ctx.SrcNext(job, h) : h;
            const uint output = job.Op == MeshTopologyOp::EdgeSplit ? TopoSectorVertex(ctx, job, h) :
                job.Op == MeshTopologyOp::ExtrudeRegion && layer ? TopoRegionLayerVertex(ctx, job, v, layer) : vertex_offsets[v] + layer;
            ctx.WriteCorner(job, base + k, output, h, h, 0.f, edge,
                keep_edge_selection ? ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, edge)) : select, marks);
        }
        TopoEmitFace(ctx, job, fd++, base, n, f, select, marks);
        base += n;
    };
    if (job.Op == MeshTopologyOp::ExtrudeRegion) {
        if (!selected || !ctx.DelOrig(job)) {
            source_loop(0u, selected, false, false, 0u);
        }
        if (selected) {
            const uint first=TopoRegionHasSides(ctx,job) ? job.Steps : 1u;
            for (uint layer=first;layer<=job.Steps;++layer) {
                source_loop(layer, layer != job.Steps, layer == job.Steps, false, uint(layer == job.Steps));
            }
        }
        return;
    }
    if (job.Op == MeshTopologyOp::ReplaceFaces) {
        const auto list=ctx.Lists(job);
        const auto record=list+list[2u+list[0]+f];
        uint cursor=2u;
        for (uint j=0u;j<record[1];++j) {
            const uint count=record[cursor++];
            for (uint i=0u;i<count;++i) {
                const uint h=record[cursor++],edge=record[cursor++];
                ctx.WriteCorner(job,base+i,vertex_offsets[src_corners[h]],h,h,0.f,edge,edge!=InvalidOffset && ctx.SrcSelectedEdge(job,ctx.SrcEdge(job,edge)));
            }
            TopoEmitFace(ctx,job,fd++,base,count,f,selected); base+=count;
        }
        return;
    }
    if ((job.Op == MeshTopologyOp::SplitNonplanarFaces || job.Op == MeshTopologyOp::SplitConcaveFaces) && selected && n > 3u) {
        TopoFaceSplitEmit(ctx, job, f, fd, base);
        return;
    }
    if (job.Op == MeshTopologyOp::Wireframe && selected) {
        TopoWireFace(ctx, job, f, fd, base, new_vertices);
        return;
    }
    if (job.Op == MeshTopologyOp::Subdivide) {
        SubdivideEmitter emitter{ctx, job, f, true, fd, base, 0u, 0u, ctx.Counts(job, TopoCountProvenance)[entry]};
        TopoSubdivideFace(ctx, job, f, emitter);
        return;
    }
    if (job.Op == MeshTopologyOp::ConnectVertices || job.Op == MeshTopologyOp::RotateEdges) {
        const bool own_loop = job.Op == MeshTopologyOp::ConnectVertices || TopoDissolveOwnLoop(ctx, job, f);
        if (own_loop || ctx.FaceLabels(job)[f] == f) TopoEmitConnect(ctx, job, f, own_loop, TopoMeasureConnect(ctx, job, f, own_loop), fd, base);
        return;
    }
    if (TopologyIsBevel(job.Op)) {
        uint emitted = 0u;
        for (uint h = range.x; h < range.y; ++h) {
            const BevelCornerPoints points = TopoBevelCornerPoints(ctx, job, h);
            const bool edge_selected = ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, h)) && !TopoEdgeBeveled(ctx, job, h);
            for (uint i = 0u; i < points.Count; ++i) {
                ctx.WriteCorner(job, base + emitted++, TopoBevelVertexOf(ctx, job, points.Vertex[i]), h, h, 0.f, i == 0u && points.Count == 1u ? h : InvalidOffset, edge_selected);
            }
        }
        TopoEmitFace(ctx, job, fd, base, emitted, f, selected);
        return;
    }
    if (job.Op == MeshTopologyOp::TrisToQuads && ctx.FaceLabels(job)[f] != InvalidOffset) {
        const uint g = ctx.FaceLabels(job)[f];
        if (g < f) return;
        // The quad runs p, q, s, r: this triangle's corners with the partner's third vertex between the shared edge's ends.
        const uint h = ctx.RegionStart(job)[f], opposite = ctx.SrcOpposite(job, h);
        const uint hp = ctx.SrcNext(job, h), hq = ctx.SrcPrev(job, h), hs = ctx.SrcNext(job, opposite), hr_partner = ctx.SrcNext(job, hs);
        const uint4 corners_out = uint4(hp, hq, hs, h);
        const uint4 edges = uint4(hp, hq, hs, hr_partner);
        for (uint q = 0u; q < 4u; ++q) {
            ctx.WriteCorner(job, base + q, vertex_offsets[src_corners[corners_out[q]]], corners_out[q], corners_out[q], 0.f, edges[q], ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, edges[q])));
        }
        TopoEmitFace(ctx, job, fd, base, 4u, f, true);
        return;
    }
    if (job.Op == MeshTopologyOp::Poke && selected) {
        const uint center = new_vertices;
        const uint h0 = range.x, h1 = range.x + (n >= 4u ? n / 4u : 1u), h2 = range.x + (n >= 4u ? n / 2u : 2u), h3 = range.x + (n >= 4u ? (3u * n) / 4u : 2u);
        const float t = n >= 4u ? 0.5f : 1.f / 3.f;
        ctx.WriteVertexMap4(job, center, uint4(src_corners[h0], src_corners[h1], src_corners[h2], src_corners[h3]), 0.5f, t, 1u);
        const float3 normal = float3(ctx.SrcFaceNormals(job)[f]);
        const float normal_length2 = dot(normal, normal);
        const float offset = TopoUnit0At(ctx, job, ctx.SrcFaceDomain(job).Handle(f));
        *ctx.Inward(job, center, 0u) = packed_float3(offset != 0.f && normal_length2 > 0.f ? normal * (offset * rsqrt(normal_length2)) : float3(0));
        ctx.SelectDstVertex(job, center);
        for (uint k = 0u; k < n; ++k) {
            const uint h = range.x + k, next = range.x + (k + 1u) % n;
            ctx.WriteCorner(job, base, vertex_offsets[src_corners[h]], h, h, 0.f, InvalidOffset, true);
            ctx.WriteCorner(job, base + 1u, vertex_offsets[src_corners[next]], next, next, 0.f, next, ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, next)));
            ctx.WriteCorner4(job, base + 2u, center, uint4(h0, h1, h2, h3), 0.5f, t, InvalidOffset, true);
            TopoEmitFace(ctx, job, fd + k, base, 3u, f, true);
            base += 3u;
        }
        return;
    }
    if ((job.Op == MeshTopologyOp::FlipNormals && selected) || job.Op == MeshTopologyOp::EdgeSplit) {
        source_loop(0u, job.Op == MeshTopologyOp::FlipNormals, selected, true, 0u);
        return;
    }
    if (TopologyIsDissolve(job.Op) && !TopoDissolveOwnLoop(ctx, job, f)) {
        TopoWalkRegion(ctx, job, f, fd, base);
        TopoEmitFace(ctx, job, fd, base, ctx.WalkLength(job)[f], f, selected || ctx.RegionBoundary(job)[f] != n);
        return;
    }
    const bool individual = TopologyBaseOp(job.Op) == MeshTopologyOp::ExtrudeFacesIndividual && selected;
    const bool duplicated = selected && TopoRegionDuplicates(ctx, job);
    const bool edges_from_source = job.Op == MeshTopologyOp::DeleteVertices || job.Op == MeshTopologyOp::DeleteEdges ||
        job.Op == MeshTopologyOp::DeleteFaces || job.Op == MeshTopologyOp::DeleteOnlyEdgesFaces ||
        job.Op == MeshTopologyOp::DeleteOnlyFaces || job.Op == MeshTopologyOp::KeepSelectedFaces ||
        job.Op == MeshTopologyOp::AddPrimitives ||
        TopologyIsDissolve(job.Op) || TopologyIsMerge(job.Op);
    const bool own_selected = individual || duplicated ? false : (job.Op == MeshTopologyOp::KeepSelectedFaces || selected) && job.Op != MeshTopologyOp::ExtrudeEdges;
    if (individual) {
        for (uint k = 0u; k < n; ++k) {
            const uint h = range.x + k;
            const uint copy = new_vertices + k;
            ctx.WriteVertexMap(job, copy, src_corners[h], src_corners[h], 0.f);
            ctx.SelectDstVertex(job, copy);
            if (job.Op == MeshTopologyOp::InsetIndividual) {
                const uint prev = range.x + (k + n - 1u) % n, next = range.x + (k + 1u) % n;
                const float3 normal = TopoDirection(float3(ctx.SrcFaceNormals(job)[f]));
                const float3 width = TopoInsetCorner(ctx.SrcPosition(job, src_corners[prev]), ctx.SrcPosition(job, src_corners[h]), ctx.SrcPosition(job, src_corners[next]), normal, 1.f, 0.f, (job.Flags & TopologyFlagEvenOffset) != 0u);
                *ctx.Inward(job, copy, 0u) = packed_float3(width);
                *ctx.Inward(job, copy, 1u) = packed_float3(normal);
            }
            ctx.WriteCorner(job, base + k, copy, h, h, 0.f, h, true);
        }
        // The copied face forms the extrusion top or inset interior and surrounding quads form the sides or rim.
        TopoEmitFace(ctx, job, fd, base, n, f, true, 1u);
        ++fd;
        base += n;
        for (uint k = 0u; k < n; ++k) {
            const uint h = range.x + k, prev = k == 0u ? range.y - 1u : h - 1u;
            const uint a = vertex_offsets[src_corners[prev]], b = vertex_offsets[src_corners[h]];
            const uint4 loop = uint4(a, b, new_vertices + k, new_vertices + (k == 0u ? n - 1u : k - 1u));
            const uint4 sources = uint4(prev, h, h, prev);
            for (uint j = 0u; j < 4u; ++j) ctx.WriteCorner(job, base + j, loop[j], sources[j], sources[j], 0.f, j == 1u || j == 3u ? h : InvalidOffset, j == 3u);
            TopoEmitFace(ctx, job, fd, base, 4u, f, false, 2u);
            ++fd;
            base += 4u;
        }
        return;
    }
    const uint length = TopoMappedLoopLength(ctx, job, f);
    uint emitted = 0u, previous = InvalidOffset;
    for (uint h = range.x; h < range.y && emitted < length; ++h) {
        const uint v = src_corners[h];
        if (TopoVertexRemoved(ctx, job, v)) continue;
        const uint m = targets[v];
        if (m == previous) continue;
        previous = m;
        const uint v_out = vertex_offsets[m] + (TopoFaceUsesCopy(ctx, job, selected, v) ? TopoRegionCopy(ctx, job, v, h) : 0u);
        const bool listed_edge=job.Op==MeshTopologyOp::AddPrimitives && (ctx.FlagHalfedges(job)[h]&TopoListed);
        ctx.WriteCorner(job, base + emitted++, v_out, h, h, 0.f, h, listed_edge || ((edges_from_source || own_selected) && ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, h))));
    }
    TopoEmitFace(ctx, job, fd, base, length, f, own_selected && selected, uint(selected && job.Op == MeshTopologyOp::InsetRegion));
    if (!duplicated) return;
    // Each layer's copies keep the original winding, and a solidify's copies wind against their faces.
    ++fd;
    base += n;
    for (uint layer = 1u; layer <= job.Steps; ++layer) source_loop(layer, job.Op == MeshTopologyOp::Solidify, true, false, 1u);
}

kernel void TopologyFaceTables(TOPOLOGY_ARGS, uint simd_lane [[thread_index_in_simdgroup]], uint simd_width [[threads_per_simdgroup]]) {
    TOPOLOGY_THREAD(fd);
    const bool active = fd < job.DstFaceCount;
    device uint *triangle_sources = job.DstTriangleSources.Slot != InvalidSlot ?
        BindlessBufferMutable(uint,bindless,job.DstTriangleSources.Slot) + job.DstTriangleSources.Offset : nullptr;
    // Reuse provenance scratch after vertex gathering for ear links, projected corners and ear costs.
    device uint *scratch=ctx.VertexMap(job);
    const auto vertices=BindlessBuffer(Vertex,bindless,pc.Destination.VertexSlot);
    // Calls `visit` with face f's corner count, corner positions, scratch and triangle writer.
    const auto polygon=[&](uint f,auto visit) {
        const uint2 range = ctx.DstFaceRange(job, f);
        const uint first = range.x - 2u * f;
        const auto triangles = ctx.DstTriangles(job);
        const uint corner = job.DstCornerOffset + range.x;
        const uint source = ctx.FaceMap(job)[f];
        const uint source_triangle = triangle_sources && source != InvalidOffset ?
            BindlessBuffer(uint,bindless,pc.Source.FaceTriangleStartSlot)[ctx.SrcAddress(job,2u,ctx.SrcFaceDomain(job).Handle(source))] : InvalidOffset;
        return visit(range.y-range.x,[&](uint i) { return vec3(vertices[ctx.DstAddress(job,0u,ctx.DstCorners(job)[range.x+i])].Position); },
            scratch+3u*range.x,reinterpret_cast<device float *>(scratch+3u*job.DstHalfedgeCount)+3u*range.x,[&](uvec3 triangle,uint t) {
                triangles[first+t]=packed_uint3(uint3(triangle)+corner);
                if (triangle_sources) triangle_sources[first+t]=source_triangle;
            });
    };
    if (active) ctx.DstFaceTriangles(job)[fd] = job.DstTriangleOffset + ctx.DstFaceRange(job, fd).x - 2u * fd;
    TriangulatePolygons(active,fd,simd_lane,simd_width,polygon);
    if (!active) return;
    const uint source = ctx.FaceMap(job)[fd];
    const bool listed = job.Op == MeshTopologyOp::AddPrimitives && fd >= job.SrcFaceCount;
    const uint primitive = source != InvalidOffset ? ctx.SrcElementPrimitive(job, source) : 0u;
    ctx.SetDstElementPrimitive(job, fd, job.PrimitiveWork.Storage.Slot != InvalidSlot ? WorkRank(bindless, job.PrimitiveWork, primitive) : primitive);
    ctx.DstFaceSharpness(job)[fd] = !listed && source != InvalidOffset ? ctx.SrcFaceSharpness(job)[source] : uchar(0);
    const uint source_face = !listed && source != InvalidOffset ? ctx.SrcFaceDomain(job).Handle(source) : InvalidOffset;
    TopoCopyAttributes(ctx, job, AttributeDomain::Face, ctx.DstFaceDomain(job).Handle(fd), source_face);
    if (job.HoleAttribute != InvalidOffset && source != InvalidOffset && TopoBoundaryHole(ctx, job, source)) {
        TopoWriteAttribute(ctx, TopoAttribute(ctx, job, job.HoleAttribute), ctx.DstFaceDomain(job).Handle(fd), uint4(1u, 0u, 0u, 0u));
    }
    if (job.FaceMarkOffset != InvalidOffset) TopoWriteOutputs(ctx, job, AttributeDomain::Face, ctx.DstFaceDomain(job).Handle(fd), ctx.Scratch()[job.FaceMarkOffset + fd]);
}

inline float3 TopoCopyNormal(TopoContext ctx, device const MeshTopologyJob &job, uint v, uint d, float3 normal) {
    if (!TopoTransformsCopies(job)) return normal;
    const uint first = ctx.Counts(job, TopoCountVertices)[v];
    const uint end = ctx.Counts(job, TopoCountVertices)[v + 1u];
    const bool kept = TopoVertexKept(ctx, job, v);
    const uint first_copy = first + uint(kept);
    uint steps = d >= first_copy && d < end ? d - first_copy + 1u : 0u;
    if (job.Op==MeshTopologyOp::ExtrudeRegion && steps && TopoRegionHasSides(ctx,job) && !(ctx.FlagVertices(job)[v]&TopoOnBoundary)) steps=job.Steps;
    if (d == first && kept && end == first + 1u && TopoRegionMoves(ctx, job) && (ctx.FlagVertices(job)[v] & TopoInRegion)) steps = job.Steps;
    const float3x3 cof = NormalTransform(job.CopyRotation.Unpack());
    for (uint step = 0u; step < steps; ++step) normal = NormalizeOrZero(cof * normal);
    return normal;
}

#include "SurfaceWeights.metal"

// Preserve the generator's vertex order and UVs while only dimensions change.
kernel void PrimitivePoints(JOB_TABLE_ARGS(PrimitivePointsJob)) {
    JOB_THREAD(pc, d);
    if (d >= pc.Count) return;
    const float3 size = float3(pc.Size);
    const uint n = pc.Slices;
    float3 p;
    if (pc.Form == PrimitiveForm::Box) {
        p = size * float3((d + 1) & 2 ? 1 : -1, d & 2 ? 1 : -1, d & 4 ? 1 : -1);
    } else if (pc.Form == PrimitiveForm::Plane) {
        p = size * float3(2.f * (d % (n + 1)) / n - 1.f, 0.f, 1.f - 2.f * (d / (n + 1)) / pc.Rows);
    } else {
        float r, y;
        uint i;
        if (pc.Form == PrimitiveForm::Cylinder) {
            bool top = d >= n && d < 2 * n;
            i = d % n;
            r = d >= 2 * n || (d == n && !size.z) ? 0.f : top ? size.z :
                                                                size.x;
            y = ((d >= 2 * n ? d != 2 * n : top) ? .5f : -.5f) * size.y;
        } else {
            const bool pole = d == 0 || d + 1 == pc.Count;
            const uint row = d ? (d - 1) / n : 0;
            i = d ? (d - 1) % n : 0;
            if (pc.Form == PrimitiveForm::Sphere) {
                const float a = float(row + 1) / pc.Rows;
                r = pole ? 0.f : size.x * sinpi(a);
                y = size.x * (pole ? (d ? -1.f : 1.f) : cospi(a));
            } else {
                const bool top = pole ? d == 0 : row < pc.Rows;
                const float m = size.y > 0.f ? (size.x - size.z) / size.y : 0.f;
                const float scale = sqrt(1.f + m * m);
                const float mid = .5f - atan(m) * M_1_PI_F;
                const float a = top ? mid * float(row + 1) / pc.Rows : mid + (1.f - mid) * float(row - pc.Rows) / pc.Rows;
                const float radius = top ? size.z : size.x;
                r = pole ? 0.f : radius * scale * sinpi(a);
                y = (top ? .5f : -.5f) * size.y + radius * ((pole ? (top ? 1.f : -1.f) : cospi(a)) * scale - m);
            }
        }
        float u = 2.f * i / n;
        p = float3(r * cospi(u), y, r * sinpi(u));
    }
    const uint at = HandleAddress<MeshElementBlockSize>(b, pc.Table, d);
    BindlessBufferMutable(Vertex, b, pc.Slot)[at].Position = pc.Rotation.Unpack() * p;
}

kernel void RefinePoints(JOB_TABLE_ARGS(RefinePointsJob)) {
    JOB_THREAD(pc,d);
    if (d >= pc.Count) return;
    const SurfaceWeights weights{BindlessBuffer(uint,b,pc.Weights.Slot) + pc.Weights.Offset, pc.Count};
    if (!weights.Live(d)) return;
    device const packed_float3 *src = reinterpret_cast<device const packed_float3 *>(BindlessBuffer(uint,b,pc.Input.Slot)+pc.Input.Offset);
    const uint at = pc.Table.Slot == InvalidSlot ? d : Resolve<MeshElementBlockSize>(BindlessBuffer(uint,b,pc.Table.Slot)+pc.Table.Offset,d);
    reinterpret_cast<device packed_float3 *>(BindlessBufferMutable(uint,b,pc.Output.Slot)+pc.Output.Offset)[at] = weights.Evaluate(d,[&](uint v) {
        const uint address = pc.InputTable.Slot == InvalidSlot ? v : HandleAddress<MeshElementBlockSize>(b,pc.InputTable,v);
        return ShapePosition(b, pc.Shape, v, float3(src[address]));
    });
}

kernel void TopologyGatherVertices(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(d);
    if (d >= job.DstVertexCount) return;
    device const uint *map=ctx.VertexMap(job)+TopoVertexMapWords*d;
    const TopoSources sources = TopoSourcesOf(ctx, job, map);
    if (job.Control.Span && d < job.SrcVertexCount) {
        const auto control = job.Control;
        const uint h = ctx.SrcVertexDomain(job).Handle(d);
        BindlessBufferMutable(Vertex,bindless,control.Positions.Slot)[control.Positions.Offset+h] = ctx.SrcVertices(job)[d];
        for (uint g=0u; g<job.SkinGroups; ++g)
            BindlessBufferMutable(BoneDeformVertex,bindless,control.Skin.Slot)[LayerEntryIndex(control.Skin,h,g,job.SkinGroups)] = ctx.SrcBoneDeform(job,d,g);
        for (uint t=0u; t<job.MorphTargetCount; ++t)
            BindlessBufferMutable(MorphTargetVertex,bindless,control.Morph.Slot)[LayerEntryIndex(control.Morph,h,t,job.MorphTargetCount)] = ctx.SrcMorphTarget(job,d,t);
    }
    if(job.Stencil.Slot!=InvalidSlot) {
        device packed_uint2 *weights=reinterpret_cast<device packed_uint2 *>(BindlessBufferMutable(uint,bindless,job.Stencil.Slot)+job.Stencil.Offset);
        // The ordinal table ends immediately before the stencil headers, in reverse order.
        if (d < job.SrcVertexCount) BindlessBufferMutable(uint,bindless,job.Stencil.Slot)[job.Stencil.Offset-1u-d] = ctx.SrcVertexDomain(job).Handle(d);
        weights[ctx.DstVertexDomain(job).Handle(d)] = map[0]==TopoProvenanceMap ? uint2(map[1],map[2]|0x80000000u) : uint2(map[0],map[4]?map[1]:map[0]);
    }
    const uint first = sources.Source(0u);
    // A vertex map's sources are all one side's vertices, or all appended vertices.
    const bool second = ctx.SecondVertex(job, first);
    const uint source_count = job.SrcVertexCount + job.Src2Counts[0], layers = job.SourceLayers >> 16u;
    bool hidden=true;
    for (uint k = 0u; k < sources.Count; ++k) {
        if (sources.Weight(k) == 0.f) continue;
        const uint v = sources.Source(k);
        hidden = hidden && v < source_count && ctx.Selected({pc.Source.VertexHiddenSlot, 0u}, ctx.SrcAddress(job, 0u, ctx.SrcVertexDomain(job).Handle(v)));
    }
    ctx.Select({pc.Destination.VertexHiddenSlot,0u},ctx.DstAddress(job,0u,ctx.DstVertexDomain(job).Handle(d)),hidden);
    if (hidden) ctx.SelectDstVertex(job,d,false);
    float3 first_direction = float3(0.f), second_direction = float3(0.f);
    bool displaced = false, moved = false;
    if (job.Op != MeshTopologyOp::MergeCollapse || !ctx.SrcSelectedVertex(job, first)) {
        const auto src = ctx.SrcVertices(job);
        const bool merged = TopologyIsMerge(job.Op) && first == job.TargetVertex;
        const float3 base = merged ? float3(job.TargetPosition) : sources.Blend([&](uint v) {
            float3 p = src[v].Position;
            if (job.Control.PreviewLayer != InvalidOffset) p += float3(ctx.SrcMorphTarget(job,v,job.Control.PreviewLayer).PositionDelta);
            return p;
        });
        float3 position = base;
        float first_scalar = 0.f, second_scalar = 0.f;
        if (job.Op == MeshTopologyOp::InsetRegion) {
            const float3 in_a = float3(*ctx.Inward(job, d, 0u)), in_b = float3(*ctx.Inward(job, d, 1u));
            const bool has_a = dot(in_a, in_a) > 0.f, has_b = dot(in_b, in_b) > 0.f;
            if (has_a || has_b) {
                const float3 sum = in_a + in_b;
                const float scale = has_a && has_b ? ((job.Flags & TopologyFlagEvenOffset) != 0u ? 1.f / max(1.f + dot(in_a, in_b), 1e-4f) : 0.5f) : 1.f;
                first_direction = sum * scale;
                second_direction = float3(ctx.SrcVertexNormals(job)[first]);
            }
        } else if (job.Op == MeshTopologyOp::InsetIndividual) {
            first_direction = float3(*ctx.Inward(job, d, 0u));
            second_direction = float3(*ctx.Inward(job, d, 1u));
        } else if (job.Op==MeshTopologyOp::Decimate) {
            position=float3(*ctx.Inward(job,first,0u));
        } else if (TopologyPlaces(job.Op)) {
            first_direction = float3(*ctx.Inward(job, d, 0u));
            // Use Param0 for displacement or one for directions already scaled by linked Param0.
            first_scalar = job.Param0Attribute.ValuesSlot == InvalidSlot ? job.Param0 : 1.f;
        } else if (TopologyDisplaces(job.Op, job.Flags)) {
            position += float3(*ctx.Inward(job, d, 0u));
        }
        if (job.Op == MeshTopologyOp::InsetRegion || job.Op == MeshTopologyOp::InsetIndividual) {
            first_scalar = TopoParam0Vertex(ctx, job, first);
            second_scalar = TopoParamAt(ctx, job.Param1Attribute, job.Param1, ctx.SrcVertexDomain(job).Handle(first));
        }
        displaced = any(first_direction != 0.f) || any(second_direction != 0.f);
        moved = displaced && (first_scalar != 0.f || second_scalar != 0.f || (job.Flags & TopologyFlagPlacedMove) != 0u);
        if (displaced && job.PlacementMark.ValuesSlot == InvalidSlot) position = PlaceVertex(base, first_direction, first_scalar, second_direction, second_scalar);
        if (job.Op == MeshTopologyOp::Subdivide && (job.Flags & TopologyFlagPlaneCuts) && ctx.PlaneSide(job, position) == PlaneSideKind::On) position -= ctx.PlaneDistance(job, position) * float3(job.PlaneNormal);
        ctx.DstVertices(job)[d].Position = position;
    }
    if (job.DstFaceCount == 0u) {
        const auto src = ctx.SrcVertexNormals(job);
        float3 normal = sources.Blend([&](uint v) { return float3(src[v]); });
        if (sources.Blended) normal = NormalizeOrZero(normal);
        normal = TopoCopyNormal(ctx, job, first, d, normal);
        BindlessBufferMutable(packed_float3, bindless, pc.Destination.BaseVertexNormalSlot)[ctx.DstAddress(job,0u,ctx.DstVertexDomain(job).Handle(d))] = packed_float3(normal);
    }
    if (job.VertexAttributes & MeshAttributeBit_Color0) {
        ctx.SetDstVertexColor(job, d, layers & MeshAttributeBit_Color0 ? sources.Blend([&](uint v) { return ctx.SrcVertexColor(job, v); }) : float4(1.f));
    }
    const uint nearest = sources.Nearest();
    if (job.HasVertexPrimitives&2u) {
        const auto from=job.SrcLayers.VertexPrimitives,to=job.DstLayers.VertexPrimitives;
        const uint primitive=(job.HasVertexPrimitives&1u) ? BindlessBuffer(uint,bindless,from.Slot)[from.Offset+ctx.SrcVertexDomain(job).Handle(nearest)] : 0u;
        BindlessBufferMutable(uint,bindless,to.Slot)[to.Offset+ctx.DstVertexDomain(job).Handle(d)]=
            job.PrimitiveWork.Storage.Slot!=InvalidSlot ? WorkRank(bindless,job.PrimitiveWork,primitive) : primitive;
    }
    const bool propagate = !job.Control.Span && job.Control.PreviewLayer == InvalidOffset;
    if (propagate) for (uint g = 0u; g < job.SkinGroups; ++g) {
        ctx.SetDstSkin(job,d,g,second ? BoneDeformVertex{} : ctx.SrcBoneDeform(job,nearest,g));
    }
    if (propagate && job.MorphTargetCount) {
        for (uint k = 0u; k < job.MorphTargetCount; ++k) {
            if (second) {
                ctx.SetDstMorphTarget(job,d,k,MorphTargetVertex{});
                continue;
            }
            const MorphTargetVertex value{
                .PositionDelta = sources.Blend([&](uint v) { return float3(ctx.SrcMorphTarget(job, v, k).PositionDelta); }),
                .NormalDelta = sources.Blend([&](uint v) { return float3(ctx.SrcMorphTarget(job, v, k).NormalDelta); }),
            };
            ctx.SetDstMorphTarget(job,d,k,value);
        }
    }
    const uint2 vertices = TopoAttributeRun(job, AttributeDomain::Vertex);
    for (uint i = vertices.x; i < vertices.y; ++i) {
        const TopologyAttribute attribute = TopoAttribute(ctx, job, i);
        auto inputs=sources;
        if(attribute.Interpolation==SurfaceInterpolation::Varying) {
            if(d<job.SrcVertexCount) inputs=TopoSources::Single(d);
            else if(map[0]==TopoProvenanceMap && map[3]==InvalidOffset)
                inputs=TopoSources{2u,true,0u,uint4(sources.Source(0u),sources.Source(1u),0u,0u),float4(.5f,.5f,0.f,0.f),nullptr};
        }
        const uint4 value = TopoBlendAttribute(attribute, inputs, [&](uint v) { return TopoReadAttribute(ctx, attribute, v < source_count ? ctx.SrcVertexDomain(job).Handle(v) : InvalidOffset); });
        TopoWriteAttribute(ctx, attribute, ctx.DstVertexDomain(job).Handle(d), value);
    }
    // Emit vertex points first and decay their sharpness while keeping new vertices smooth.
    if (job.CreaseVertexAttribute != InvalidOffset) {
        const float original = d < job.SrcVertexCount ? TopoCreaseAt(ctx, job, job.CreaseVertexAttribute, ctx.SrcVertexDomain(job).Handle(d)) : 0.f;
        const float sharpness = job.Flags & TopologyFlagLimit ? original : TopoChildSharpness(original);
        TopoWriteAttribute(ctx, TopoAttribute(ctx, job, job.CreaseVertexAttribute), ctx.DstVertexDomain(job).Handle(d), uint4(as_type<uint>(sharpness), 0u, 0u, 0u));
    }
    if (job.VertexMarkOffset != InvalidOffset) TopoWriteOutputs(ctx, job, AttributeDomain::Vertex, ctx.DstVertexDomain(job).Handle(d), ctx.Scratch()[job.VertexMarkOffset + d]);
    if (job.PlacedOffset != InvalidOffset) ctx.Scratch()[job.PlacedOffset + d] = uint(moved);
    // Write placement attributes after transferring attributes to avoid overwriting them.
    if (job.PlacementMark.ValuesSlot != InvalidSlot) {
        const uint handle = ctx.DstVertexDomain(job).Handle(d);
        WriteNamedAttribute(bindless, job.PlacementFirst, AttributeType::Vec3, handle, as_type<uint4>(float4(first_direction, 0.f)));
        WriteNamedAttribute(bindless, job.PlacementSecond, AttributeType::Vec3, handle, as_type<uint4>(float4(second_direction, 0.f)));
        WriteNamedAttribute(bindless, job.PlacementMark, AttributeType::Bool, handle, uint4(displaced ? 1u : 0u));
    }
}

// Whether the face of output corner `h` keeps the tangents its corners blend from their sources.
// Preserve authored tangents only when each corner remains at its source vertex with the same texture coordinates.
// Derive tangents at render time for moved, smoothly subdivided and new faces.
inline bool TopoFaceKeepsTangents(TopoContext ctx, device const MeshTopologyJob &job, device const Vertex *vertices, uint h) {
    // A job with a second source keeps the tangents its corners blend.
    if (job.Src2Counts[0] != 0u) return true;
    if (job.Op == MeshTopologyOp::Subdivide && (job.Flags & (TopologyFlagSurface | TopologyFlagBezier))) return false;
    if (job.Op == MeshTopologyOp::AddPrimitives && ctx.CornerProvenance(job)[h].y >= job.SrcFaceCount) return false;
    const uint2 loop = ctx.Dst(job).FaceHalfedges(ctx.DstHalfedgeFaces(job)[h]) - job.DstCornerOffset;
    for (uint c = loop.x; c < loop.y; ++c) {
        if (job.PlacedOffset != InvalidOffset && ctx.Scratch()[job.PlacedOffset + ctx.CornerProvenance(job)[c].x] != 0u) return false;
        device const uint *map = ctx.CornerMap(job) + TopoCornerMapWords * c;
        if (map[0] == InvalidOffset) return false;
        if (map[0] == TopoProvenanceMap) continue;
        // Test movement only for exact source corners because interpolated corners remain on the source face.
        const float s = as_type<float>(map[4]), t = as_type<float>(map[5]);
        if ((s != 0.f && s != 1.f) || (t != 0.f && t != 1.f)) continue;
        const uint source = map[t == 0.f ? (s == 0.f ? 0u : 1u) : (s == 0.f ? 3u : 2u)];
        if (any(ctx.SrcPosition(job, ctx.SrcCorners(job)[source]) != float3(vertices[ctx.DstAddress(job, 0u, ctx.DstCorners(job)[c])].Position))) return false;
    }
    return true;
}

kernel void TopologyGatherCorners(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(h);
    const uint2 corners = TopoAttributeRun(job, AttributeDomain::Corner);
    if (h >= job.DstHalfedgeCount || (job.CornerAttributes == 0u && corners.x == corners.y)) return;
    if (ctx.DstHalfedgeFaces(job)[h] == InvalidOffset || ctx.CornerMap(job)[TopoCornerMapWords*h]==InvalidOffset) {
        if (job.CornerAttributes & MeshAttributeBit_Tangent) ctx.SetDstCornerTangent(job,h,float4(0));
        if (job.CornerAttributes & MeshAttributeBit_Color0) ctx.SetDstCornerColor(job,h,float4(1));
        for (uint set=0u;set<4u;++set)
            if (job.CornerAttributes & (MeshAttributeBit_TexCoord0 << set)) ctx.SetDstCornerUv(job,set,h,float2(0));
        TopoCopyAttributes(ctx, job, AttributeDomain::Corner, job.DstCornerOffset + h, InvalidOffset);
        return;
    }
    TopoSources sources = TopoSourcesOf(ctx, job, ctx.CornerMap(job) + TopoCornerMapWords * h);
    if (job.Op==MeshTopologyOp::Decimate) {
        const uint root=ctx.VertexTargets(job)[ctx.SrcCorners(job)[sources.Source(0u)]];
        // Corners at a collapsed vertex all take its first face corner's attributes, which are continuous there.
        if (ctx.FlagVertices(job)[root]&TopoListed) {
            const uint corner=ctx.SrcFaceCornerAt(job,root);
            if (corner!=InvalidOffset) sources = TopoSources::Single(corner);
        }
    }
    const uint layers = job.SourceLayers;
    if (job.CornerAttributes & MeshAttributeBit_Tangent) {
        const bool keeps = (layers & MeshAttributeBit_Tangent) && TopoFaceKeepsTangents(ctx, job, BindlessBuffer(Vertex, bindless, pc.Destination.VertexSlot), h);
        ctx.SetDstCornerTangent(job, h, keeps ? sources.Blend([&](uint a) { return ctx.SrcCornerTangent(job, a); }) : float4(0.f));
    }
    // A subdivision short of linear corner values smooths each blended layer across the faces where its values are continuous.
    device const uint *map = ctx.CornerMap(job) + TopoCornerMapWords * h;
    const bool surface=job.Op==MeshTopologyOp::Subdivide && (job.Flags&TopologyFlagSurface) && !(job.Flags&TopologyFlagBilinear);
    const bool smooths=surface && TopoFaceVarying(job)!=uint(FaceVaryingInterpolation::All);
    const auto smooth=[&](uint i){
        const auto mode=job.Interpolation[i];
        return mode==SurfaceInterpolation::Vertex ? surface : smooths && (mode==SurfaceInterpolation::Automatic || mode==SurfaceInterpolation::FaceVarying);
    };
    if (job.CornerAttributes & MeshAttributeBit_Color0) {
        const auto color = [&](uint a) { return ctx.SrcCornerColor(job, a); };
        float4 result(1.f);
        if(layers & MeshAttributeBit_Color0) {
            const auto rgb=[&](uint a){return color(a).xyz;};
            const auto alpha=[&](uint a){return color(a).w;};
            result.xyz=smooth(4u)?TopoFaceVaryingValue(ctx,job,map,job.CornerIndices[4],rgb,job.Interpolation[4] == SurfaceInterpolation::Vertex):sources.Blend(rgb);
            result.w=smooth(5u)?TopoFaceVaryingValue(ctx,job,map,job.CornerIndices[5],alpha,job.Interpolation[5] == SurfaceInterpolation::Vertex):sources.Blend(alpha);
        }
        ctx.SetDstCornerColor(job,h,result);
    }
    for (uint set = 0u; set < 4u; ++set)
        if (job.CornerAttributes & (MeshAttributeBit_TexCoord0 << set)) {
            const auto uv = [&](uint a) { return ctx.SrcCornerUv(job, set, a); };
            ctx.SetDstCornerUv(job, set, h, !(layers & (MeshAttributeBit_TexCoord0 << set)) ? float2(0.f) : smooth(set) ? TopoFaceVaryingValue(ctx, job, map,job.CornerIndices[set],uv,job.Interpolation[set] == SurfaceInterpolation::Vertex) : sources.Blend(uv));
        }
    for (uint i = corners.x; i < corners.y; ++i) {
        const TopologyAttribute attribute = TopoAttribute(ctx, job, i);
        const auto read = [&](uint corner) { return TopoReadAttribute(ctx, attribute, corner); };
        const bool blends = attribute.Type != AttributeType::Int && attribute.Type != AttributeType::Bool;
        const uint4 value = attribute.IsIndex ? uint4(TopoChildIndex(ctx,job,map,attribute.Source)) : smooths && blends ? as_type<uint4>(TopoFaceVaryingValue(ctx, job, map,attribute.Indices, [&](uint corner) { return as_type<float4>(read(corner)); })) : TopoBlendAttribute(attribute, sources, read);
        TopoWriteAttribute(ctx, attribute, job.DstCornerOffset + h, value);
    }
}

inline CornerNormalFrame TopoCornerFrame(TopoContext ctx, constant MeshTopologyArenas &arenas, ConnectivityView conn, uint h, float3 normal) {
    const auto position = [&](uint corner) {
        return float3(BindlessBuffer(Vertex,ctx.B, arenas.VertexSlot)[conn.VertexAddress(conn.VertexOf(corner))].Position);
    };
    return ComputeCornerFrame(normal, position(h), position(conn.Next(h)), position(conn.Previous(h)));
}

kernel void TopologyCustomNormals(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(d);
    if (!(job.CornerAttributes & MeshAttributeBit_Normal)) return;
    device packed_float2 *custom_normals = BindlessBufferMutable(packed_float2, bindless, job.DstLayers.CustomNormals.Slot) + job.DstLayers.CustomNormals.Offset;
    if (d < job.RetainedNormalCornerCount) {
        const uint h = WorkGroupElement(bindless,job.RetainedNormalCorners,d);
        if (ctx.Src(job).HalfedgeFace(h) != InvalidOffset && WorkRank(bindless,job.SrcHalfedgeWork,h) == InvalidOffset) {
            const float2 offset = CustomNormalOffset(bindless,job.SrcLayers.CustomNormals,h);
            if (offset.x >= 0.f) {
                const float3 before = TopoDerivedCornerNormal(ctx,pc.Source,job.SrcLayers,ctx.Src(job),h);
                const float3 normal = DecodeNormalOffset(offset,TopoCornerFrame(ctx,pc.Source,ctx.Src(job),h,before));
                const float3 after = TopoDerivedCornerNormal(ctx,pc.Destination,job.DstLayers,ctx.Dst(job),h);
                const float2 result = EncodeNormalOffset(normal,TopoCornerFrame(ctx,pc.Destination,ctx.Dst(job),h,after));
                custom_normals[h] = result;
            }
        }
    }
    if (d >= job.DstHalfedgeCount) return;
    if (ctx.DstHalfedgeFaces(job)[d] == InvalidOffset) {
        const uint h=job.DstCornerOffset+d;
        custom_normals[h] = DerivedNormalOffset;
        return;
    }
    const TopoSources sources = TopoSourcesOf(ctx, job, ctx.CornerMap(job) + TopoCornerMapWords * d);
    const auto src = ctx.Src(job);
    const auto dst = ctx.Dst(job);
    float3 normal = float3(0);
    bool authored = false;
    const bool authored_source = (job.SourceLayers & MeshAttributeBit_Normal) != 0u;
    for (uint k = 0u; k < sources.Count; ++k) {
        const float weight = sources.Weight(k);
        if (weight == 0.f) continue;
        const uint h = sources.Source(k);
        if (h == InvalidOffset || src.HalfedgeFace(h) == InvalidOffset) continue;
        const float2 offset = authored_source ? CustomNormalOffset(bindless, job.SrcLayers.CustomNormals, h) : DerivedNormalOffset;
        float3 n = TopoDerivedCornerNormal(ctx, pc.Source, job.SrcLayers, src, h);
        if (offset.x >= 0.f) {
            authored = true;
            n = DecodeNormalOffset(offset, TopoCornerFrame(ctx, pc.Source, src, h, n));
        }
        normal += weight * n;
    }
    const uint hd = job.DstCornerOffset + d;
    float2 result = DerivedNormalOffset;
    if (authored && dot(normal, normal) > 1e-20f) {
        normal = TopoCopyNormal(ctx, job, ctx.SrcCorners(job)[sources.Source(0u)], ctx.CornerProvenance(job)[d].x, normal);
        const uint fd = ctx.CornerProvenance(job)[d].y;
        const uint f = ctx.FaceMap(job)[fd];
        if (job.Op == MeshTopologyOp::Boolean && BooleanOperation(uint(job.Param0)) == BooleanOperation::Difference && ctx.SecondFace(job, f)) normal = -normal;
        if (f != InvalidOffset && ctx.SrcSelectedFace(job, f)) {
            if (job.Op == MeshTopologyOp::FlipNormals) normal = -normal;
            else if (job.Op==MeshTopologyOp::ExtrudeRegion) {
                const uint entry=ctx.FaceEntry(job,f);
                const uint first=ctx.Counts(job,TopoCountFaces)[entry], end=ctx.Counts(job,TopoCountFaces)[entry+1u];
                if (fd>=first && fd+1u<end) normal=-normal;
            }
            else if (job.Op == MeshTopologyOp::Solidify && TopoRegionDuplicates(ctx, job)) {
                const uint first = ctx.Counts(job, TopoCountFaces)[ctx.FaceEntry(job, f)];
                if (fd > first && fd - first <= job.Steps) normal = -normal;
            }
        }
        normal = NormalizeOrZero(normal);
        if (dot(normal, normal) > 0.f) {
            result = EncodeNormalOffset(normal, TopoCornerFrame(ctx, pc.Destination, dst, hd, TopoDerivedCornerNormal(ctx, pc.Destination, job.DstLayers, dst, hd)));
        }
    }
    custom_normals[hd] = result;
}


// Transfers edge sharpness, visibility and selection through the corner map once output connectivity has assigned edge indices.
kernel void TopologyEdgeAttributes(TOPOLOGY_ARGS) {
    TOPOLOGY_THREAD(hd);
    if (hd >= job.DstHalfedgeCount) return;
    const auto dst = ctx.Dst(job);
    if (!dst.EdgeFirst(job.DstCornerOffset + hd)) return;
    const uint e = dst.Edge(job.DstCornerOffset + hd);
    const uint source = ctx.CornerEdgeSource(job, hd);
    const uint source_index = source != InvalidOffset ? ctx.SrcEdge(job, source) : InvalidOffset;
    const uint source_edge = source != InvalidOffset ? ctx.SrcEdgeDomain(job).Handle(source_index) : InvalidOffset;
    ctx.DstEdgeSharpness(job)[e] = source != InvalidOffset ? ctx.SrcEdgeSharpness(job)[source_index] : uchar(0);
    TopoCopyAttributes(ctx, job, AttributeDomain::Edge, e, source_edge);
    // A subdivision's halves of a source edge lower its sharpness, and its new edges are smooth.
    if (job.CreaseEdgeAttribute != InvalidOffset) {
        const float source_sharpness = TopoCreaseAt(ctx, job, job.CreaseEdgeAttribute, source_edge);
        const float sharpness = job.Flags & TopologyFlagLimit ? source_sharpness : TopoChildSharpness(source_sharpness);
        if (sharpness >= 10.f) ctx.DstEdgeSharpness(job)[e] = 1u;
        TopoWriteAttribute(ctx, TopoAttribute(ctx, job, job.CreaseEdgeAttribute), e, uint4(as_type<uint>(sharpness), 0u, 0u, 0u));
    }
    // An edge is in an output's set when either of its corners is.
    // A boolean's corners mark the second operand's faces, and its edges between the two operands' faces are its intersection.
    if (job.OutputDomains != NoTopologyOutputs) {
        const uint opposite = dst.Opposite(job.DstCornerOffset + hd) - job.DstCornerOffset;
        const bool paired = opposite < job.DstHalfedgeCount;
        const uint marks = ctx.CornerMarks(job, hd), other = paired ? ctx.CornerMarks(job, opposite) : 0u;
        TopoWriteOutputs(ctx, job, AttributeDomain::Edge, e, job.Op != MeshTopologyOp::Boolean ? marks | other : paired ? (marks ^ other) & 1u : 0u);
    }
    const bool hidden=source!=InvalidOffset && ctx.Selected({pc.Source.EdgeHiddenSlot,0u},ctx.SrcAddress(job,3u,source_edge));
    ctx.Select({pc.Destination.EdgeHiddenSlot,0u},ctx.DstAddress(job,3u,e),hidden);
    ctx.SelectDstEdge(job, e, !hidden && ctx.CornerSelected(job, hd));
}
