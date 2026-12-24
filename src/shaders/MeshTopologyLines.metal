#pragma once
// Store adjacent line corners in end-then-start order to match the source.
// A joining operator keeps one line per pair of ends.
#include "MeshTopologyBevel.metal"
#include "MeshTopologySubdivide.metal"

struct TopoLine {
    uint From, To;
    bool Kept;
};

// A dissolve chain's far end: the first kept vertex past a removed one, and the representative corner of the chain's last line there.
struct TopoLineEnd {
    uint Vertex, Corner;
};

inline bool TopoLineJoins(device const MeshTopologyJob &job) { return TopologyJoinsLines(job.Op); }
inline uint2 TopoLineKey(TopoLine line) { return uint2(min(line.From, line.To), max(line.From, line.To)); }
inline uint TopoLineHash(uint2 key) { return TopoCellHash(int3(int(key.x), int(key.y), 0)); }

// Records each kept corner's preceding kept corner around a dissolved boundary.
inline void TopoDissolveBoundary(TopoContext ctx, device const MeshTopologyJob &job, uint f) {
    const uint start=TopoLoopStart(ctx,job,f);
    if (start==InvalidOffset) return;
    uint h=start,first=InvalidOffset,previous=InvalidOffset;
    do {
        if (TopoCornerKept(ctx,job,h)) {
            if (first==InvalidOffset) first=h;
            ctx.DissolvePrevious(job)[h]=previous;
            previous=h;
            ctx.FlagHalfedges(job)[h]|=TopoSurfaceEdge;
        }
        h=TopoNextBoundary(ctx,job,h);
    } while (h!=start);
    ctx.DissolvePrevious(job)[first]=previous;
}

// Calls `visit` with the vertex across each edge that remains at `v` and the edge's halfedge.
template<typename Visit> inline void TopoRemainingNeighbors(TopoContext ctx,device const MeshTopologyJob &job,uint v,Visit visit) {
    const auto src=ctx.Src(job);
    const uint handle=ctx.SrcVertexDomain(job).Handle(v);
    for (const auto item:src.Fan(handle)) {
        const uint2 sides=uint2(item.x,item.y==InvalidOffset ? InvalidOffset : src.Next(item.x,item.y));
        for (uint k=0u;k<2u;++k) {
            const uint h=sides[k];
            if (h==InvalidOffset || (item.y!=InvalidOffset && !src.EdgeFirst(h))) continue;
            // An edge outside the edit core has no flags and remains.
            if (ctx.SrcHalfedgeDomain(job).Index(h)!=InvalidOffset && TopoEdgeDissolved(ctx,job,h)) continue;
            const uint n=ctx.SrcVertexDomain(job).Index(src.OtherEnd(h,handle));
            if (n!=InvalidOffset) visit(n,h);
        }
    }
}

// Walks from the removed vertex `v`, entered through its corner `h`, along the lines of removed vertices to the first kept vertex.
// A chain that closes on itself has no end.
inline TopoLineEnd TopoLineChainEnd(TopoContext ctx, device const MeshTopologyJob &job, uint v, uint h) {
    const auto src = ctx.Src(job);
    uint edge = src.Edge(h);
    for (uint step = 0u; step < job.SrcEdgeCount; ++step) {
        uint next = InvalidOffset, next_edge = InvalidOffset;
        TopoRemainingNeighbors(ctx, job, v, [&](uint n, uint out) {
            if (src.Edge(out) != edge) next = n, next_edge = src.Edge(out);
        });
        if (next == InvalidOffset) break;
        v = next;
        edge = next_edge;
        if (!TopoVertexRemoved(ctx, job, v)) return {v, src.EdgeHalfedge(edge)};
    }
    return {InvalidOffset, InvalidOffset};
}

// A dissolve removes a vertex left with two edges by replacing its chain, the run of such vertices between two others, with fewer edges.
struct TopoChainWork {
    device packed_uint2 *Neighbors;
    device uint *Queue;
    // The vertex after `at` on a walk that came from `from`, or `at` itself where the chain ends
    uint Next(uint at,uint from) const {
        const uint2 links=uint2(Neighbors[at]);
        return links.x==InvalidOffset ? at : links.x==from ? links.y : links.x;
    }
};
inline TopoChainWork TopoChains(TopoContext ctx,device const MeshTopologyJob &job) {
    device uint *base=ctx.Scratch()+job.FaceLoopOffset+(job.SrcFaceCount ? job.SrcHalfedgeCount : 0u);
    return {reinterpret_cast<device packed_uint2 *>(base),base+2u*job.SrcVertexCount};
}

inline bool TopoChainsAngled(device const MeshTopologyJob &job) { return job.Op==MeshTopologyOp::DissolveLimited && !(job.Flags&TopologyFlagAllBoundaries); }

// Links a vertex that the dissolve may remove across its two remaining edges, and clears its mark, which its chain's root restores.
inline void TopoLinkChain(TopoContext ctx,device const MeshTopologyJob &job,uint v) {
    uint2 neighbors=uint2(InvalidOffset);
    if (TopoRemainingEdges(ctx,job,v)==2u && (ctx.FlagVertices(job)[v]&TopoDissolvable)) {
        ctx.FlagVertices(job)[v]&=~TopoDissolvable;
        TopoRemainingNeighbors(ctx,job,v,[&](uint n,uint) { neighbors=uint2(neighbors.y,n); });
    }
    TopoChains(ctx,job).Neighbors[v]=packed_uint2(neighbors);
}

// Whether an edge that remains at `a`, or a chain there, leads to `b`, counting more than the one chain between them.
inline bool TopoChainEndsJoined(TopoContext ctx,device const MeshTopologyJob &job,uint a,uint b) {
    const auto work=TopoChains(ctx,job);
    uint paths=0u;
    TopoRemainingNeighbors(ctx,job,a,[&](uint n,uint) {
        uint from=a;
        for (uint step=0u;step<job.SrcVertexCount && paths<2u;++step) {
            const uint next=work.Next(n,from);
            if (next==n) break;
            from=n;
            n=next;
        }
        paths+=uint(n==b);
    });
    return paths>1u;
}

// Marks each chain's least vertex as its root, and stores there how many vertices stay so that the replacing edges are new and join different vertices:
// three of a closed chain, two where one vertex is at both ends, and one where another edge or chain joins the ends.
// Without an angle limit a chain's vertices stay or go together, so a chain that keeps any has no root.
inline void TopoRootChain(TopoContext ctx,device const MeshTopologyJob &job,uint v) {
    const auto work=TopoChains(ctx,job);
    uint2 from=uint2(v),at=uint2(work.Neighbors[v]);
    if (at.x==InvalidOffset) return;
    for (uint step=0u;step<job.SrcVertexCount && at.x!=v;++step) {
        const uint2 next=uint2(work.Next(at.x,from.x),work.Next(at.y,from.y));
        if (all(next==at)) break;
        if (any(next!=at && at<uint2(v))) return;
        from=at;
        at=next;
    }
    const uint keep=at.x==v ? 3u : at.x==at.y ? 2u : uint(TopoChainEndsJoined(ctx,job,at.x,at.y));
    if (keep && !TopoChainsAngled(job)) return;
    work.Queue[v]=keep;
    ctx.FlagVertices(job)[v]|=TopoChainRoot;
}

// Only the chain root removes vertices. An angle limit removes those that turn by less, each between the vertices that remain beside it.
inline void TopoSimplifyChain(TopoContext ctx,device const MeshTopologyJob &job,uint root) {
    const auto work=TopoChains(ctx,job);
    const auto flags=ctx.FlagVertices(job);
    if (!(flags[root]&TopoChainRoot)) return;
    const uint keep=work.Queue[root];
    uint head=InvalidOffset,tail=InvalidOffset,left=0u;
    const auto enqueue=[&](uint v) {
        if (work.Neighbors[v][0]==InvalidOffset || (flags[v]&(TopoChainQueued|TopoDissolvable))) return;
        flags[v]|=TopoChainQueued;
        work.Queue[v]=InvalidOffset;
        if (tail!=InvalidOffset) work.Queue[tail]=v;
        else head=v;
        tail=v;
    };
    enqueue(root);
    // Discover the component before changing any links, including closed wires.
    for (uint v=head;v!=InvalidOffset;v=work.Queue[v]) {
        const uint2 neighbors=uint2(work.Neighbors[v]);
        enqueue(neighbors.x); enqueue(neighbors.y);
        ++left;
    }
    const float limit=-cos(job.Param0);
    while (head!=InvalidOffset && left>keep) {
        const uint v=head;
        head=work.Queue[v]; if (head==InvalidOffset) tail=InvalidOffset;
        flags[v]&=~TopoChainQueued;
        const uint2 neighbors=uint2(work.Neighbors[v]);
        if (TopoChainsAngled(job)) {
            const float3 p=ctx.SrcPosition(job,v),a=ctx.SrcPosition(job,neighbors.x)-p,b=ctx.SrcPosition(job,neighbors.y)-p;
            const float product=length_squared(a)*length_squared(b);
            if (product<=0.f || dot(a,b)>=limit*sqrt(product)) continue;
        }
        flags[v]|=TopoDissolvable;
        --left;
        for (uint k=0u;k<2u;++k) {
            const uint n=neighbors[k],other=neighbors[1u-k];
            if (work.Neighbors[n][0]==InvalidOffset) continue;
            const uint2 links=uint2(work.Neighbors[n]);
            work.Neighbors[n]=packed_uint2(select(links,uint2(other),links==uint2(v)));
            enqueue(n);
        }
    }
}

// A dissolve chain joins its kept ends at its lower end line.
inline TopoLine TopoLineOutput(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    const auto corners = ctx.SrcCorners(job);
    const uint pair = ctx.SrcPrev(job, h), a = corners[pair], b = corners[h];
    if (TopologyDissolvesLines(job.Op) && ctx.Src(job).HalfedgeFace(h)!=InvalidOffset) {
        const uint previous=ctx.DissolvePrevious(job)[h];
        if (previous==InvalidOffset) return {a,b,false};
        return {corners[previous],b,true};
    }
    switch (job.Op) {
        case MeshTopologyOp::KeepSelectedFaces: return {a,b,ctx.SrcSelectedEdge(job,ctx.SrcEdge(job,h))};
        // Preserve a wire edge only if both ends survive, as in Blender wireframe.
        case MeshTopologyOp::Wireframe: return {a, b, TopoVertexKept(ctx, job, a) && TopoVertexKept(ctx, job, b)};
        case MeshTopologyOp::MergeAtTarget:
        case MeshTopologyOp::MergeByDistance:
        case MeshTopologyOp::MergeCollapse:
        case MeshTopologyOp::DissolveDegenerate:
        case MeshTopologyOp::Decimate: {
            const uint from = ctx.VertexTargets(job)[a], to = ctx.VertexTargets(job)[b];
            return {from, to, from != to};
        }
        case MeshTopologyOp::DissolveVertices:
        case MeshTopologyOp::DissolveEdges:
        case MeshTopologyOp::DissolveLimited: {
            if (TopoEdgeDissolved(ctx,job,h)) return {a,b,false};
            const bool removed_a = TopoVertexRemoved(ctx, job, a), removed_b = TopoVertexRemoved(ctx, job, b);
            if (removed_a == removed_b) return {a, b, !removed_a};
            const TopoLineEnd end = removed_a ? TopoLineChainEnd(ctx, job, a, pair) : TopoLineChainEnd(ctx, job, b, h);
            const uint from = removed_a ? end.Vertex : a, to = removed_a ? b : end.Vertex;
            const auto lines = ctx.SrcHalfedgeDomain(job);
            return {from, to, end.Corner != InvalidOffset && lines.Index(h) < lines.Index(end.Corner)};
        }
        default: return {a, b, true};
    }
}

// A surviving face owns its mapped edge in preference to any coincident wire.
inline bool TopoLineSurface(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    return (TopologyIsMerge(job.Op) || TopologyDissolvesLines(job.Op)) && (ctx.FlagHalfedges(job)[h]&TopoSurfaceEdge)!=0u;
}

// Key table priority, lowest first: a surviving face edge, then the line's own unchanged edge, then a new chain or weld line.
inline uint TopoLinePriority(TopoContext ctx, device const MeshTopologyJob &job, uint h, TopoLine line) {
    if (TopoLineSurface(ctx,job,h)) return 0u;
    const auto corners=ctx.SrcCorners(job);
    return all(TopoLineKey(line)==uint2(min(corners[h],ctx.SrcFrom(job, h)),max(corners[h],ctx.SrcFrom(job, h)))) ? 1u : 2u;
}

// The key table chooses a surviving face corner, or the lowest loose-edge representative.
inline uint TopoLineRepresentative(TopoContext ctx, device const MeshTopologyJob &job, TopoLine line) {
    const uint2 key = TopoLineKey(line);
    device const uint *table = ctx.Table(job);
    uint slot = TopoLineHash(key) & job.TableMask;
    for (uint probe = 0u; probe <= job.TableMask; ++probe, slot = (slot + 1u) & job.TableMask) {
        const uint occupant = table[slot];
        if (occupant == InvalidOffset) return InvalidOffset;
        if (all(TopoLineKey(TopoLineOutput(ctx, job, ctx.SrcHalfedgeDomain(job).Handle(occupant))) == key)) return occupant;
    }
    return InvalidOffset;
}

inline bool TopoLineFirst(TopoContext ctx, device const MeshTopologyJob &job, TopoLine line, uint hi) {
    if (!TopoLineJoins(job)) return true;
    return TopoLineRepresentative(ctx,job,line)==hi && !TopoLineSurface(ctx,job,ctx.SrcHalfedgeDomain(job).Handle(hi));
}

// Whether halfedge h's edge comes out as a line of its own, from its first halfedge.
// Preserve wire edges for subdivision, face keep, bevel, edge split, wireframe and extrusion without a side.
// Every edge of a core without faces does outside an extrusion.
inline bool TopoOwnLine(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    if (TopologyExtrudesSides(job.Op)) return ctx.Src(job).HalfedgeFace(h) == InvalidOffset && !TopoHalfedgeMakesSide(ctx, job, h);
    const bool keeps_wires = job.Op == MeshTopologyOp::Subdivide || job.Op == MeshTopologyOp::KeepSelectedFaces || TopologyIsBevel(job.Op) || job.Op == MeshTopologyOp::EdgeSplit || job.Op == MeshTopologyOp::Wireframe;
    return TopoLineCore(job) || (keeps_wires && ctx.Src(job).HalfedgeFace(h) == InvalidOffset);
}

inline uint TopoLineCorners(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    if (job.Op == MeshTopologyOp::Subdivide && TopoEdgeCut(ctx, job, h)) return 2u * (TopoSubdivideCuts(job) + 1u);
    const TopoLine line = TopoLineOutput(ctx, job, h);
    return line.Kept && TopoLineFirst(ctx, job, line, ctx.SrcHalfedgeDomain(job).Index(h)) ? 2u : 0u;
}

inline void TopoEmitLine(TopoContext ctx, device const MeshTopologyJob &job, uint d, uint from, uint to, uint from_corner, uint to_corner, uint edge_source, bool selected, uint marks = 0u) {
    ctx.DstHalfedgeFaces(job)[d]=ctx.DstHalfedgeFaces(job)[d+1u]=InvalidOffset;
    const auto opposites=ctx.DstOpposites(job);
    opposites[d]=job.DstCornerOffset+d+1u; opposites[d+1u]=job.DstCornerOffset+d;
    ctx.WriteCorner(job, d, to, to_corner, to_corner, 0.f, edge_source, selected, marks);
    ctx.WriteCorner(job, d + 1u, from, from_corner, from_corner, 0.f, edge_source, selected, marks);
}

// noinline keeps the topology kernels fast to compile.
__attribute__((noinline)) void TopoScatterLine(TopoContext ctx, device const MeshTopologyJob &job, uint h, uint entry) {
    if (ctx.Span(job, TopoCountWireCorners, entry) == 0u) return;
    const uint base = ctx.WireCornerOffset(job, entry);
    device const uint *vertex_offsets = ctx.Counts(job, TopoCountVertices);
    const auto corners = ctx.SrcCorners(job);
    const uint pair = TopologyIsDissolve(job.Op) && ctx.Src(job).HalfedgeFace(h)!=InvalidOffset ? ctx.DissolvePrevious(job)[h] : ctx.SrcPrev(job,h);
    const uint from=corners[pair],to=corners[h];
    const bool selected = ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, h));
    if (TopologyCopiesSelection(job.Op)) {
        const bool own = ctx.Src(job).HalfedgeFace(h) == InvalidOffset && (job.Op != MeshTopologyOp::SplitGeometry || !selected);
        if (own) TopoEmitLine(ctx, job, base, vertex_offsets[from], vertex_offsets[to], pair, h, h, false);
        if (ctx.Span(job, TopoCountWireCorners, entry) > 2u * uint(own))
            TopoEmitLine(ctx, job, base + 2u * uint(own), vertex_offsets[from] + TopoVertexCopies(ctx, job, from),
                vertex_offsets[to] + TopoVertexCopies(ctx, job, to), pair, h, h, true, 1u);
        return;
    }
    if (job.Op == MeshTopologyOp::Subdivide && TopoEdgeCut(ctx, job, h)) {
        const uint first = vertex_offsets[entry], cuts = vertex_offsets[entry + 1u] - first;
        uint previous = vertex_offsets[from];
        for (uint i = 0u; i <= cuts; ++i) {
            const uint next = i < cuts ? first + i : vertex_offsets[to];
            if (i < cuts) {
                ctx.WriteVertexMap(job, next, from, to, TopoCutParam(ctx, job, h, i, cuts));
                ctx.SelectDstVertex(job, next);
            }
            TopoEmitLine(ctx, job, base + 2u * i, previous, next, pair, h, h, selected);
            previous = next;
        }
        return;
    }
    // Attach wire endpoints to bevel rings, split sectors or the original vertex output.
    const auto end = [&](uint corner, uint v, uint far) {
        if (TopologyIsBevel(job.Op)) return TopoBevelWireVertex(ctx, job, v, far);
        return job.Op == MeshTopologyOp::EdgeSplit ? TopoSectorVertex(ctx, job, corner) : vertex_offsets[v];
    };
    const TopoLine line = TopoLineOutput(ctx, job, h);
    TopoEmitLine(ctx, job, base, end(pair, line.From, line.To), end(h, line.To, line.From), pair, h, h, selected && !TopologyExtrudesSides(job.Op));
}
