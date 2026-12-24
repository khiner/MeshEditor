#pragma once
// Subdivides the selected edges of a mesh like Blender's edit-mode subdivide.
#include "MeshTopologyContext.metal"
#include "gpu/PartitionDivisions.h"

// A face loop with its cut vertices inserted, each corner carrying its output vertex, its attribute sources, and its edge.
struct SubdivideLoop {
    uint Length;
    device uint *Vertex, *SourceA, *SourceB;
    device float *Weight;
    device uint *EdgeSource; // The source halfedge whose edge the corner's arriving segment belongs to
    device uint *Cut;
    device uint *Selected;
    device uint *Order, *ViaChord, *Visited;
    device packed_uint2 *Chords;
    uint CutEdges;
    uint CutStart; // The expanded index of the first cut on the first selected edge, for pattern rotation
};

inline uint TopoSubdivideCuts(device const MeshTopologyJob &job) { return (job.Flags & TopologyFlagSingleCut) ? 1u : max(1u, uint(job.Param0)); }
inline bool TopoJunctions(device const MeshTopologyJob &job) { return (job.Flags & TopologyFlagListJunctions) != 0u; }
inline uint TopoEdgeCuts(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    if (job.Flags & TopologyFlagListCounts) return ctx.EdgeParams(job)[ctx.SrcEdge(job, h)];
    return TopoSubdivideCuts(job);
}
inline bool TopoSurface(device const MeshTopologyJob &job) { return (job.Flags & TopologyFlagSurface) != 0u; }

// Reserve separate scratch per halfedge for the original corner and cuts to isolate adjacent faces.
inline SubdivideLoop TopoSplitLoop(TopoContext ctx, device const MeshTopologyJob &job, uint f) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    const uint width = TopoSubdivideCuts(job) + 1u;
    const uint total = job.SrcHalfedgeCount * width;
    const uint first = ctx.SrcHalfedgeDomain(job).Index(range.x) * width;
    device uint *base = ctx.Scratch() + job.FaceLoopOffset;
    return {0u, base + first, base + total + first, base + 2u * total + first,
        reinterpret_cast<device float *>(base + 3u * total + first),
        base + 4u * total + first, base + 5u * total + first, base + 6u * total + first,
        base + 7u * total + first, base + 8u * total + first, base + 9u * total + first,
        reinterpret_cast<device packed_uint2 *>(base + 10u * total) + first,
        0u, InvalidOffset};
}

inline bool TopoEdgeCut(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    if (job.Flags & TopologyFlagLimit) return false;
    const uint e = ctx.SrcEdge(job, h);
    if (job.Flags & TopologyFlagListCounts) return ctx.EdgeParams(job)[e] != 0u;
    if (job.Flags & (TopologyFlagScreenCuts | TopologyFlagListJunctions)) return ctx.EdgeParams(job)[e] != InvalidOffset;
    if (job.Flags & TopologyFlagPlaneCuts) {
        const auto corners = ctx.SrcCorners(job);
        const PlaneSideKind a = ctx.PlaneSide(job, ctx.SrcPosition(job, ctx.SrcFrom(job, h)));
        const PlaneSideKind b = ctx.PlaneSide(job, ctx.SrcPosition(job, corners[h]));
        return a != b && a != PlaneSideKind::On && b != PlaneSideKind::On;
    }
    return ctx.SrcSelectedEdge(job, e);
}

inline float TopoCutParam(TopoContext ctx, device const MeshTopologyJob &job, uint rep, uint i, uint cuts) {
    if (job.Flags & TopologyFlagScreenCuts) return as_type<float>(ctx.EdgeParams(job)[ctx.SrcEdge(job, rep)]);
    if (TopoJunctions(job)) {
        const auto corners = ctx.SrcCorners(job);
        const float3 start = ctx.SrcPosition(job, ctx.SrcFrom(job, rep)), d = ctx.SrcPosition(job, corners[rep]) - start;
        return clamp(dot(ctx.SrcPosition(job, ctx.EdgeParams(job)[ctx.SrcEdge(job, rep)]) - start, d) / dot(d, d), 0.f, 1.f);
    }
    if (job.Flags & TopologyFlagPlaneCuts) {
        const auto corners = ctx.SrcCorners(job);
        const float a = ctx.PlaneDistance(job, ctx.SrcPosition(job, ctx.SrcFrom(job, rep)));
        const float b = ctx.PlaneDistance(job, ctx.SrcPosition(job, corners[rep]));
        return clamp(a / (a - b), 0.f, 1.f);
    }
    return float(i + 1u) / float(cuts + 1u);
}

inline void TopoSubdivideExpand(TopoContext ctx, device const MeshTopologyJob &job, uint f, thread SubdivideLoop &loop) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    const auto corners = ctx.SrcCorners(job);
    device const uint *vertex_offsets = ctx.Counts(job, TopoCountVertices);
    loop.Length = 0u;
    loop.CutEdges = 0u;
    loop.CutStart = InvalidOffset;
    for (uint h = range.x; h < range.y; ++h) {
        const uint prev = h == range.x ? range.y - 1u : h - 1u;
        const bool selected = TopoEdgeCut(ctx, job, h);
        if (selected) {
            const uint cuts = TopoEdgeCuts(ctx, job, h);
            ++loop.CutEdges;
            // Reverse cuts for corners opposing the representative halfedge.
            const uint rep = ctx.SrcEdgeHalfedge(job, ctx.SrcEdge(job, h));
            const uint first = vertex_offsets[ctx.HalfedgeEntry(job, rep)];
            const bool along = corners[rep] == corners[h];
            if (loop.CutStart == InvalidOffset) loop.CutStart = loop.Length;
            for (uint k = 0u; k < cuts; ++k) {
                const uint i = along ? k : cuts - 1u - k;
                const float along_rep = TopoCutParam(ctx, job, rep, i, cuts);
                const float t = along ? along_rep : 1.f - along_rep;
                const uint slot = loop.Length++;
                loop.Vertex[slot] = TopoJunctions(job) ? vertex_offsets[ctx.EdgeParams(job)[ctx.SrcEdge(job, h)]] : first + i;
                loop.SourceA[slot] = prev;
                loop.SourceB[slot] = h;
                loop.Weight[slot] = t;
                loop.EdgeSource[slot] = h;
                loop.Cut[slot] = true;
                loop.Selected[slot] = true;
            }
        }
        const uint slot = loop.Length++;
        loop.Vertex[slot] = vertex_offsets[corners[h]];
        loop.SourceA[slot] = h;
        loop.SourceB[slot] = h;
        loop.Weight[slot] = 0.f;
        loop.EdgeSource[slot] = h;
        loop.Cut[slot] = false;
        loop.Selected[slot] = selected;
    }
}

struct SubdivideGrid {
    uint Cuts, InteriorFirst;
    uint4 Corners;
    bool Quad;
    uint RowLength(uint row) const { return Cuts + 2u - (Quad ? 0u : row); }
    uint Node(uint row, uint column) const {
        const uint c = Cuts;
        if (row == 0u) return c + column;
        if (row == c + 1u) return !Quad || column == c + 1u ? 3u * c + 2u : 4u * c + 3u - column;
        if (column == 0u) return c - row;
        if (column == RowLength(row) - 1u) return 2u * c + 1u + row;
        return InvalidOffset;
    }
    uint Interior(uint row, uint column) const {
        const uint preceding = (row - 1u) * Cuts - (Quad ? 0u : (row - 1u) * row / 2u);
        return InteriorFirst + preceding + column - 1u;
    }
    float2 Weights(uint row, uint column) const {
        if (Quad) return float2(float(column) / float(Cuts + 1u), float(row) / float(Cuts + 1u));
        const uint length = RowLength(row);
        return float2(length > 1u ? float(column) / float(length - 1u) : 0.f, float(row) / float(Cuts + 1u));
    }
    uint EdgeSource(uint2 from, uint2 to) const {
        uint edge = InvalidOffset;
        if (to.x == from.x && (to.x == 0u || (Quad && to.x == Cuts + 1u))) edge = to.x == 0u ? Corners.y : Corners.w;
        if (to.y == from.y && (to.y == 0u || (Quad && to.y == Cuts + 1u))) edge = to.y == 0u ? Corners.x : Corners.z;
        if (!Quad && to.y == Cuts + 1u - to.x && from.y == Cuts + 1u - from.x) edge = Corners.z;
        return edge;
    }
};

// Preserve edge sources only on expanded corners reached along the original loop.
struct SubdivideEmitter {
    TopoContext Ctx;
    device const MeshTopologyJob &Job;
    uint Source;
    bool Emit;
    uint Face, Base;
    uint Faces, Corners;
    uint Pair; // The next provenance pair, which the count pass starts at zero for the total

    // Reserves a provenance pair per corner of the source face, weighting corner k by `weight(k)` when emitting, and returns the first.
    template<typename Weight> uint Provenance(bool vertices, Weight weight) {
        const uint2 range = Ctx.SrcFaceRange(Job, Source);
        const uint count = range.y - range.x, first = Pair;
        if (Emit) {
            device packed_uint2 *pairs = Ctx.Provenance(Job);
            const auto corners = Ctx.SrcCorners(Job);
            for (uint k = 0u; k < count; ++k) pairs[first + k] = packed_uint2(vertices ? corners[range.x + k] : range.x + k, as_type<uint>(weight(k)));
        }
        Pair += count;
        return first;
    }

    void Polygon(thread const SubdivideLoop &loop, device const uint *order, uint count, device const uint *chord_arrival, bool selected) {
        if (Emit) {
            for (uint k = 0u; k < count; ++k) {
                const uint i = order ? order[k] : k;
                const bool chord = chord_arrival && chord_arrival[k];
                const bool edge_selected = chord || (loop.Selected[i] && (Job.Flags & TopologyFlagNewLoopsOnly) == 0u);
                Ctx.WriteCorner(Job, Base + k, loop.Vertex[i], loop.SourceA[i], loop.SourceB[i], loop.Weight[i], chord ? InvalidOffset : loop.EdgeSource[i], edge_selected, uint(chord));
            }
            TopoEmitFace(Ctx, Job, Face, Base, count, Source, selected);
        }
        Advance(count);
    }
    template<uint Count>
    void GridPolygon(SubdivideGrid grid, thread const SubdivideLoop &loop, thread const uint2 *cells) {
        if (Emit) {
            for (uint q = 0u; q < Count; ++q) {
                const uint2 cell = cells[q];
                const uint slot = grid.Node(cell.x, cell.y);
                const uint vertex_id = slot != InvalidOffset ? loop.Vertex[slot] : grid.Interior(cell.x, cell.y);
                const uint edge = grid.EdgeSource(cells[(q + Count - 1u) % Count], cell);
                // A grid edge without a source edge is a cut across the face.
                if (slot != InvalidOffset) Ctx.WriteCorner(Job, Base + q, vertex_id, loop.SourceA[slot], loop.SourceB[slot], loop.Weight[slot], edge, true, uint(edge == InvalidOffset));
                else {
                    const float2 weight = grid.Weights(cell.x, cell.y);
                    Ctx.WriteCorner4(Job, Base + q, vertex_id, grid.Corners, weight.x, weight.y, edge, true, uint(edge == InvalidOffset));
                }
            }
            TopoEmitFace(Ctx, Job, Face, Base, Count, Source, true);
        }
        Advance(Count);
    }
    void Whole(thread const SubdivideLoop &loop, bool selected) {
        Polygon(loop, nullptr, loop.Length, nullptr, selected);
    }
    void Advance(uint count) {
        ++Face;
        Base += count;
        ++Faces;
        Corners += count;
    }
};

inline void TopoSubdivideByChords(thread SubdivideEmitter &emitter, thread const SubdivideLoop &loop, uint chord_count) {
    const uint n = loop.Length;
    // Loop edge i runs from corner i to i + 1, and chord c runs from x to y in direction 0 and from y to x in direction 1.
    for (uint i = 0u; i < n; ++i) loop.Visited[i] = 0u;
    const auto distance = [&](uint from, uint to) { return (to + n - from) % n; };
    // To keep the face left at v, select the largest outgoing loop distance below the incoming distance from u.
    struct Step {
        uint To;
        bool Chord;
        uint Index; // The chord, or the loop edge's start corner
        uint Direction;
    };
    const auto next_step = [&](uint u, uint v) {
        const uint limit = distance(v, u);
        Step best{(v + 1u) % n, false, v, 0u};
        uint best_distance = distance(v, best.To) < limit ? distance(v, best.To) : 0u;
        for (uint c = 0u; c < chord_count; ++c) {
            const bool forward = loop.Chords[c].x == v;
            if (!forward && loop.Chords[c].y != v) continue;
            const uint other = forward ? loop.Chords[c].y : loop.Chords[c].x;
            const uint d = distance(v, other);
            if (d < limit && d > best_distance) {
                best_distance = d;
                best = {other, true, c, forward ? 0u : 1u};
            }
        }
        return best;
    };
    const auto visited_bit = [](Step step) { return step.Chord ? 2u << step.Direction : 1u; };
    for (uint start = 0u; start < n + 2u * chord_count; ++start) {
        Step first;
        uint u;
        if (start < n) {
            first = {(start + 1u) % n, false, start, 0u};
            u = start;
        } else {
            const uint c = (start - n) / 2u, direction = (start - n) % 2u;
            first = {direction == 0u ? loop.Chords[c].y : loop.Chords[c].x, true, c, direction};
            u = direction == 0u ? loop.Chords[c].x : loop.Chords[c].y;
        }
        if (loop.Visited[first.Index] & visited_bit(first)) continue;
        Step step = first;
        uint count = 0u;
        for (uint guard = 0u; guard < n; ++guard) {
            loop.Visited[step.Index] |= visited_bit(step);
            loop.Order[count] = step.To;
            loop.ViaChord[count] = step.Chord;
            ++count;
            const Step next = next_step(u, step.To);
            if (next.Chord == first.Chord && next.Index == first.Index && next.Direction == first.Direction) break;
            u = step.To;
            step = next;
        }
        emitter.Polygon(loop, loop.Order, count, loop.ViaChord, true);
    }
}

inline uint TopoLoopCornerSlot(thread const SubdivideLoop &loop, uint c) {
    uint slot = 0u, corner = 0u;
    for (; slot < loop.Length; ++slot) {
        if (loop.Cut[slot]) continue;
        if (corner++ == c) return slot;
    }
    return InvalidOffset;
}

// Split a face cut once per edge into one quad per corner around the mean corner position.
inline uint TopoSubdivideFacePoint(TopoContext ctx, device const MeshTopologyJob &job, uint f, thread const SubdivideLoop &loop, thread SubdivideEmitter &emitter) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    const uint n = range.y - range.x;
    const uint face_point = ctx.Counts(job, TopoCountVertices)[ctx.FaceEntry(job, f)];
    const float share = 1.f / float(n);
    const uint point_pairs = emitter.Provenance(true, [&](uint) { return share; });
    if (emitter.Emit) {
        ctx.WriteVertexProvenance(job, face_point, point_pairs, n, f);
        ctx.SelectDstVertex(job, face_point);
    }
    const uint mean_pairs = emitter.Provenance(false, [&](uint) { return share; });
    // In the alternating loop the cut before c lies on the incoming edge.
    for (uint c = 0u; c < n; ++c) {
        const uint corner_slot = 2u * c + 1u, arriving = 2u * c, leaving = (2u * c + 2u) % loop.Length;
        if (emitter.Emit) {
            const uint base = emitter.Base;
            ctx.WriteCorner(job, base, loop.Vertex[corner_slot], loop.SourceA[corner_slot], loop.SourceB[corner_slot], loop.Weight[corner_slot], loop.EdgeSource[corner_slot], true);
            ctx.WriteCorner(job, base + 1u, loop.Vertex[leaving], loop.SourceA[leaving], loop.SourceB[leaving], loop.Weight[leaving], loop.EdgeSource[leaving], true);
            ctx.WriteCornerProvenance(job, base + 2u, face_point, mean_pairs, n, InvalidOffset, true);
            ctx.WriteCorner(job, base + 3u, loop.Vertex[arriving], loop.SourceA[arriving], loop.SourceB[arriving], loop.Weight[arriving], InvalidOffset, true);
            TopoEmitFace(ctx, job, emitter.Face, base, 4u, f, true);
        }
        emitter.Advance(4u);
    }
    return 1u;
}

// Use Manifold triangulation tables for sorted triangle or quad side divisions.
struct TopoPartition {
    device const uint *Header; // The four sorted divisions, then the vertex, interior and triangle counts
    device const float *Weights; // Each template vertex's weights over the sorted corners
    device const uint *Triangles;
    uint Vertices() const { return Header[4]; }
    uint Interior() const { return Header[5]; }
    uint Count() const { return Header[6]; }
    uint InteriorOffset() const { return Header[0] + Header[1] + Header[2] + Header[3]; }
    float4 Weight(uint j) const { return float4(Weights[4u * j], Weights[4u * j + 1u], Weights[4u * j + 2u], Weights[4u * j + 3u]); }
};
inline TopoPartition TopoFindPartition(TopoContext ctx, device const MeshTopologyJob &job, uint4 sorted) {
    device const uint *list = ctx.Lists(job);
    device const uint *cursor = list + 1u + 2u * list[0];
    const uint tables = *cursor++;
    for (uint t = 0u; t < tables; ++t) {
        const TopoPartition table{cursor, reinterpret_cast<device const float *>(cursor + 7u), cursor + 7u + 4u * cursor[4]};
        if (cursor[0] == sorted.x && cursor[1] == sorted.y && cursor[2] == sorted.z && cursor[3] == sorted.w) return table;
        cursor += 7u + 4u * cursor[4] + 3u * cursor[6];
    }
    return {nullptr, nullptr, nullptr};
}

inline uint TopoSubdividePartition(TopoContext ctx, device const MeshTopologyJob &job, uint f, thread const SubdivideLoop &loop, thread SubdivideEmitter &emitter) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    const uint n = range.y - range.x;
    uint4 divisions = uint4(0u);
    for (uint c = 0u; c < n; ++c) divisions[c] = TopoEdgeCuts(ctx, job, range.x + (c + 1u) % n) + 1u;
    const SortedDivisions sorted_divisions = SortDivisions(divisions);
    const uint4 sorted = sorted_divisions.Sorted, order = sorted_divisions.Order;
    const TopoPartition table = TopoFindPartition(ctx, job, sorted);
    // Reverse both side order and winding for reflected triangle sorts.
    const bool reflected = n == 3u && order.y != (order.x + 1u) % 3u;
    const uint4 corner_of = reflected ? uint4(order.z, order.x, order.y, 3u) : order;
    const uint interior_first = ctx.Counts(job, TopoCountVertices)[ctx.FaceEntry(job, f)];
    const auto output_vertex = [&](uint j) {
        if (j < n) return loop.Vertex[TopoLoopCornerSlot(loop, corner_of[j])];
        if (j >= table.InteriorOffset()) return interior_first + j - table.InteriorOffset();
        uint i = 0u, first = n;
        while (j >= first + sorted[i] - 1u) first += sorted[i++] - 1u;
        const uint edge = order[i], cuts = sorted[i] - 1u, k = j - first;
        const uint start = TopoLoopCornerSlot(loop, (edge + 1u) % n) - cuts;
        return loop.Vertex[start + (reflected ? cuts - 1u - k : k)];
    };
    const auto input_weights = [&](uint j) {
        const float4 w = table.Weight(j);
        float4 weights = float4(0.f);
        for (uint i = 0u; i < n; ++i) weights[corner_of[i]] = w[i];
        return weights;
    };
    const auto side_edge = [&](uint p, uint q) {
        const float4 wp = table.Weight(p), wq = table.Weight(q);
        for (uint i = 0u; i < n; ++i) {
            bool on = true;
            for (uint c = 0u; c < n; ++c) on = on && ((c == i || c == (i + 1u) % n) || (wp[c] == 0.f && wq[c] == 0.f));
            if (on) return range.x + (order[i] + 1u) % n;
        }
        return InvalidOffset;
    };
    for (uint j = table.InteriorOffset(); j < table.Vertices(); ++j) {
        const float4 weights = input_weights(j);
        const uint first = emitter.Provenance(true, [&](uint k) { return weights[k]; });
        if (emitter.Emit) {
            const uint d = output_vertex(j);
            ctx.WriteVertexProvenance(job, d, first, n, f);
            ctx.SelectDstVertex(job, d);
        }
    }
    for (uint t = 0u; t < table.Count(); ++t) {
        uint3 tri = uint3(table.Triangles[3u * t], table.Triangles[3u * t + 1u], table.Triangles[3u * t + 2u]);
        if (reflected) tri = tri.yxz;
        for (uint q = 0u; q < 3u; ++q) {
            const uint j = tri[q], p = tri[(q + 2u) % 3u];
            const float4 weights = input_weights(j);
            const uint first = emitter.Provenance(false, [&](uint k) { return weights[k]; });
            if (emitter.Emit) ctx.WriteCornerProvenance(job, emitter.Base + q, output_vertex(j), first, n, side_edge(p, j), true);
        }
        if (emitter.Emit) TopoEmitFace(ctx, job, emitter.Face, emitter.Base, 3u, f, true);
        emitter.Advance(3u);
    }
    return table.Interior();
}

inline uint TopoFaceVarying(device const MeshTopologyJob &job) { return (job.Flags >> TopologyFaceVaryingShift) & 7u; }
inline bool TopoNonmanifold(device const MeshTopologyJob &job) { return !Manifold && job.BaseVertexCount != 0u; }
// Decrease finite sharpness by one per level and treat values of 10 or more as infinite.
inline float TopoChildSharpness(float sharpness) { return sharpness >= 10.f ? 10.f : sharpness > 1.f ? sharpness - 1.f : 0.f; }
// A crease attribute's sharpness at a source element's handle, or zero without the attribute.
inline float TopoCreaseAt(TopoContext ctx, device const MeshTopologyJob &job, uint attribute, uint handle) {
    return attribute == InvalidOffset ? 0.f : as_type<float>(TopoReadAttribute(ctx, TopoAttribute(ctx, job, attribute), handle).x);
}
// TopoSubdivideVertexMask and TopoFaceVaryingVertex process wires before face traversal.
// Count sides using halfedges arriving at or leaving the vertex.
inline uint TopoEdgeSides(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    const auto src = ctx.Src(job);
    const uint edge = src.Edge(h);
    uint sides = 0u;
    for (const uint c : ctx.SrcFaceCorners(job, ctx.SrcCorners(job)[h])) sides += (src.Edge(c) == edge ? 1u : 0u) + (src.Edge(ctx.SrcNext(job, c)) == edge ? 1u : 0u);
    return sides;
}
// Count incident sides to distinguish boundaries from unpaired non-manifold halfedges.
inline bool TopoBoundaryEdge(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    const uint opposite = ctx.Src(job).Opposite(h);
    if (opposite == InvalidOffset) return !TopoNonmanifold(job) || TopoEdgeSides(ctx, job, h) < 2u;
    return ctx.Src(job).HalfedgeFace(h) == InvalidOffset || ctx.Src(job).HalfedgeFace(opposite) == InvalidOffset;
}
// OpenSubdiv treats more than two faces or two with matching winding as non-manifold.
inline bool TopoNonmanifoldEdge(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    if (!TopoNonmanifold(job)) return false;
    const uint sides = TopoEdgeSides(ctx, job, h);
    return sides > 2u || (sides == 2u && ctx.Src(job).Opposite(h) == InvalidOffset);
}
// Treat boundary and non-manifold edges as infinitely sharp.
inline float TopoEdgeSharpness(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    return TopoBoundaryEdge(ctx, job, h) || TopoNonmanifoldEdge(ctx, job, h) ? 10.f : TopoCreaseAt(ctx, job, job.CreaseEdgeAttribute, ctx.SrcEdgeDomain(job).Handle(ctx.SrcEdge(job, h)));
}
// Visit each incoming edge only at its first incident fan corner.
inline bool TopoVisitsArriving(TopoContext ctx, device const MeshTopologyJob &job, uint2 fan, uint i, uint h) {
    if (!TopoNonmanifold(job)) return true;
    const uint edge = ctx.Src(job).Edge(h);
    for (uint j = 0u; j < i; ++j) {
        if (ctx.Src(job).Edge(ctx.SrcFanCorner(job, fan.x + j)) == edge) return false;
    }
    return true;
}
// Visit outgoing edges only at the first departure and only if no fan corner arrives on them.
inline bool TopoVisitsLeaving(TopoContext ctx, device const MeshTopologyJob &job, uint2 fan, uint i, uint next) {
    if (!TopoNonmanifold(job)) return TopoBoundaryEdge(ctx, job, next);
    const uint edge = ctx.Src(job).Edge(next);
    for (uint j = 0u; j < fan.y; ++j) {
        const uint c = ctx.SrcFanCorner(job, fan.x + j);
        if (ctx.Src(job).HalfedgeFace(c) == InvalidOffset) continue;
        if (ctx.Src(job).Edge(c) == edge || (j < i && ctx.Src(job).Edge(ctx.SrcNext(job, c)) == edge)) return false;
    }
    return true;
}
// Visit every incident face edge once, preferring incoming halfedges.
template<typename Visit>
inline void TopoVertexEdges(TopoContext ctx, device const MeshTopologyJob &job, uint2 fan, Visit visit) {
    for (uint i = 0u; i < fan.y; ++i) {
        const uint h = ctx.SrcFanCorner(job, fan.x + i);
        if (ctx.Src(job).HalfedgeFace(h) == InvalidOffset) continue;
        const uint next = ctx.SrcNext(job, h);
        if (TopoVisitsArriving(ctx, job, fan, i, h)) visit(h);
        if (TopoVisitsLeaving(ctx, job, fan, i, next)) visit(next);
    }
}
// Classify vertices with non-manifold edges or multiple face fans as non-manifold.
inline bool TopoNonmanifoldVertex(TopoContext ctx, device const MeshTopologyJob &job, uint v) {
    if (!TopoNonmanifold(job)) return false;
    const auto src = ctx.Src(job);
    const uint2 fan = ctx.SrcFan(job, v);
    bool nonmanifold = false;
    uint boundary = 0u, start = fan.y ? ctx.SrcFanCorner(job, fan.x) : InvalidOffset;
    TopoVertexEdges(ctx, job, fan, [&](uint h) {
        nonmanifold = nonmanifold || TopoNonmanifoldEdge(ctx, job, h);
        if (TopoBoundaryEdge(ctx, job, h)) {
            ++boundary;
            if (ctx.SrcCorners(job)[h] == v) start = h;
        }
    });
    if (nonmanifold || boundary > 2u) return true;
    // Traverse from the first boundary corner or any corner on closed fans.
    uint reached = 1u;
    for (uint c = start; reached < fan.y; ++reached) {
        c = src.Opposite(ctx.SrcNext(job, c));
        if (c == InvalidOffset || c == start) break;
    }
    return reached != fan.y;
}
// Keep interior creases of two non-manifold edges unsharpened as in OpenSubdiv.
// Require equal side counts on the pair, two sides elsewhere and disjoint face paths between them covering the fan.
inline bool TopoNonmanifoldCrease(TopoContext ctx, device const MeshTopologyJob &job, uint v, uint2 fan, uint edges) {
    const auto src = ctx.Src(job);
    uint creases[2] = {InvalidOffset, InvalidOffset}, sides[2] = {0u, 0u}, count = 0u;
    bool manifold_others = true;
    TopoVertexEdges(ctx, job, fan, [&](uint h) {
        const uint s = TopoEdgeSides(ctx, job, h);
        if (s > 2u || (s == 2u && src.Opposite(h) == InvalidOffset)) {
            if (count < 2u) {
                creases[count] = src.Edge(h);
                sides[count] = s;
            }
            ++count;
        } else if (s != 2u) {
            manifold_others = false;
        }
    });
    if (count != 2u || !manifold_others || fan.y <= edges || sides[0] != sides[1]) return false;
    uint traversed = 0u;
    for (uint i = 0u; i < fan.y; ++i) {
        // A run starts in the face of each fan corner whose leaving halfedge is on one of the two edges.
        const uint first = ctx.SrcFanCorner(job, fan.x + i), leaving = src.Edge(ctx.SrcNext(job, first));
        if (leaving != creases[0] && leaving != creases[1]) continue;
        const uint end = leaving == creases[0] ? creases[1] : creases[0];
        for (uint c = first, step = 0u;; ++step) {
            ++traversed;
            const uint edge = src.Edge(c);
            if (edge == leaving || step >= fan.y) return false;
            if (edge == end) break;
            c = ctx.SrcPrev(job, src.Opposite(c));
        }
    }
    return traversed == fan.y;
}
// Sharpen enabled one-face boundary corners and non-manifold base vertices off interior non-manifold creases to infinity.
inline float TopoVertexSharpness(TopoContext ctx, device const MeshTopologyJob &job, uint v, uint faces, uint edges) {
    if ((job.Flags & TopologyFlagSharpCorners) && faces == 1u && edges == 2u) return 10.f;
    const float sharpness = TopoCreaseAt(ctx, job, job.CreaseVertexAttribute, ctx.SrcVertexDomain(job).Handle(v));
    if (v < job.BaseVertexCount && sharpness < 10.f && TopoNonmanifoldVertex(ctx, job, v) && !TopoNonmanifoldCrease(ctx, job, v, ctx.SrcFan(job, v), edges)) return 10.f;
    return sharpness;
}

enum class TopoVertexRule : uint {
    Smooth,
    Dart,
    Crease,
    Corner,
};
inline TopoVertexRule TopoRuleOf(float sharpness, uint sharp_edges) {
    if (sharpness > 0.f || sharp_edges > 2u) return TopoVertexRule::Corner;
    return sharp_edges == 2u ? TopoVertexRule::Crease : sharp_edges == 1u ? TopoVertexRule::Dart :
                                                                            TopoVertexRule::Smooth;
}
// Blend Catmull-Clark smooth, crease and corner weights for the vertex, incident edges, faces and crease edge pairs.
// Blend parent and child masks by fractional sharpness when sharpness decays to zero at this level.
struct TopoVertexMask {
    float Vertex, Smooth, Faces;
    float Neighbor;
    uint Ends[4];
    float EndWeight[2];
    float FaceWeight() const { return Smooth / (Faces * Faces); }
    float EdgeWeight(uint h) const { return Neighbor + (h == Ends[0] || h == Ends[1] ? EndWeight[0] : 0.f) + (h == Ends[2] || h == Ends[3] ? EndWeight[1] : 0.f); }
};
inline float TopoDecay(float sharpness, float step) {
    return sharpness >= 10.f ? 10.f : max(0.f,sharpness-step);
}
inline uint TopoRemainingSteps(TopoContext ctx, device const MeshTopologyJob &job, uint v, uint2 fan) {
    if (!(job.Flags & TopologyFlagLimit) || !(job.Flags & TopologyFlagCreased) || TopoNonmanifoldVertex(ctx,job,v)) return 0u;
    float remaining = 0.f;
    uint edges = 0u;
    TopoVertexEdges(ctx,job,fan,[&](uint h) {
        const float s = TopoEdgeSharpness(ctx,job,h);
        if (s < 10.f) remaining = max(remaining,s);
        ++edges;
    });
    const float s = TopoVertexSharpness(ctx,job,v,fan.y,edges);
    return s >= 10.f ? 0u : uint(ceil(max(remaining,s)));
}
inline uint TopoRingStart(TopoContext ctx, device const MeshTopologyJob &job,uint2 fan) {
    uint h = ctx.SrcFanCorner(job, fan.x);
    for (uint i = 0u; i < fan.y; ++i) {
        if (TopoBoundaryEdge(ctx, job, h)) break;
        h = ctx.SrcPrev(job, ctx.Src(job).Opposite(h));
    }
    return h;
}
inline TopoVertexMask TopoVertexMaskOf(TopoContext ctx, device const MeshTopologyJob &job, uint v, float step, bool limit) {
    const uint2 fan = ctx.SrcFan(job, v);
    uint edges = 0u, sharp = 0u, child_sharp = 0u, transitions = 0u;
    float transition_sum = 0.f;
    TopoVertexMask mask{0.f, 0.f, float(fan.y), 0.f, {InvalidOffset, InvalidOffset, InvalidOffset, InvalidOffset}, {0.f, 0.f}};
    TopoVertexEdges(ctx, job, fan, [&](uint h) {
        ++edges;
        const float sharpness = TopoDecay(TopoEdgeSharpness(ctx, job, h),step);
        if (sharpness > 0.f && sharp < 2u) mask.Ends[sharp] = h;
        if (TopoChildSharpness(sharpness) > 0.f && child_sharp < 2u) mask.Ends[2u + child_sharp] = h;
        sharp += sharpness > 0.f ? 1u : 0u;
        child_sharp += TopoChildSharpness(sharpness) > 0.f ? 1u : 0u;
        if (sharpness > 0.f && sharpness <= 1.f) {
            transition_sum += sharpness;
            ++transitions;
        }
    });
    const float sharpness = TopoDecay(TopoVertexSharpness(ctx, job, v, fan.y, edges),step), child_sharpness = TopoChildSharpness(sharpness);
    if (sharpness > 0.f && child_sharpness <= 0.f) {
        transition_sum += sharpness;
        ++transitions;
    }
    const TopoVertexRule parent = TopoRuleOf(sharpness, sharp), child = TopoRuleOf(child_sharpness, child_sharp);
    const bool transition = !limit && parent != child && parent != TopoVertexRule::Smooth && parent != TopoVertexRule::Dart;
    const float weight = !transition ? 1.f : transitions ? min(transition_sum / float(transitions), 1.f) :
                                                           0.f;
    const auto add = [&](TopoVertexRule rule, float w, uint crease) {
        if (rule == TopoVertexRule::Smooth || rule == TopoVertexRule::Dart) {
            if (job.Flags & TopologyFlagLoop) {
                const float c = .375f + .25f * cospi(2.f / mask.Faces);
                const float beta = .625f - c * c;
                const float ring = limit ? beta / (beta + .375f) : beta;
                mask.Vertex += w * (1.f - ring);
                mask.Neighbor += w * ring / mask.Faces;
            } else if (limit) {
                // Express the limit ring (center n², neighbors 4, diagonals 1) in terms of quad means.
                const float f = 1.f / (mask.Faces + 5.f);
                mask.Vertex = (mask.Faces - 1.f) * f;
                mask.Neighbor = 2.f * f / mask.Faces;
                mask.Smooth = 4.f * f * mask.Faces;
            } else {
                mask.Vertex += w * (mask.Faces - 2.f) / mask.Faces;
                mask.Smooth += w;
                mask.Neighbor += w / (mask.Faces * mask.Faces);
            }
        } else if (rule == TopoVertexRule::Crease) {
            const float neighbor = limit ? 1.f/6.f : .125f;
            mask.Vertex += w * (1.f - 2.f * neighbor);
            mask.EndWeight[crease] += w * neighbor;
        } else {
            mask.Vertex += w;
        }
    };
    add(parent, weight, 0u);
    if (weight < 1.f) add(child, 1.f - weight, 1u);
    return mask;
}
// Compose the remaining finite crease steps back into this vertex's stencil.
// An ordered one-ring is closed under subdivision. The two slots per sector hold
// weights for the incoming edge neighbor and the face diagonal (scratch for Loop).
inline void TopoLimitRing(TopoContext ctx, device const MeshTopologyJob &job, uint v, uint2 fan, uint steps, device packed_uint2 *pairs) {
    const bool loop = job.Flags & TopologyFlagLoop;
    const uint n = fan.y;
    uint h = TopoRingStart(ctx,job,fan);
    const bool open = TopoBoundaryEdge(ctx, job, h);
    const uint edges = n + uint(open);
    const auto weight = [&](uint i) { return as_type<float>(pairs[i].y); };
    const auto set = [&](uint i, float w) { pairs[i].y = as_type<uint>(w); };
    const auto add = [&](uint i, float w) { set(i, weight(i) + w); };
    const auto next = [&](uint i) { return i + 1u == edges ? 0u : i + 1u; };
    const auto prev = [&](uint i) { return i == 0u ? edges - 1u : i - 1u; };
    float center = 0.f;
    for (uint i = 0u; i < n; ++i) {
        pairs[2u*i] = uint2(h, 0u);
        pairs[2u*i+1u] = uint2(ctx.SrcNext(job,ctx.SrcNext(job,h)),0u);
        const uint out = ctx.SrcNext(job,h);
        if (i+1u<n) h = ctx.Src(job).Opposite(out);
        else if (open) pairs[2u*n] = uint2(out,0u);
    }
    for (int step = int(steps); step >= 0; --step) {
        const bool limit = uint(step) == steps;
        const auto mask = TopoVertexMaskOf(ctx,job,v,float(step),limit);
        const float child = limit ? 1.f : center;
        center = child * mask.Vertex;
        // First collect contributions from the child edge points to the parent ring.
        for (uint i = 0u; i < edges; ++i) {
            const uint edge = pairs[2u*i].x;
            const float e = weight(2u*i);
            const float smooth = 1.f-saturate(TopoDecay(TopoEdgeSharpness(ctx,job,edge),float(step)));
            const float side = e * smooth * (loop ? .125f : .25f);
            const float end = .5f*e-side;
            center += end;
            const float neighbor = end + child * mask.EdgeWeight(edge);
            if (loop) {
                set(2u*i+1u,neighbor);
                set(2u*i,side);
            } else {
                set(2u*i,neighbor);
                if (side != 0.f) {
                    add(2u*i+1u,side);
                    add(2u*prev(i)+1u,side);
                }
            }
        }
        if (loop) {
            for (uint i = 0u; i < edges; ++i) add(2u*i+1u,weight(2u*prev(i))+weight(2u*next(i)));
            for (uint i = 0u; i < edges; ++i) set(2u*i,weight(2u*i+1u));
        } else {
            // A child diagonal is the parent quad's mean.
            for (uint i = 0u; i < n; ++i) {
                const float q = .25f*(weight(2u*i+1u) + child * mask.FaceWeight());
                center += q;
                add(2u*i,q);
                add(2u*next(i),q);
                set(2u*i+1u,q);
            }
        }
    }
    const auto corners = ctx.SrcCorners(job);
    for (uint i = 0u; i < n; ++i) {
        pairs[2u*i].x = ctx.SrcFrom(job,pairs[2u*i].x);
        if (loop) pairs[2u*i+1u] = uint2(v,0u);
        else pairs[2u*i+1u].x = corners[pairs[2u*i+1u].x];
    }
    if (open) pairs[2u*n].x = corners[pairs[2u*n].x];
    else pairs[2u*n] = uint2(v,0u);
    pairs[2u*n+1u] = uint2(v,as_type<uint>(center));
}
inline uint TopoWireCorners(TopoContext ctx, device const MeshTopologyJob &job, uint2 fan) {
    uint wires = 0u;
    for (uint i = 0u; i < fan.y; ++i) wires += ctx.Src(job).HalfedgeFace(ctx.SrcFanCorner(job, fan.x + i)) == InvalidOffset ? 1u : 0u;
    return wires;
}
// Count or emit the same stencil. Wire chains use the cubic B-spline mask, and junctions stay fixed.
template<typename Emit>
inline uint TopoSubdivideVertexMask(TopoContext ctx, device const MeshTopologyJob &job, uint v, Emit emit, device packed_uint2 *storage = nullptr) {
    const uint2 fan = ctx.SrcFan(job, v);
    if ((job.Flags & TopologyFlagBilinear) || fan.y == 0u) return 0u;
    if (const uint wires = TopoWireCorners(ctx, job, fan)) {
        if (wires != 2u || fan.y != 2u) return 0u;
        emit(0u, v, .75f);
        emit(1u, ctx.SrcFrom(job, ctx.SrcFanCorner(job, fan.x)), .125f);
        emit(2u, ctx.SrcFrom(job, ctx.SrcFanCorner(job, fan.x + 1u)), .125f);
        return 3u;
    }
    if (const uint steps = TopoRemainingSteps(ctx,job,v,fan)) {
        if (storage) TopoLimitRing(ctx,job,v,fan,steps,storage);
        return 2u*fan.y+2u;
    }
    const TopoVertexMask mask = TopoVertexMaskOf(ctx, job, v, 0.f, job.Flags & TopologyFlagLimit);
    const auto corners = ctx.SrcCorners(job);
    uint pairs = 0u;
    for (uint i = 0u; i < fan.y; ++i) {
        const uint h = ctx.SrcFanCorner(job, fan.x + i), next = ctx.SrcNext(job, h);
        const uint2 range = ctx.SrcFaceRange(job, ctx.SrcFaceOf(job, h));
        if (!(job.Flags & TopologyFlagLoop)) for (uint c = range.x; c < range.y; ++c) emit(pairs++, corners[c], mask.FaceWeight() / float(range.y - range.x));
        if (TopoVisitsArriving(ctx, job, fan, i, h)) emit(pairs++, ctx.SrcFrom(job, h), mask.EdgeWeight(h));
        if (TopoVisitsLeaving(ctx, job, fan, i, next)) emit(pairs++, corners[next], mask.EdgeWeight(next));
    }
    emit(pairs++, v, mask.Vertex);
    return pairs;
}
// Blend Catmull-Clark edge weights toward the midpoint by sharpness up to one, applying triangle smoothing where selected.
inline float2 TopoEdgeMask(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    if (!(job.Flags & (TopologyFlagSmoothTriangles | TopologyFlagCreased))) return float2(.25f);
    const uint2 a = ctx.SrcFaceRange(job, ctx.SrcFaceOf(job, h)), b = ctx.SrcFaceRange(job, ctx.SrcFaceOf(job, ctx.Src(job).Opposite(h)));
    const bool triangles = (job.Flags & TopologyFlagSmoothTriangles) && (a.y - a.x == 3u || b.y - b.x == 3u);
    const float face = triangles ? .5f * ((a.y - a.x == 3u ? .47f : .25f) + (b.y - b.x == 3u ? .47f : .25f)) : .25f;
    const float ends = triangles ? .5f * (1.f - 2.f * face) : .25f;
    const float crease = clamp(TopoEdgeSharpness(ctx, job, h), 0.f, 1.f);
    return float2(crease * .5f + (1.f - crease) * ends, (1.f - crease) * face);
}
// Return the pair count for the edge endpoints and both incident faces.
template<typename Emit>
inline uint TopoSubdivideEdgeMask(TopoContext ctx, device const MeshTopologyJob &job, uint h, Emit emit) {
    if ((job.Flags & TopologyFlagBilinear) || TopoBoundaryEdge(ctx, job, h) || TopoNonmanifoldEdge(ctx, job, h)) return 0u;
    const auto corners = ctx.SrcCorners(job);
    if (job.Flags & TopologyFlagLoop) {
        const float opposite = .125f * (1.f - saturate(TopoEdgeSharpness(ctx, job, h)));
        emit(0u, ctx.SrcFrom(job,h), .5f - opposite);
        emit(1u, corners[h], .5f - opposite);
        emit(2u, corners[ctx.SrcNext(job,h)], opposite);
        emit(3u, corners[ctx.SrcNext(job,ctx.Src(job).Opposite(h))], opposite);
        return 4u;
    }
    const float2 mask = TopoEdgeMask(ctx, job, h);
    uint pairs = 0u;
    emit(pairs++, ctx.SrcFrom(job, h), mask.x);
    emit(pairs++, corners[h], mask.x);
    for (uint side = 0u; side < 2u; ++side) {
        const uint2 range = ctx.SrcFaceRange(job, ctx.SrcFaceOf(job, side ? ctx.Src(job).Opposite(h) : h));
        for (uint c = range.x; c < range.y; ++c) emit(pairs++, corners[c], mask.y / float(range.y - range.x));
    }
    return pairs;
}
// Without boundary interpolation mark base faces as holes at vertices on boundary edges below infinite sharpness.
inline bool TopoBoundaryHole(TopoContext ctx, device const MeshTopologyJob &job, uint f) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    const auto corners = ctx.SrcCorners(job);
    for (uint c = range.x; c < range.y; ++c) {
        bool hole = false;
        TopoVertexEdges(ctx, job, ctx.SrcFan(job, corners[c]), [&](uint h) {
            hole = hole || (TopoBoundaryEdge(ctx, job, h) && TopoCreaseAt(ctx, job, job.CreaseEdgeAttribute, ctx.SrcEdgeDomain(job).Handle(ctx.SrcEdge(job, h))) < 10.f);
        });
        if (hole) return true;
    }
    return false;
}

inline uint TopoCornerIndex(TopoContext ctx, NamedAttributeRef indices, uint h) {
    return ReadNamedAttribute(ctx.B,indices,AttributeType::Int,h).x;
}
// A new edge point shares an index only across a continuous edge. Indices are local to a vertex.
inline uint TopoChildIndex(TopoContext ctx, device const MeshTopologyJob &job, device const uint *map, NamedAttributeRef indices) {
    if(map[0]==TopoProvenanceMap) return 0u;
    const auto index = [&](uint c){return TopoCornerIndex(ctx,indices,c);};
    if(as_type<float>(map[4])==0.f) return index(map[0]);
    const uint h=map[1];
    if(TopoBoundaryEdge(ctx,job,h) || TopoNonmanifoldEdge(ctx,job,h)) return h;
    const uint other=ctx.Src(job).Opposite(h);
    return index(map[0])==index(other) && index(h)==index(ctx.SrcPrev(job,other)) ? min(h,other) : h;
}
template<typename Read>
inline auto TopoFaceMean(TopoContext ctx, device const MeshTopologyJob &job, uint f, Read read) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    auto sum = read(range.x);
    for (uint c = range.x + 1u; c < range.y; ++c) sum += read(c);
    return sum / float(range.y - range.x);
}
// Apply the edge mask to continuous interior manifold edges and the face midpoint elsewhere.
template<typename Read,typename Same>
inline auto TopoFaceVaryingEdge(TopoContext ctx, device const MeshTopologyJob &job, uint a, uint h, Read read, Same same) {
    const auto from = read(a), to = read(h);
    if (TopoBoundaryEdge(ctx, job, h) || TopoNonmanifoldEdge(ctx, job, h)) return .5f * (from + to);
    // The opposite face's corner at a's vertex is the opposite halfedge, and its corner at h's vertex the one before it.
    const uint opposite = ctx.Src(job).Opposite(h);
    if (!same(opposite,a) || !same(ctx.SrcPrev(job, opposite),h)) return .5f * (from + to);
    // Evaluate both faces from the lesser halfedge for identical corner values.
    const uint g = min(h, opposite), other = max(h, opposite);
    if (job.Flags & TopologyFlagLoop) {
        const float w = .125f * (1.f - saturate(TopoEdgeSharpness(ctx, job, g)));
        return (.5f-w)*(from+to) + w*(read(ctx.SrcNext(job,g))+read(ctx.SrcNext(job,other)));
    }
    const float2 mask = TopoEdgeMask(ctx, job, g);
    return mask.x * (read(ctx.SrcPrev(job, g)) + read(g)) + mask.y * (TopoFaceMean(ctx, job, ctx.SrcFaceOf(job, g), read) + TopoFaceMean(ctx, job, ctx.SrcFaceOf(job, other), read));
}
// Apply the vertex mask to face means and far edge values for continuous data.
template<typename T, typename Read>
inline T TopoFaceVaryingMask(TopoContext ctx, device const MeshTopologyJob &job, uint v, uint2 fan, T value, Read read) {
    if (TopoRemainingSteps(ctx,job,v,fan)) {
        // Reuse the position weights in the same fan order for every continuous channel.
        const auto weights = ctx.Provenance(job) + ctx.Counts(job,TopoCountProvenance)[ctx.VertexEntry(v)];
        auto result = value * as_type<float>(weights[2u*fan.y+1u].y);
        uint h = TopoRingStart(ctx,job,fan);
        for (uint i=0u; i<fan.y; ++i) {
            result += read(ctx.SrcPrev(job,h))*as_type<float>(weights[2u*i].y);
            const uint out = ctx.SrcNext(job,h);
            if (!(job.Flags & TopologyFlagLoop)) result += read(ctx.SrcNext(job,out))*as_type<float>(weights[2u*i+1u].y);
            if (i+1u==fan.y) result += read(out)*as_type<float>(weights[2u*fan.y].y);
            else h = ctx.Src(job).Opposite(out);
        }
        return result;
    }
    const TopoVertexMask mask = TopoVertexMaskOf(ctx, job, v, 0.f, job.Flags & TopologyFlagLimit);
    auto result = mask.Vertex * value;
    for (uint i = 0u; i < fan.y; ++i) {
        const uint h = ctx.SrcFanCorner(job, fan.x + i), next = ctx.SrcNext(job, h);
        const auto face = mask.FaceWeight() * TopoFaceMean(ctx, job, ctx.SrcFaceOf(job, h), read);
        result += TopoVisitsArriving(ctx, job, fan, i, h) ? face + mask.EdgeWeight(h) * read(ctx.SrcPrev(job, h)) : face;
        if (TopoVisitsLeaving(ctx, job, fan, i, next)) result += mask.EdgeWeight(next) * read(next);
    }
    return result;
}
// Treat differing endpoint values across faces or boundaries selected by boundary_mismatch as discontinuities.
template<typename Same>
inline bool TopoNonmanifoldMismatch(TopoContext ctx, device const MeshTopologyJob &job, uint2 fan, Same same, bool boundary_mismatch) {
    const auto src = ctx.Src(job);
    bool mismatch = false;
    TopoVertexEdges(ctx, job, fan, [&](uint x) {
        mismatch = mismatch || (boundary_mismatch && TopoBoundaryEdge(ctx, job, x));
        const uint edge = src.Edge(x);
        uint near = x, far = near;
        bool first = true;
        for (uint j = 0u; j < fan.y && !mismatch; ++j) {
            const uint c = ctx.SrcFanCorner(job, fan.x + j), next = ctx.SrcNext(job, c);
            for (uint side = 0u; side < 2u; ++side) {
                if (src.Edge(side ? next : c) != edge) continue;
                const uint at = c, across = side ? next : ctx.SrcPrev(job, c);
                mismatch = mismatch || (!first && (!same(at, near) || !same(across, far)));
                if (first) {
                    near = at;
                    far = across;
                    first = false;
                }
            }
        }
    });
    return mismatch;
}
// Group equal fan values in rotational order and record counts, endpoints and interior edges.
// Classify differing far values as discontinuous and other edges by infinite, partial or decaying sharpness.
struct TopoValueSpan {
    uint Size, Runs, Start, End, Discontinuous, Infinite, SemiSharp, ChildSemiSharp, FirstDiscontinuous, Transitions;
    float TransitionSum, Hold;
};
// Apply vertex masks where all face values agree and every edge is continuous.
// At discontinuities preserve sharp corners and crease along region boundaries elsewhere.
template<typename Read,typename Same>
inline auto TopoFaceVaryingVertex(TopoContext ctx, device const MeshTopologyJob &job, uint c, Read read, Same same) {
    const auto src = ctx.Src(job);
    const auto corners = ctx.SrcCorners(job);
    const uint v = corners[c];
    const uint2 fan = ctx.SrcFan(job, v);
    const uint n = fan.y, mode = TopoFaceVarying(job);
    const auto value = read(c);
    // Preserve values at infinitely sharp wire vertices.
    if (TopoWireCorners(ctx, job, fan)) return value;
    const bool linear_boundaries = mode == uint(FaceVaryingInterpolation::Boundaries) || mode == uint(FaceVaryingInterpolation::All);
    const bool corners_sharp = mode != uint(FaceVaryingInterpolation::None);
    // Treat non-manifold topology mismatches as sharp corners.
    if (TopoNonmanifoldVertex(ctx, job, v)) {
        const bool mismatch = TopoNonmanifoldMismatch(ctx, job, fan, same, linear_boundaries || (n == 1u && corners_sharp && !(job.Flags & TopologyFlagSharpCorners)));
        return mismatch ? value : TopoFaceVaryingMask(ctx, job, v, fan, value, read);
    }
    const auto previous = [&](uint corner) { return ctx.SrcPrev(job, src.Opposite(corner)); };
    const auto following = [&](uint corner) { return src.Opposite(ctx.SrcNext(job, corner)); };
    // Start all corners at the same boundary or first fan corner.
    uint first = c;
    bool boundary = false;
    for (uint i = 0u; i < n; ++i) {
        if (TopoBoundaryEdge(ctx, job, first)) {
            boundary = true;
            break;
        }
        first = previous(first);
        if (first == c) break;
    }
    if (!boundary) first = ctx.SrcFanCorner(job, fan.x);
    const auto corner_at = [&](uint position) {
        uint corner = first;
        for (uint i = 0u; i < position; ++i) corner = following(corner);
        return corner;
    };
    // Require matching values at both endpoints for continuity.
    const auto discontinuous = [&](uint before, uint after) {
        return !same(before,after) || !same(ctx.SrcNext(job, before), ctx.SrcPrev(job, after));
    };
    bool mismatch = boundary && (linear_boundaries || (n == 1u && corners_sharp && !(job.Flags & TopologyFlagSharpCorners)));
    // Stop counting distinct values at three.
    uint other=c;
    bool has_other = false, has_third = false;
    {
        uint corner = first, before = boundary ? InvalidOffset : previous(first);
        for (uint i = 0u; i < n; ++i) {
            mismatch = mismatch || (before != InvalidOffset && discontinuous(before, corner));
            const uint x = corner;
            if (!has_other && !same(x,c)) {
                other = x;
                has_other = true;
            }
            has_third = has_third || (!same(x,c) && !same(x, other));
            before = corner;
            if (i + 1u < n) corner = following(corner);
        }
    }
    const uint values = 1u + uint(has_other) + uint(has_third);
    if (!mismatch) return TopoFaceVaryingMask(ctx, job, v, fan, value, read);
    const auto span_of = [&](uint x) {
        TopoValueSpan span{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, InvalidOffset, 0u, 0.f, 0.f};
        uint corner = first, before = boundary ? InvalidOffset : previous(first);
        for (uint i = 0u; i < n; ++i) {
            const bool in = same(corner,x), before_in = before != InvalidOffset && same(before,x);
            if (in) {
                ++span.Size;
                if (!before_in) {
                    ++span.Runs;
                    span.Start = i;
                } else if (discontinuous(before, corner)) {
                    ++span.Discontinuous;
                    if (span.FirstDiscontinuous == InvalidOffset) span.FirstDiscontinuous = i;
                } else {
                    const float sharpness = TopoEdgeSharpness(ctx, job, corner);
                    span.Infinite += sharpness >= 10.f ? 1u : 0u;
                    span.SemiSharp += sharpness > 0.f && sharpness < 10.f ? 1u : 0u;
                    span.ChildSemiSharp += TopoChildSharpness(sharpness) > 0.f && sharpness < 10.f ? 1u : 0u;
                    if ((job.Flags & TopologyFlagLimit) && sharpness < 10.f && sharpness > span.Hold + 1.f) {
                        const float hold = ceil(sharpness)-1.f;
                        if (hold > span.Hold) {
                            span.Hold = hold;
                            span.Transitions = 0u;
                            span.TransitionSum = 0.f;
                        }
                    }
                    if (sharpness > span.Hold && sharpness <= span.Hold + 1.f) {
                        span.TransitionSum += sharpness - span.Hold;
                        ++span.Transitions;
                    }
                }
            }
            before = corner;
            if (i + 1u < n) corner = following(corner);
        }
        if (span.Runs == 0u) {
            // Bound a shared value at an interior vertex by the first discontinuous edge.
            span.Runs = 1u;
            span.Start = span.FirstDiscontinuous == InvalidOffset ? 0u : span.FirstDiscontinuous;
            span.Discontinuous -= min(span.Discontinuous, 1u);
        }
        span.Discontinuous += span.Runs - 1u;
        span.End = (span.Start + span.Size - 1u) % n;
        return span;
    };
    const float sharpness = TopoVertexSharpness(ctx, job, v, n, boundary ? n + 1u : n);
    const bool dependent = mode == uint(FaceVaryingInterpolation::CornersPlus1) || mode == uint(FaceVaryingInterpolation::CornersPlus2);
    const bool plus2 = mode == uint(FaceVaryingInterpolation::CornersPlus2);
    bool all_sharp = linear_boundaries || sharpness >= 10.f || (dependent && values > 2u) || ((plus2 || linear_boundaries) && values == 1u && !boundary);
    const TopoValueSpan span = span_of(c);
    TopoValueSpan other_span = span;
    bool dependent_sharpen = false;
    if (!all_sharp && dependent && values == 2u && has_other) {
        other_span = span_of(other);
        all_sharp = span.Infinite || other_span.Infinite || span.Discontinuous || other_span.Discontinuous || (plus2 && (span.Size == 1u || other_span.Size == 1u));
        dependent_sharpen = (span.SemiSharp > 0u) != (other_span.SemiSharp > 0u);
    }
    if (span.Discontinuous || all_sharp || span.Infinite || (span.Size == 1u && corners_sharp)) return value;
    const bool semi_sharp = span.SemiSharp > 0u || (sharpness > 0.f && sharpness < 10.f);
    // A semi-sharp value stays a corner while its vertex, or an edge within its region, stays semi-sharp in the child level.
    // A value semi-sharp through the other value's region stays a corner while any edge at the vertex does.
    if (!(job.Flags & TopologyFlagLimit) && (semi_sharp || dependent_sharpen)) {
        bool child_edges = false;
        TopoVertexEdges(ctx, job, fan, [&](uint h) {
            const float s = TopoEdgeSharpness(ctx, job, h);
            child_edges = child_edges || (TopoChildSharpness(s) > 0.f && s < 10.f);
        });
        if (TopoChildSharpness(sharpness) > 0.f || (child_edges && (!semi_sharp || span.ChildSemiSharp > 0u))) return value;
    }
    // Each fully sharp step halves the distance to both endpoints. Blend the
    // final fractional step before applying the stationary cubic crease mask.
    const auto active = dependent_sharpen && !semi_sharp ? other_span : span;
    const float hold = max(active.Hold,ceil(sharpness)-1.f);
    uint transitions = active.Hold == hold ? active.Transitions : 0u;
    float sum = active.Hold == hold ? active.TransitionSum : 0.f;
    if (sharpness > hold) {
        sum += sharpness-hold;
        ++transitions;
    }
    const float corner_weight = transitions ? min(sum / float(transitions),1.f) : 0.f;
    const auto ends = read(ctx.SrcPrev(job, corner_at(span.Start))) + read(ctx.SrcNext(job, corner_at(span.End)));
    const float w = (job.Flags & TopologyFlagLimit) ? exp2(-hold)*(2.f-corner_weight)/12.f : (1.f - corner_weight) * .125f;
    return (1.f - 2.f*w) * value + w*ends;
}
// Use the source face mean for face points and the corresponding interpolation rule for edge and vertex points.
// Evaluate face means in a fixed order for identical corner values.
template<typename Read>
inline auto TopoFaceVaryingValue(TopoContext ctx, device const MeshTopologyJob &job, device const uint *map, NamedAttributeRef indices, Read read, bool vertex_channel = false) {
    const auto same=[&](uint a,uint b){return (indices.ValuesSlot==InvalidSlot || TopoCornerIndex(ctx,indices,a)==TopoCornerIndex(ctx,indices,b)) && all(read(a)==read(b));};
    if (map[0] == TopoProvenanceMap) return TopoFaceMean(ctx, job, ctx.SrcFaceOf(job, ctx.Provenance(job)[map[1]].x), read);
    if (as_type<float>(map[4]) != 0.f) return TopoFaceVaryingEdge(ctx, job, map[0], map[1], read,same);
    if (vertex_channel) {
        const uint v = ctx.SrcCorners(job)[map[0]];
        return TopoFaceVaryingMask(ctx,job,v,ctx.SrcFan(job,v),read(map[0]),read);
    }
    return TopoFaceVaryingVertex(ctx, job, map[0], read,same);
}

template<typename Count>
inline uint TopoWritePairs(TopoContext ctx, device const MeshTopologyJob &job, uint first, Count count) {
    device packed_uint2 *pairs = ctx.Provenance(job);
    return count([&](uint k, uint source, float weight) { pairs[first + k] = packed_uint2(source, as_type<uint>(weight)); });
}

inline uint TopoSubdivideFace(TopoContext ctx, device const MeshTopologyJob &job, uint f, thread SubdivideEmitter &emitter) {
    SubdivideLoop loop = TopoSplitLoop(ctx, job, f);
    const uint2 range = ctx.SrcFaceRange(job, f);
    const uint n = range.y - range.x;
    TopoSubdivideExpand(ctx, job, f, loop);
    const uint k = loop.CutEdges;
    if (TopoJunctions(job)) {
        emitter.Whole(loop, ctx.SrcSelectedFace(job, f));
        return 0u;
    }
    if (job.Flags & TopologyFlagPlaneCuts) {
        const auto corners = ctx.SrcCorners(job);
        const auto side = [&](uint h) { return ctx.PlaneSide(job, ctx.SrcPosition(job, corners[h])); };
        uint crossings[2], count = 0u;
        for (uint i = 0u; i < loop.Length; ++i) {
            if (!loop.Cut[i]) {
                const uint h = loop.SourceA[i];
                if (side(h) != PlaneSideKind::On) continue;
                const PlaneSideKind before = side(ctx.SrcPrev(job, h)), after = side(ctx.SrcNext(job, h));
                if (before == after || before == PlaneSideKind::On || after == PlaneSideKind::On) continue;
            }
            if (count < 2u) crossings[count] = i;
            ++count;
        }
        if (count == 2u) {
            loop.Chords[0] = packed_uint2(crossings[0], crossings[1]);
            TopoSubdivideByChords(emitter, loop, 1u);
            return 0u;
        }
    }
    if (k == n && TopoSurface(job) && !(job.Flags & TopologyFlagLoop)) return TopoSubdivideFacePoint(ctx, job, f, loop, emitter);
    uint cuts = 0u;
    bool uniform = true;
    for (uint h = range.x; h < range.y; ++h) {
        if (!TopoEdgeCut(ctx, job, h)) continue;
        const uint count = TopoEdgeCuts(ctx, job, h);
        uniform = uniform && (cuts == 0u || count == cuts);
        cuts = count;
    }
    if (!uniform && k == n && (n == 3u || n == 4u)) return TopoSubdividePartition(ctx, job, f, loop, emitter);
    if (k < 2u || !uniform || (k > 2u && n != 4u && n != 3u)) {
        emitter.Whole(loop, ctx.SrcSelectedFace(job, f));
        return 0u;
    }
    if ((n == 4u || n == 3u) && k == n) {
        const bool quad = n == 4u;
        const uint c = cuts;
        const SubdivideGrid grid{c, ctx.Counts(job, TopoCountVertices)[ctx.FaceEntry(job, f)],
            uint4(range.x, range.x + 1u, range.x + 2u, range.x + (quad ? 3u : 2u)), quad};
        const auto corners = ctx.SrcCorners(job);
        const uint4 sources = uint4(corners[grid.Corners.x], corners[grid.Corners.y], corners[grid.Corners.z], corners[grid.Corners.w]);
        for (uint row = 1u; row < (quad ? c + 1u : c); ++row) {
            for (uint column = 1u; column + 1u < grid.RowLength(row); ++column) {
                const uint d = grid.Interior(row, column);
                const float2 weight = grid.Weights(row, column);
                if (job.Flags & TopologyFlagBezier) {
                    const float4 weights = TopoBilinearWeights(weight.x, weight.y);
                    const uint first = emitter.Provenance(true, [&](uint k) { return quad ? weights[k] : (k == 2u ? weights.z + weights.w : weights[k]); });
                    if (emitter.Emit) {
                        ctx.WriteVertexProvenance(job, d, first, n, f);
                        ctx.SelectDstVertex(job, d);
                    }
                } else if (emitter.Emit) {
                    ctx.WriteVertexMap4(job, d, sources, weight.x, weight.y);
                    ctx.SelectDstVertex(job, d);
                }
            }
        }
        for (uint row = 0u; row <= c; ++row) {
            const uint length = grid.RowLength(row);
            for (uint column = 0u; column + 1u < length; ++column) {
                const uint2 a{row, column}, b{row, column + 1u}, d{row + 1u, column};
                if (quad) {
                    const uint2 cells[4] = {a, b, uint2(row + 1u, column + 1u), d};
                    emitter.GridPolygon<4u>(grid, loop, cells);
                } else {
                    const uint2 cells[3] = {a, b, d};
                    emitter.GridPolygon<3u>(grid, loop, cells);
                    if (column + 2u < length) {
                        const uint2 next[3] = {b, uint2(row + 1u, column + 1u), d};
                        emitter.GridPolygon<3u>(grid, loop, next);
                    }
                }
            }
        }
        return quad ? c * c : c > 1u ? (c - 1u) * c / 2u : 0u;
    }
    uint chord_count = 0u;
    if (k == 2u) {
        const uint a = loop.CutStart;
        uint b = (a + cuts) % loop.Length;
        for (uint step = 0u; step < loop.Length && !(loop.Cut[b] && !loop.Cut[(b + loop.Length - 1u) % loop.Length]); ++step) b = (b + 1u) % loop.Length;
        const uint b_last = (b + cuts - 1u) % loop.Length;
        for (uint j = 0u; j < cuts; ++j) {
            loop.Chords[chord_count++] = packed_uint2((a + j) % loop.Length, (b_last + loop.Length - j) % loop.Length);
        }
    } else {
        // Blender's three-edge quad pattern indexes the expanded loop from the first cut of the run's first selected edge.
        uint rotation = loop.CutStart;
        for (uint corner = 0u; corner < loop.Length; ++corner) {
            const uint i = (loop.CutStart + corner) % loop.Length;
            const uint before = (i + loop.Length - 1u) % loop.Length;
            if (loop.Cut[i] && !loop.Cut[before] && !loop.Selected[before]) {
                rotation = i;
                break;
            }
        }
        const auto at = [&](uint index) { return (rotation + index) % loop.Length; };
        const uint c = cuts;
        uint add = 0u;
        for (uint i = 0u; i < c; ++i) {
            if (i == c / 2u) {
                if (c % 2u != 0u) loop.Chords[chord_count++] = packed_uint2(at(c - i - 1u + add), at(i + c + 1u));
                add = c * 2u + 2u;
            }
            loop.Chords[chord_count++] = packed_uint2(at(c - i - 1u + add), at(i + c + 1u));
        }
        for (uint i = 0u; i < c / 2u + 1u; ++i) {
            loop.Chords[chord_count++] = packed_uint2(at(i), at((c - i) + c * 2u + 1u));
        }
    }
    TopoSubdivideByChords(emitter, loop, chord_count);
    return 0u;
}

// Connect and edge rotation split a source or dissolved loop between consecutive cut corners by walking its boundary.
// A connect cuts at the selected vertices. An edge rotation cuts at the corner after each side of the rotated edge.
inline bool TopoConnectCuts(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    if (job.Op == MeshTopologyOp::RotateEdges) return TopoEdgeDissolved(ctx, job, ctx.SrcPrev(job, h));
    return ctx.SrcSelectedVertex(job, ctx.SrcCorners(job)[h]);
}
struct TopoConnectMeasure {
    uint Start, FirstSelected, Length, Selected, Ears, EarCorners, FirstGap;
};
inline TopoConnectMeasure TopoMeasureConnect(TopoContext ctx, device const MeshTopologyJob &job, uint f) {
    const uint start = TopoLoopStart(ctx, job, f);
    TopoConnectMeasure result{start, InvalidOffset, 0u, 0u, 0u, 0u, 0u};
    uint previous_selected = 0u, first_selected = 0u, h = start;
    if (start == InvalidOffset) return result;
    do {
        if (TopoCornerKept(ctx, job, h)) {
            if (TopoConnectCuts(ctx, job, h)) {
                if (result.Selected == 0u) {
                    result.FirstSelected = h;
                    first_selected = result.Length;
                } else {
                    const uint gap = result.Length - previous_selected;
                    if (gap >= 2u) { ++result.Ears; result.EarCorners += gap + 1u; }
                }
                previous_selected = result.Length;
                ++result.Selected;
            }
            ++result.Length;
        }
        h = TopoNextBoundary(ctx, job, h);
    } while (h != start);
    if (result.Selected > 1u) {
        result.FirstGap = first_selected + result.Length - previous_selected;
        if (result.FirstGap >= 2u) { ++result.Ears; result.EarCorners += result.FirstGap + 1u; }
    }
    return result;
}

// Whether the two faces of the region `root` exchange their edge for the one between the corners after its sides.
// Neither face is in another rotation, and the new edge is new to the mesh and to every other rotation and lies inside the joined loop.
inline bool TopoRotates(TopoContext ctx, device const MeshTopologyJob &job, uint root) {
    const auto corners = ctx.SrcCorners(job);
    const auto vertices = ctx.SrcVertexDomain(job);
    const uint2 dissolved = TopoFaceDissolved(ctx, job, root);
    if (dissolved.x == 0u) return true;
    const uint opposite = ctx.SrcOpposite(job, dissolved.y);
    if (dissolved.x > 1u || TopoFaceDissolved(ctx, job, ctx.SrcFaceOf(job, opposite)).x > 1u) return false;
    const uint first = ctx.SrcNext(job, dissolved.y), second = ctx.SrcNext(job, opposite);
    const uint a = corners[first], b = corners[second];
    if (ctx.Src(job).EdgeBetween(vertices.Handle(a), vertices.Handle(b)) != InvalidOffset) return false;
    for (const uint corner : ctx.SrcFaceCorners(job, a)) {
        if (corner == first || ctx.SrcFaceOf(job, corner) == InvalidOffset) continue;
        const uint other = ctx.SrcPrev(job, corner);
        if (TopoEdgeDissolved(ctx, job, other) && corners[ctx.SrcNext(job, ctx.SrcOpposite(job, other))] == b) return false;
    }
    // Twice the area vectors of the loop's two parts, with `a` as the origin.
    const float3 origin = ctx.SrcPosition(job, a), chord = ctx.SrcPosition(job, b) - origin;
    float3 parts[2] = {float3(0.f), float3(0.f)};
    float3 previous = float3(0.f);
    uint part = 0u, h = first;
    do {
        h = TopoNextBoundary(ctx, job, h);
        const float3 p = ctx.SrcPosition(job, corners[h]) - origin;
        parts[part] += cross(previous, p);
        previous = p;
        if (h == second) part = 1u;
    } while (h != first);
    const float3 normal = parts[0] + parts[1];
    if (dot(parts[0], normal) <= 0.f || dot(parts[1], normal) <= 0.f) return false;
    do {
        const uint next = TopoNextBoundary(ctx, job, h);
        const float3 p = ctx.SrcPosition(job, corners[next]) - origin, edge = p - previous;
        // The new edge crosses an edge of the loop, or passes through its vertex. The edges at the ends of the new one meet it only there.
        if (h != first && h != second && next != first && next != second &&
            dot(normal, cross(chord, previous)) * dot(normal, cross(chord, p)) <= 0.f &&
            dot(normal, cross(edge, -previous)) * dot(normal, cross(edge, chord - previous)) < 0.f) return false;
        previous = p;
        h = next;
    } while (h != first);
    return true;
}

inline uint2 TopoConnectOutputs(TopoConnectMeasure m) {
    if (m.Length < 3u) return uint2(0u);
    if (m.Selected < 3u) return m.Selected == 2u && m.Ears == 2u ? uint2(2u, m.EarCorners) : uint2(1u, m.Length);
    return uint2(m.Ears + 1u, m.EarCorners + m.Selected);
}

inline void TopoConnectWriteCorner(TopoContext ctx, device const MeshTopologyJob &job, uint dst, uint h, bool chord) {
    const uint v = ctx.SrcCorners(job)[h];
    const uint output = ctx.Counts(job, TopoCountVertices)[v];
    ctx.WriteCorner(job, dst, output, h, h, 0.f, chord ? InvalidOffset : h,
        chord || (ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, h)) &&
            (job.Op != MeshTopologyOp::ConnectVertices || (job.Flags & TopologyFlagNewLoopsOnly) == 0u)), uint(chord));
}

inline uint TopoEmitLoop(TopoContext ctx, device const MeshTopologyJob &job, uint start, uint base) {
    uint h = start, written = 0u;
    do {
        if (TopoCornerKept(ctx, job, h)) TopoConnectWriteCorner(ctx, job, base + written++, h, false);
        h = TopoNextBoundary(ctx, job, h);
    } while (h != start);
    return written;
}

inline uint TopoConnectWriteEar(TopoContext ctx, device const MeshTopologyJob &job, uint f,
                               uint first, uint gap, uint face, uint base) {
    uint h = first;
    uint written = 0u;
    while (written <= gap) {
        if (TopoCornerKept(ctx, job, h)) {
            TopoConnectWriteCorner(ctx, job, base + written, h, written == 0u);
            ++written;
        }
        h = TopoNextBoundary(ctx, job, h);
    }
    TopoEmitFace(ctx, job, face, base, written, f, true);
    return written;
}

inline void TopoEmitConnect(TopoContext ctx, device const MeshTopologyJob &job, uint f, uint face, uint base) {
    const TopoConnectMeasure m = TopoMeasureConnect(ctx, job, f);
    const uint2 output = TopoConnectOutputs(m);
    if (output.x == 0u) return;
    const uint start = m.Selected ? m.FirstSelected : m.Start;
    if (output.x == 1u && (m.Selected < 3u || m.Ears == 0u)) {
        const uint written = TopoEmitLoop(ctx, job, job.Op == MeshTopologyOp::ConnectVertices ? m.Start : start, base);
        TopoEmitFace(ctx, job, face, base, written, f, ctx.SrcSelectedFace(job, f) || TopoFaceDissolved(ctx, job, f).x);
        return;
    }
    uint h = start, previous = start, gap = 0u;
    do {
        if (TopoCornerKept(ctx, job, h)) {
            if (TopoConnectCuts(ctx, job, h) && h != start) {
                if (gap >= 2u) {
                    base += TopoConnectWriteEar(ctx, job, f, previous, gap, face++, base);
                }
                previous = h;
                gap = 0u;
            }
            ++gap;
        }
        h = TopoNextBoundary(ctx, job, h);
    } while (h != start);
    if (gap >= 2u) base += TopoConnectWriteEar(ctx, job, f, previous, gap, face++, base);
    if (m.Selected < 3u) return;
    h = start;
    uint written = 0u;
    gap = m.FirstGap;
    do {
        if (TopoCornerKept(ctx, job, h)) {
            if (TopoConnectCuts(ctx, job, h)) {
                TopoConnectWriteCorner(ctx, job, base + written++, h, gap >= 2u);
                gap = 0u;
            }
            ++gap;
        }
        h = TopoNextBoundary(ctx, job, h);
    } while (h != start);
    TopoEmitFace(ctx, job, face, base, written, f, true);
}
