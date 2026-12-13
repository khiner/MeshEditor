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
inline bool TopoFacePoints(device const MeshTopologyJob &job) { return (job.Flags & TopologyFlagFacePoints) != 0u; }

// Every source corner reserves one original slot and `cuts` cut slots at its halfedge's domain index, so adjacent faces never share scratch.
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
            // The cuts run along the edge's representative halfedge, so a corner against it takes them in reverse order.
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

// The node grid of a triangle or quad with every edge cut `Cuts` times.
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

// Emits one output face of `count` expanded corners in `order`, with chord-arriving corners taking no source edge.
struct SubdivideEmitter {
    TopoContext Ctx;
    device const MeshTopologyJob &Job;
    uint Source;
    bool Emit;
    uint Face, Base; // The next output face and corner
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

// Splits the loop's polygon along `chord_count` chords between expanded corners and emits every resulting face.
inline void TopoSubdivideByChords(thread SubdivideEmitter &emitter, thread const SubdivideLoop &loop, uint chord_count) {
    const uint n = loop.Length;
    // Loop edge i runs from corner i to i + 1, and chord c runs from x to y in direction 0 and from y to x in direction 1.
    for (uint i = 0u; i < n; ++i) loop.Visited[i] = 0u;
    const auto distance = [&](uint from, uint to) { return (to + n - from) % n; };
    // The outgoing edge from `v` that keeps the face on the left after arriving from `u` has the largest loop distance below `u`'s.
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

// Splits a face whose edges are all cut once into a quad per corner around a face point blending the corners equally.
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
    // The expanded loop alternates cut and corner, so the cut before corner c lies on the edge arriving at it.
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

// A triangle's or quad's partition table in the job's list, holding manifold's triangulation for its sorted side divisions.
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

// Fills a triangle or quad whose edges are all cut with differing counts by its partition table.
inline uint TopoSubdividePartition(TopoContext ctx, device const MeshTopologyJob &job, uint f, thread const SubdivideLoop &loop, thread SubdivideEmitter &emitter) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    const uint n = range.y - range.x;
    uint4 divisions = uint4(0u);
    for (uint c = 0u; c < n; ++c) divisions[c] = TopoEdgeCuts(ctx, job, range.x + (c + 1u) % n) + 1u;
    const SortedDivisions sorted_divisions = SortDivisions(divisions);
    const uint4 sorted = sorted_divisions.Sorted, order = sorted_divisions.Order;
    const TopoPartition table = TopoFindPartition(ctx, job, sorted);
    // A reflected triangle sort reads its sides backwards and winds its triangles the other way.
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

// Emits Catmull-Clark's vertex mask over the vertex's fan as provenance pairs and returns their count.
template<typename Emit>
inline uint TopoCatmullClarkVertex(TopoContext ctx, device const MeshTopologyJob &job, uint v, Emit emit) {
    const uint2 fan = ctx.SrcFan(job, v);
    const auto src = ctx.Src(job);
    const auto corners = ctx.SrcCorners(job);
    uint boundary = 0u, pairs = 0u;
    uint neighbors[2] = {InvalidOffset, InvalidOffset};
    for (uint i = 0u; i < fan.y; ++i) {
        const uint h = ctx.SrcFanCorner(job, fan.x + i), next = ctx.SrcNext(job, h);
        if (src.Opposite(h) == InvalidOffset) {
            if (boundary < 2u) neighbors[boundary] = ctx.SrcFrom(job, h);
            ++boundary;
        }
        if (src.Opposite(next) == InvalidOffset) {
            if (boundary < 2u) neighbors[boundary] = corners[next];
            ++boundary;
        }
    }
    const uint n = fan.y;
    if (boundary == 0u && n >= 3u) {
        const float share = 1.f / float(n * n);
        for (uint i = 0u; i < n; ++i) {
            const uint h = ctx.SrcFanCorner(job, fan.x + i);
            const uint2 range = ctx.SrcFaceRange(job, ctx.SrcFaceOf(job, h));
            for (uint c = range.x; c < range.y; ++c) emit(pairs++, corners[c], share / float(range.y - range.x));
            emit(pairs++, ctx.SrcFrom(job, h), share);
        }
        emit(pairs++, v, float(n - 2u) / float(n));
        return pairs;
    }
    if (boundary == 2u) {
        emit(pairs++, v, .75f);
        emit(pairs++, neighbors[0], .125f);
        emit(pairs++, neighbors[1], .125f);
        return pairs;
    }
    return 0u;
}
// Emits Catmull-Clark's edge mask for an interior edge's cut over its ends and both faces' corners, and returns the pair count.
template<typename Emit>
inline uint TopoCatmullClarkEdge(TopoContext ctx, device const MeshTopologyJob &job, uint h, Emit emit) {
    const uint opposite = ctx.Src(job).Opposite(h);
    if (opposite == InvalidOffset || ctx.Src(job).HalfedgeFace(opposite) == InvalidOffset) return 0u;
    const auto corners = ctx.SrcCorners(job);
    uint pairs = 0u;
    emit(pairs++, ctx.SrcFrom(job, h), .25f);
    emit(pairs++, corners[h], .25f);
    for (uint side = 0u; side < 2u; ++side) {
        const uint2 range = ctx.SrcFaceRange(job, ctx.SrcFaceOf(job, side ? opposite : h));
        for (uint c = range.x; c < range.y; ++c) emit(pairs++, corners[c], .25f / float(range.y - range.x));
    }
    return pairs;
}
inline uint TopoFaceVarying(device const MeshTopologyJob &job) { return (job.Flags >> TopologyFaceVaryingShift) & 7u; }
// Whether a face-point subdivision places its points by its rule set in place of Catmull-Clark's masks with creased boundary edges.
inline bool TopoSubdivisionRules(device const MeshTopologyJob &job) {
    return (job.Flags & (TopologyFlagCreased | TopologyFlagBilinear | TopologyFlagSharpCorners | TopologyFlagBoundaryHoles | TopologyFlagSmoothTriangles)) != 0u || job.BaseVertexCount != 0u;
}
// Whether the job's source is non-manifold and its pipeline applies the non-manifold rules.
inline bool TopoNonmanifold(device const MeshTopologyJob &job) { return !Manifold && job.BaseVertexCount != 0u; }
// A level lowers a finite sharpness by one, and 10 or more stays infinitely sharp.
inline float TopoChildSharpness(float sharpness) { return sharpness >= 10.f ? 10.f : sharpness > 1.f ? sharpness - 1.f : 0.f; }
// A crease attribute's sharpness at a source element's handle, or zero without the attribute.
inline float TopoCreaseAt(TopoContext ctx, device const MeshTopologyJob &job, uint attribute, uint handle) {
    return attribute == InvalidOffset ? 0.f : as_type<float>(TopoReadAttribute(ctx, TopoAttribute(ctx, job, attribute), handle).x);
}
// The edge walks below skip a vertex's wire corners, which have no next corner.
// A vertex at a wire edge takes the wire rules of TopoSubdivideVertexMask and TopoFaceVaryingVertex, so the vertex walks below never reach a wire corner.
// The face sides of halfedge h's edge, which are its halfedges arriving at or leaving h's vertex.
inline uint TopoEdgeSides(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    const auto src = ctx.Src(job);
    const uint edge = src.Edge(h);
    uint sides = 0u;
    for (const uint c : ctx.SrcFaceCorners(job, ctx.SrcCorners(job)[h])) sides += (src.Edge(c) == edge ? 1u : 0u) + (src.Edge(ctx.SrcNext(job, c)) == edge ? 1u : 0u);
    return sides;
}
// Whether halfedge h's edge borders fewer than two faces.
// In a non-manifold source an edge's extra sides have no opposite, so the edge's sides tell a boundary.
inline bool TopoBoundaryEdge(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    const uint opposite = ctx.Src(job).Opposite(h);
    if (opposite == InvalidOffset) return !TopoNonmanifold(job) || TopoEdgeSides(ctx, job, h) < 2u;
    return ctx.Src(job).HalfedgeFace(h) == InvalidOffset || ctx.Src(job).HalfedgeFace(opposite) == InvalidOffset;
}
// Whether halfedge h's edge is non-manifold as OpenSubdiv tags it: more than two face sides, or two winding one way.
inline bool TopoNonmanifoldEdge(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    if (!TopoNonmanifold(job)) return false;
    const uint sides = TopoEdgeSides(ctx, job, h);
    return sides > 2u || (sides == 2u && ctx.Src(job).Opposite(h) == InvalidOffset);
}
// The sharpness of halfedge h's edge, infinite on a boundary and at a non-manifold edge.
inline float TopoEdgeSharpness(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    return TopoBoundaryEdge(ctx, job, h) || TopoNonmanifoldEdge(ctx, job, h) ? 10.f : TopoCreaseAt(ctx, job, job.CreaseEdgeAttribute, ctx.SrcEdgeDomain(job).Handle(ctx.SrcEdge(job, h)));
}
// Whether fan corner i's arriving halfedge h visits its edge, which in a non-manifold source only the first fan corner on the edge does.
inline bool TopoVisitsArriving(TopoContext ctx, device const MeshTopologyJob &job, uint2 fan, uint i, uint h) {
    if (!TopoNonmanifold(job)) return true;
    const uint edge = ctx.Src(job).Edge(h);
    for (uint j = 0u; j < i; ++j) {
        if (ctx.Src(job).Edge(ctx.SrcFanCorner(job, fan.x + j)) == edge) return false;
    }
    return true;
}
// Whether fan corner i's leaving halfedge `next` visits its edge: a boundary edge, or in a non-manifold source an edge no fan corner arrives on and no earlier fan corner leaves on.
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
// Visits each face edge at a vertex once, as a halfedge of a fan face: each fan corner's arriving halfedge, then each halfedge leaving the vertex on an edge no fan corner arrives on.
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
// Whether OpenSubdiv tags the vertex non-manifold: an edge at it is non-manifold, or its faces make more than one fan.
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
    // One fan reaches every face at the vertex from its first boundary corner, or from any corner without a boundary.
    uint reached = 1u;
    for (uint c = start; reached < fan.y; ++reached) {
        c = src.Opposite(ctx.SrcNext(job, c));
        if (c == InvalidOffset || c == start) break;
    }
    return reached != fan.y;
}
// Whether a non-manifold vertex lies on an interior crease of two non-manifold edges, which OpenSubdiv leaves unsharpened.
// The two edges have the same face sides, the vertex's other edges two each, and each face run leaving one of the two edges ends at the other, the runs together covering the vertex's faces.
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
// The vertex's own sharpness, infinite at a boundary vertex of one face where the job sharpens corners, and at a non-manifold base vertex off an interior non-manifold crease.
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
// A vertex point's blend of Catmull-Clark's smooth, crease and corner masks: the vertex's weight, the smooth mask's share of each edge's and face's weight, and each crease's two edges with the weight of each.
// A vertex whose rule changes in the level blends its parent rule's mask with its child rule's by the fractional weight of the sharpness that decays to zero.
struct TopoVertexMask {
    float Vertex, Smooth, Faces;
    uint Ends[4];
    float EndWeight[2];
    float FaceWeight() const { return Smooth / (Faces * Faces); }
    float EdgeWeight(uint h) const { return FaceWeight() + (h == Ends[0] || h == Ends[1] ? EndWeight[0] : 0.f) + (h == Ends[2] || h == Ends[3] ? EndWeight[1] : 0.f); }
};
inline TopoVertexMask TopoVertexMaskOf(TopoContext ctx, device const MeshTopologyJob &job, uint v) {
    const uint2 fan = ctx.SrcFan(job, v);
    uint edges = 0u, sharp = 0u, child_sharp = 0u, transitions = 0u;
    float transition_sum = 0.f;
    TopoVertexMask mask{0.f, 0.f, float(fan.y), {InvalidOffset, InvalidOffset, InvalidOffset, InvalidOffset}, {0.f, 0.f}};
    TopoVertexEdges(ctx, job, fan, [&](uint h) {
        ++edges;
        const float sharpness = TopoEdgeSharpness(ctx, job, h);
        if (sharpness > 0.f && sharp < 2u) mask.Ends[sharp] = h;
        if (TopoChildSharpness(sharpness) > 0.f && child_sharp < 2u) mask.Ends[2u + child_sharp] = h;
        sharp += sharpness > 0.f ? 1u : 0u;
        child_sharp += TopoChildSharpness(sharpness) > 0.f ? 1u : 0u;
        if (sharpness > 0.f && sharpness <= 1.f) {
            transition_sum += sharpness;
            ++transitions;
        }
    });
    const float sharpness = TopoVertexSharpness(ctx, job, v, fan.y, edges), child_sharpness = TopoChildSharpness(sharpness);
    if (sharpness > 0.f && child_sharpness <= 0.f) {
        transition_sum += sharpness;
        ++transitions;
    }
    const TopoVertexRule parent = TopoRuleOf(sharpness, sharp), child = TopoRuleOf(child_sharpness, child_sharp);
    const bool transition = parent != child && parent != TopoVertexRule::Smooth && parent != TopoVertexRule::Dart;
    const float weight = !transition ? 1.f : transitions ? min(transition_sum / float(transitions), 1.f) :
                                                           0.f;
    const auto add = [&](TopoVertexRule rule, float w, uint crease) {
        if (rule == TopoVertexRule::Smooth || rule == TopoVertexRule::Dart) {
            mask.Vertex += w * (mask.Faces - 2.f) / mask.Faces;
            mask.Smooth += w;
        } else if (rule == TopoVertexRule::Crease) {
            mask.Vertex += w * .75f;
            mask.EndWeight[crease] += w * .125f;
        } else {
            mask.Vertex += w;
        }
    };
    add(parent, weight, 0u);
    if (weight < 1.f) add(child, 1.f - weight, 1u);
    return mask;
}
// Emits the rule set's vertex mask as provenance pairs and returns their count.
// The pairs run over each fan face's corners, the far vertex of each edge TopoVertexEdges visits there, then the vertex itself, whatever their weights.
template<typename Emit>
inline uint TopoSubdivisionVertex(TopoContext ctx, device const MeshTopologyJob &job, uint v, Emit emit) {
    const uint2 fan = ctx.SrcFan(job, v);
    if ((job.Flags & TopologyFlagBilinear) || fan.y == 0u) return 0u;
    const TopoVertexMask mask = TopoVertexMaskOf(ctx, job, v);
    const auto corners = ctx.SrcCorners(job);
    uint pairs = 0u;
    for (uint i = 0u; i < fan.y; ++i) {
        const uint h = ctx.SrcFanCorner(job, fan.x + i), next = ctx.SrcNext(job, h);
        const uint2 range = ctx.SrcFaceRange(job, ctx.SrcFaceOf(job, h));
        for (uint c = range.x; c < range.y; ++c) emit(pairs++, corners[c], mask.FaceWeight() / float(range.y - range.x));
        if (TopoVisitsArriving(ctx, job, fan, i, h)) emit(pairs++, ctx.SrcFrom(job, h), mask.EdgeWeight(h));
        if (TopoVisitsLeaving(ctx, job, fan, i, next)) emit(pairs++, corners[next], mask.EdgeWeight(next));
    }
    emit(pairs++, v, mask.Vertex);
    return pairs;
}
// An interior edge point's weights of each end and of each face's center: Catmull-Clark's smooth mask, or its triangle-smoothing form beside a triangle, blended toward the midpoint by the edge's sharpness up to one.
inline float2 TopoEdgeMask(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    const uint2 a = ctx.SrcFaceRange(job, ctx.SrcFaceOf(job, h)), b = ctx.SrcFaceRange(job, ctx.SrcFaceOf(job, ctx.Src(job).Opposite(h)));
    const bool triangles = (job.Flags & TopologyFlagSmoothTriangles) && (a.y - a.x == 3u || b.y - b.x == 3u);
    const float face = triangles ? .5f * ((a.y - a.x == 3u ? .47f : .25f) + (b.y - b.x == 3u ? .47f : .25f)) : .25f;
    const float ends = triangles ? .5f * (1.f - 2.f * face) : .25f;
    const float crease = clamp(TopoEdgeSharpness(ctx, job, h), 0.f, 1.f);
    return float2(crease * .5f + (1.f - crease) * ends, (1.f - crease) * face);
}
// Emits the rule set's mask for an interior manifold edge's point over its ends and both faces' corners, and returns the pair count.
template<typename Emit>
inline uint TopoSubdivisionEdge(TopoContext ctx, device const MeshTopologyJob &job, uint h, Emit emit) {
    if ((job.Flags & TopologyFlagBilinear) || TopoBoundaryEdge(ctx, job, h) || TopoNonmanifoldEdge(ctx, job, h)) return 0u;
    const float2 mask = TopoEdgeMask(ctx, job, h);
    const auto corners = ctx.SrcCorners(job);
    uint pairs = 0u;
    emit(pairs++, ctx.SrcFrom(job, h), mask.x);
    emit(pairs++, corners[h], mask.x);
    for (uint side = 0u; side < 2u; ++side) {
        const uint2 range = ctx.SrcFaceRange(job, ctx.SrcFaceOf(job, side ? ctx.Src(job).Opposite(h) : h));
        for (uint c = range.x; c < range.y; ++c) emit(pairs++, corners[c], mask.y / float(range.y - range.x));
    }
    return pairs;
}
// How many of a fan's corners are wire corners.
inline uint TopoWireCorners(TopoContext ctx, device const MeshTopologyJob &job, uint2 fan) {
    uint wires = 0u;
    for (uint i = 0u; i < fan.y; ++i) wires += ctx.Src(job).HalfedgeFace(ctx.SrcFanCorner(job, fan.x + i)) == InvalidOffset ? 1u : 0u;
    return wires;
}
// Blender leaves wire edges out of OpenSubdiv's topology and makes each vertex at one infinitely sharp, so such a vertex keeps its position.
// A vertex of exactly two wire edges and no face takes the cubic B-spline's vertex mask over its chain, whose edge points are the wires' midpoints, except in the bilinear scheme.
template<typename Emit>
inline uint TopoSubdivideVertexMask(TopoContext ctx, device const MeshTopologyJob &job, uint v, Emit emit) {
    const uint2 fan = ctx.SrcFan(job, v);
    const uint wires = TopoWireCorners(ctx, job, fan);
    if (wires == 0u) return TopoSubdivisionRules(job) ? TopoSubdivisionVertex(ctx, job, v, emit) : TopoCatmullClarkVertex(ctx, job, v, emit);
    if (wires != 2u || fan.y != 2u || (job.Flags & TopologyFlagBilinear)) return 0u;
    emit(0u, v, .75f);
    emit(1u, ctx.SrcFrom(job, ctx.SrcFanCorner(job, fan.x)), .125f);
    emit(2u, ctx.SrcFrom(job, ctx.SrcFanCorner(job, fan.x + 1u)), .125f);
    return 3u;
}
template<typename Emit>
inline uint TopoSubdivideEdgeMask(TopoContext ctx, device const MeshTopologyJob &job, uint h, Emit emit) {
    return TopoSubdivisionRules(job) ? TopoSubdivisionEdge(ctx, job, h, emit) : TopoCatmullClarkEdge(ctx, job, h, emit);
}
// Whether a source face touches a vertex with a boundary edge short of infinitely sharp, which the base level of a subdivision without boundary interpolation makes a hole.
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

// Corner values compare equal where a source authored one value for them.
template<typename T>
inline bool TopoSameValue(T a, T b) { return all(a == b); }
template<typename Read>
inline auto TopoFaceMean(TopoContext ctx, device const MeshTopologyJob &job, uint f, Read read) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    auto sum = read(range.x);
    for (uint c = range.x + 1u; c < range.y; ++c) sum += read(c);
    return sum / float(range.y - range.x);
}
// The value at the point of source halfedge h's edge in its face, whose previous corner is `a`.
// An interior manifold edge with the same values in both faces takes the edge mask over them, and any other edge its face's midpoint.
template<typename Read>
inline auto TopoFaceVaryingEdge(TopoContext ctx, device const MeshTopologyJob &job, uint a, uint h, Read read) {
    const auto from = read(a), to = read(h);
    if (TopoBoundaryEdge(ctx, job, h) || TopoNonmanifoldEdge(ctx, job, h)) return .5f * (from + to);
    // The opposite face's corner at a's vertex is the opposite halfedge, and its corner at h's vertex the one before it.
    const uint opposite = ctx.Src(job).Opposite(h);
    if (!TopoSameValue(read(opposite), from) || !TopoSameValue(read(ctx.SrcPrev(job, opposite)), to)) return .5f * (from + to);
    // Both faces evaluate the mask from the edge's lesser halfedge, so their corners hold one value.
    const uint g = min(h, opposite), other = max(h, opposite);
    const float2 mask = TopoEdgeMask(ctx, job, g);
    return mask.x * (read(ctx.SrcPrev(job, g)) + read(g)) + mask.y * (TopoFaceMean(ctx, job, ctx.SrcFaceOf(job, g), read) + TopoFaceMean(ctx, job, ctx.SrcFaceOf(job, other), read));
}
// The value at a vertex point by the vertex's mask over its faces' means and its edges' far values, where the values at the vertex and across each edge there agree.
template<typename T, typename Read>
inline T TopoFaceVaryingMask(TopoContext ctx, device const MeshTopologyJob &job, uint v, uint2 fan, T value, Read read) {
    const TopoVertexMask mask = TopoVertexMaskOf(ctx, job, v);
    auto result = mask.Vertex * value;
    for (uint i = 0u; i < fan.y; ++i) {
        const uint h = ctx.SrcFanCorner(job, fan.x + i), next = ctx.SrcNext(job, h);
        const auto face = mask.FaceWeight() * TopoFaceMean(ctx, job, ctx.SrcFaceOf(job, h), read);
        result += TopoVisitsArriving(ctx, job, fan, i, h) ? face + mask.EdgeWeight(h) * read(ctx.SrcPrev(job, h)) : face;
        if (TopoVisitsLeaving(ctx, job, fan, i, next)) result += mask.EdgeWeight(next) * read(next);
    }
    return result;
}
// Whether a non-manifold vertex's values mismatch its topology: an edge there holds different values in its faces at either end, or the vertex is on a boundary that `boundary_mismatch` says keeps its values.
template<typename Read>
inline bool TopoNonmanifoldMismatch(TopoContext ctx, device const MeshTopologyJob &job, uint2 fan, Read read, bool boundary_mismatch) {
    const auto src = ctx.Src(job);
    bool mismatch = false;
    TopoVertexEdges(ctx, job, fan, [&](uint x) {
        mismatch = mismatch || (boundary_mismatch && TopoBoundaryEdge(ctx, job, x));
        const uint edge = src.Edge(x);
        // Each side's values at the vertex and at the far end, compared with the first side's.
        auto near = read(x), far = near;
        bool first = true;
        for (uint j = 0u; j < fan.y && !mismatch; ++j) {
            const uint c = ctx.SrcFanCorner(job, fan.x + j), next = ctx.SrcNext(job, c);
            for (uint side = 0u; side < 2u; ++side) {
                if (src.Edge(side ? next : c) != edge) continue;
                const auto at = read(c), across = read(side ? next : ctx.SrcPrev(job, c));
                mismatch = mismatch || (!first && (!TopoSameValue(at, near) || !TopoSameValue(across, far)));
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
// The fan corners at a vertex that hold one value, in rotational order: their count, how many separate runs they make, their start and end, and the edges within a run.
// An edge within a run is discontinuous where its far end's values differ, and otherwise counts as infinitely sharp, semi-sharp, or by its sharpness's decay to zero.
struct TopoValueSpan {
    uint Size, Runs, Start, End, Discontinuous, Infinite, SemiSharp, ChildSemiSharp, FirstDiscontinuous, Transitions;
    float TransitionSum;
};
// The value of source corner c at the vertex point of its vertex under the job's face-varying rule.
// Where every face at the vertex holds one value and every edge there is continuous, the value takes the vertex's mask.
// Otherwise each value region keeps its value at a sharp corner, or creases along the edges bounding its region.
template<typename Read>
inline auto TopoFaceVaryingVertex(TopoContext ctx, device const MeshTopologyJob &job, uint c, Read read) {
    const auto src = ctx.Src(job);
    const auto corners = ctx.SrcCorners(job);
    const uint v = corners[c];
    const uint2 fan = ctx.SrcFan(job, v);
    const uint n = fan.y, mode = TopoFaceVarying(job);
    const auto value = read(c);
    // A vertex at a wire edge is infinitely sharp, so each of its values stays.
    if (TopoWireCorners(ctx, job, fan)) return value;
    const bool linear_boundaries = mode == uint(FaceVaryingInterpolation::Boundaries) || mode == uint(FaceVaryingInterpolation::All);
    const bool corners_sharp = mode != uint(FaceVaryingInterpolation::None);
    // Each value at a non-manifold vertex whose values mismatch its topology is a sharp corner.
    if (TopoNonmanifoldVertex(ctx, job, v)) {
        const bool mismatch = TopoNonmanifoldMismatch(ctx, job, fan, read, linear_boundaries || (n == 1u && corners_sharp && !(job.Flags & TopologyFlagSharpCorners)));
        return mismatch ? value : TopoFaceVaryingMask(ctx, job, v, fan, value, read);
    }
    // The corner before another in rotational order, across the edge it arrives on, and the corner after it, across the edge it leaves on.
    const auto previous = [&](uint corner) { return ctx.SrcPrev(job, src.Opposite(corner)); };
    const auto following = [&](uint corner) { return src.Opposite(ctx.SrcNext(job, corner)); };
    // The walk around the vertex starts at its boundary, or else at its first fan corner, the same for each of its corners.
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
    // An edge between consecutive fan corners is discontinuous where either end's values differ between its faces.
    const auto discontinuous = [&](uint before, uint after) {
        return !TopoSameValue(read(before), read(after)) || !TopoSameValue(read(ctx.SrcNext(job, before)), read(ctx.SrcPrev(job, after)));
    };
    bool mismatch = boundary && (linear_boundaries || (n == 1u && corners_sharp && !(job.Flags & TopologyFlagSharpCorners)));
    // The vertex's distinct values counted up to three: the corner's own, the first other one, and any third.
    auto other = value;
    bool has_other = false, has_third = false;
    {
        uint corner = first, before = boundary ? InvalidOffset : previous(first);
        for (uint i = 0u; i < n; ++i) {
            mismatch = mismatch || (before != InvalidOffset && discontinuous(before, corner));
            const auto x = read(corner);
            if (!has_other && !TopoSameValue(x, value)) {
                other = x;
                has_other = true;
            }
            has_third = has_third || (!TopoSameValue(x, value) && !TopoSameValue(x, other));
            before = corner;
            if (i + 1u < n) corner = following(corner);
        }
    }
    const uint values = 1u + uint(has_other) + uint(has_third);
    if (!mismatch) return TopoFaceVaryingMask(ctx, job, v, fan, value, read);
    const auto span_of = [&](decltype(value) x) {
        TopoValueSpan span{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, InvalidOffset, 0u, 0.f};
        uint corner = first, before = boundary ? InvalidOffset : previous(first);
        for (uint i = 0u; i < n; ++i) {
            const bool in = TopoSameValue(read(corner), x), before_in = before != InvalidOffset && TopoSameValue(read(before), x);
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
                    if (sharpness > 0.f && sharpness <= 1.f) {
                        span.TransitionSum += sharpness;
                        ++span.Transitions;
                    }
                }
            }
            before = corner;
            if (i + 1u < n) corner = following(corner);
        }
        if (span.Runs == 0u) {
            // Every corner of an interior vertex holds the value, and its first discontinuous edge bounds the region.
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
    const TopoValueSpan span = span_of(value);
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
    if (semi_sharp || dependent_sharpen) {
        bool child_edges = false;
        TopoVertexEdges(ctx, job, fan, [&](uint h) {
            const float s = TopoEdgeSharpness(ctx, job, h);
            child_edges = child_edges || (TopoChildSharpness(s) > 0.f && s < 10.f);
        });
        if (TopoChildSharpness(sharpness) > 0.f || (child_edges && (!semi_sharp || span.ChildSemiSharp > 0u))) return value;
    }
    const auto fractional = [&](TopoValueSpan s) {
        uint transitions = s.Transitions;
        float sum = s.TransitionSum;
        if (sharpness > 0.f && TopoChildSharpness(sharpness) <= 0.f) {
            sum += sharpness;
            ++transitions;
        }
        return transitions ? min(sum / float(transitions), 1.f) : 0.f;
    };
    const float corner_weight = semi_sharp ? fractional(span) : dependent_sharpen ? fractional(other_span) :
                                                                                     0.f;
    const auto ends = read(ctx.SrcPrev(job, corner_at(span.Start))) + read(ctx.SrcNext(job, corner_at(span.End)));
    return ((1.f - corner_weight) * .75f + corner_weight) * value + (1.f - corner_weight) * .125f * ends;
}
// The value of an output corner of a face-point subdivision under the job's face-varying rule: its source face's mean at the face point, or its edge's or vertex's rule value.
// Every corner reads its face's mean in one order, so the corners at a face point hold one value.
template<typename Read>
inline auto TopoFaceVaryingValue(TopoContext ctx, device const MeshTopologyJob &job, device const uint *map, Read read) {
    if (map[0] == TopoProvenanceMap) return TopoFaceMean(ctx, job, ctx.SrcFaceOf(job, ctx.Provenance(job)[map[1]].x), read);
    if (as_type<float>(map[4]) != 0.f) return TopoFaceVaryingEdge(ctx, job, map[0], map[1], read);
    return TopoFaceVaryingVertex(ctx, job, map[0], read);
}

template<typename Count>
inline uint TopoWritePairs(TopoContext ctx, device const MeshTopologyJob &job, uint first, Count count) {
    device packed_uint2 *pairs = ctx.Provenance(job);
    return count([&](uint k, uint source, float weight) { pairs[first + k] = packed_uint2(source, as_type<uint>(weight)); });
}

// Returns the interior vertices the face adds: a grid's or a partition's interior, or one face point.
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
    if (k == n && TopoFacePoints(job)) return TopoSubdivideFacePoint(ctx, job, f, loop, emitter);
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

// Connect and edge rotation split a source or dissolved loop between consecutive selected corners by walking its boundary.
inline uint TopoConnectNext(TopoContext ctx, device const MeshTopologyJob &job, uint h, bool own_loop) {
    return own_loop ? ctx.SrcNext(job, h) : TopoNextBoundary(ctx, job, h);
}
inline bool TopoConnectKept(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    return !TopoVertexRemoved(ctx, job, ctx.SrcCorners(job)[h]);
}
struct TopoConnectMeasure {
    uint Start, FirstSelected, Length, Selected, Ears, EarCorners, FirstGap;
};
inline TopoConnectMeasure TopoMeasureConnect(TopoContext ctx, device const MeshTopologyJob &job, uint f, bool own_loop) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    const uint start = own_loop ? range.x : ctx.RegionStart(job)[f];
    const uint limit = own_loop ? range.y - range.x : ctx.RegionBoundary(job)[f];
    TopoConnectMeasure result{start, InvalidOffset, 0u, 0u, 0u, 0u, 0u};
    uint previous_selected = 0u, first_selected = 0u, h = start, steps = 0u;
    if (start == InvalidOffset || limit == 0u) return result;
    do {
        if (++steps > limit) return {start, InvalidOffset, 0u, 0u, 0u, 0u, 0u};
        if (TopoConnectKept(ctx, job, h)) {
            if (ctx.SrcSelectedVertex(job, ctx.SrcCorners(job)[h])) {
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
        h = TopoConnectNext(ctx, job, h, own_loop);
    } while (h != start);
    if (steps != limit) return {start, InvalidOffset, 0u, 0u, 0u, 0u, 0u};
    if (result.Selected > 1u) {
        result.FirstGap = first_selected + result.Length - previous_selected;
        if (result.FirstGap >= 2u) { ++result.Ears; result.EarCorners += result.FirstGap + 1u; }
    }
    return result;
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

inline uint TopoConnectWriteEar(TopoContext ctx, device const MeshTopologyJob &job, uint f, bool own_loop,
                               uint first, uint gap, uint face, uint base) {
    uint h = first;
    uint written = 0u;
    while (written <= gap) {
        if (TopoConnectKept(ctx, job, h)) {
            TopoConnectWriteCorner(ctx, job, base + written, h, written == 0u);
            ++written;
        }
        h = TopoConnectNext(ctx, job, h, own_loop);
    }
    TopoEmitFace(ctx, job, face, base, written, f, true);
    return written;
}

inline void TopoEmitConnect(TopoContext ctx, device const MeshTopologyJob &job, uint f, bool own_loop,
                             TopoConnectMeasure m, uint face, uint base) {
    const uint2 output = TopoConnectOutputs(m);
    if (output.x == 0u) return;
    const uint start = m.Selected ? m.FirstSelected : m.Start;
    if (output.x == 1u && (m.Selected < 3u || m.Ears == 0u)) {
        const uint whole_start = job.Op == MeshTopologyOp::ConnectVertices ? m.Start : start;
        uint h = whole_start, written = 0u;
        do {
            if (TopoConnectKept(ctx, job, h)) TopoConnectWriteCorner(ctx, job, base + written++, h, false);
            h = TopoConnectNext(ctx, job, h, own_loop);
        } while (h != whole_start);
        const uint2 source_range = ctx.SrcFaceRange(job, f);
        const bool selected = own_loop ? ctx.SrcSelectedFace(job, f) :
            ctx.SrcSelectedFace(job, f) || ctx.RegionBoundary(job)[f] != source_range.y - source_range.x;
        TopoEmitFace(ctx, job, face, base, written, f, selected);
        return;
    }
    uint h = start, previous = start, gap = 0u;
    do {
        if (TopoConnectKept(ctx, job, h)) {
            if (ctx.SrcSelectedVertex(job, ctx.SrcCorners(job)[h]) && h != start) {
                if (gap >= 2u) {
                    base += TopoConnectWriteEar(ctx, job, f, own_loop, previous, gap, face++, base);
                }
                previous = h;
                gap = 0u;
            }
            ++gap;
        }
        h = TopoConnectNext(ctx, job, h, own_loop);
    } while (h != start);
    if (gap >= 2u) base += TopoConnectWriteEar(ctx, job, f, own_loop, previous, gap, face++, base);
    if (m.Selected < 3u) return;
    h = start;
    uint written = 0u;
    gap = m.FirstGap;
    do {
        if (TopoConnectKept(ctx, job, h)) {
            if (ctx.SrcSelectedVertex(job, ctx.SrcCorners(job)[h])) {
                TopoConnectWriteCorner(ctx, job, base + written++, h, gap >= 2u);
                gap = 0u;
            }
            ++gap;
        }
        h = TopoConnectNext(ctx, job, h, own_loop);
    } while (h != start);
    TopoEmitFace(ctx, job, face, base, written, f, true);
}
