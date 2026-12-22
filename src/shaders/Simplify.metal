#include "ConnectivityRead.metal"
#include "SimplifyQuadric.metal"
#include "gpu/MeshAttributeBit.h"
#include "gpu/Simplify.h"

struct SimplifyAt {
    device const BindlessSet &B;
    uint I;
    constant SimplifyPass &Pass;
    device SimplifyJob &Job;
    SimplifyAt(device const BindlessSet &b, constant JobTablePushConstants &table, constant SimplifyPass *jobs, uint group, uint lane)
        : B(b), Pass(TileJobOf(jobs, b, table, group, I)), Job(*reinterpret_cast<device SimplifyJob *>(BindlessBufferMutable(uint, b, Pass.Job.Slot) + Pass.Job.Offset)) { I = I * JobTileThreads + lane; }
    device uint *Words(uint offset) const { return BindlessBufferMutable(uint, B, Pass.Job.Slot) + offset; }
    device uint &Elected(uint parity) const { return Words(Job.Counts)[SimplifyElected + (parity & 1u)]; }
    // Trim after convergence only if elected collapses exceed the reduction budget.
    bool Trims() const {
        device const uint *counts = Words(Job.Counts);
        return Elected((Pass.Parameter & SimplifyLastParity) != 0u) == 0u && counts[0] && counts[1] > Job.Budget;
    }
};
constant uint SimplifyLoopHeld = 4u;
constant uint SimplifyRingHeld = 24u;
// A face's corner run. Its first vertices are held, so a small face is walked without further reads.
struct SimplifyLoop {
    uint First, Count;
    uint Held[SimplifyLoopHeld];
};
struct SimplifyMesh {
    device const BindlessSet &B;
    device SimplifyJob &Job;
    uint Slot, VertexSlot, FaceNormalSlot, QuadricRun, FlagRun;
    SlotOffset SelectedBits;
    ConnectivityView Conn;
    SimplifyMesh(const thread SimplifyAt &at)
        : B(at.B), Job(at.Job), Slot(at.Pass.Job.Slot), VertexSlot(at.Job.Arenas.VertexSlot), FaceNormalSlot(at.Job.Arenas.BaseFaceNormalSlot), QuadricRun(at.Job.Quadrics), FlagRun(at.Job.Flags), SelectedBits(at.Job.Selected), Conn(at.B, at.Job.Connectivity) {}

    device uint *Words(uint offset) const { return BindlessBufferMutable(uint, B, Slot) + offset; }
    device float *Floats(uint offset) const { return reinterpret_cast<device float *>(Words(offset)); }
    device float *Quadric(uint v) const { return Floats(QuadricRun) + SimplifyQuadricWords * v; }
    float3 Position(uint v) const { return float3(BindlessBuffer(Vertex, B, VertexSlot)[Conn.VertexAddress(v)].Position); }
    float3 FaceNormal(uint f) const { return float3(BindlessBuffer(packed_float3, B, FaceNormalSlot)[Conn.FaceAddress(f)]); }
    // An edge's ends, lower handle first.
    uint2 Ends(uint e) const {
        const uint2 ends = Conn.EdgeEnds(e);
        return uint2(min(ends.x, ends.y), max(ends.x, ends.y));
    }
    bool Selected(uint v) const { return MaskBit(BindlessBuffer(uint, B, SelectedBits.Slot) + SelectedBits.Offset, v); }
    uint Flags(uint v) const { return Words(FlagRun)[v]; }
    bool Adjacent(uint v, uint n) const { return Conn.FaceSides(v, n) != 0u; }
    SimplifyLoop Loop(uint f) const {
        const uint2 range = Conn.FaceHalfedges(f);
        SimplifyLoop loop;
        loop.First = range.x;
        loop.Count = range.y - range.x;
        for (uint k = 0u; k < min(loop.Count, SimplifyLoopHeld); ++k) loop.Held[k] = Conn.VertexOf(range.x + k);
        return loop;
    }
    uint VertexAt(const thread SimplifyLoop &loop, uint k) const { return k < SimplifyLoopHeld ? loop.Held[k] : Conn.VertexOf(loop.First + k); }
    bool Has(const thread SimplifyLoop &loop, uint v) const {
        for (uint k = 0u; k < loop.Count; ++k) {
            if (VertexAt(loop, k) == v) return true;
        }
        return false;
    }
    // The vertices after and before the item's corner.
    uint2 Beside(uint2 item) const {
        const uint2 range = Conn.FaceHalfedges(item.y);
        return uint2(Conn.VertexOf(item.x + 1u < range.y ? item.x + 1u : range.x), Conn.VertexOf(item.x == range.x ? range.y - 1u : item.x - 1u));
    }
    template<typename Visit> void ForAffected(uint a, uint b, Visit visit) const {
        for (const auto item : Conn.Fan(a)) {
            if (item.y == InvalidOffset) continue;
            const SimplifyLoop loop = Loop(item.y);
            visit(item.y, loop);
        }
        for (const auto item : Conn.Fan(b)) {
            if (item.y == InvalidOffset) continue;
            const SimplifyLoop loop = Loop(item.y);
            if (!Has(loop, a)) visit(item.y, loop);
        }
    }
    // Visit the merged loop without consecutive duplicates or a repeated first vertex at the end.
    template<typename Visit> uint Replaced(const thread SimplifyLoop &loop, uint a, uint b, Visit visit) const {
        uint count = 0u, first = InvalidOffset, last = InvalidOffset;
        for (uint i = 0u; i < loop.Count; ++i) {
            uint v = VertexAt(loop, i);
            if (v == b) v = a;
            if (count && v == last) continue;
            if (first == InvalidOffset) first = v;
            last = v;
            ++count;
        }
        if (count > 1u && first == last) --count;
        uint k = 0u;
        last = InvalidOffset;
        for (uint i = 0u; i < loop.Count && k < count; ++i) {
            uint v = VertexAt(loop, i);
            if (v == b) v = a;
            if (k && v == last) continue;
            last = v;
            visit(k++, v);
        }
        return count;
    }
    // The loop once `b` joins `a`, read through MergedAt.
    SimplifyLoop Merged(const thread SimplifyLoop &loop, uint a, uint b) const {
        SimplifyLoop merged;
        merged.Count = Replaced(loop, a, b, [&](uint k, uint v) { if (k < SimplifyLoopHeld) merged.Held[k] = v; });
        return merged;
    }
    uint MergedAt(const thread SimplifyLoop &merged, const thread SimplifyLoop &loop, uint a, uint b, uint at) const {
        if (at < SimplifyLoopHeld) return merged.Held[at];
        uint found = InvalidOffset;
        Replaced(loop, a, b, [&](uint k, uint v) { if (k == at) found = v; });
        return found;
    }
    // The area vector of `count` vertices, with `a` at `position` when `moved`.
    template<typename At> float3 Area(uint count, At at, uint a, bool moved, float3 position) const {
        float3 n = float3(0.f), origin = float3(0.f), previous = float3(0.f);
        for (uint k = 0u; k < count; ++k) {
            const uint v = at(k);
            const float3 p = moved && v == a ? position : Position(v);
            if (k == 0u) origin = p;
            else if (k >= 2u) n += cross(previous - origin, p - origin);
            previous = p;
        }
        return n;
    }
};

// A boundary vertex adds the planes through its boundary edges along their faces' normals, weighted a hundredfold.
kernel void SimplifyVertexSetup(JOB_TABLE_ARGS(SimplifyPass)) {
    const SimplifyAt at{b, table, jobs, group, lane};
    const uint v = BlockHandle(at.I, b, at.Job.Vertices);
    if (v == InvalidOffset) return;
    const SimplifyMesh m{at};
    SimplifyQuadric q = SimplifyQuadric::Zero(m.Position(v));
    uint flags = m.Selected(v) ? SimplifySelected : 0u;
    for (const auto item : m.Conn.Fan(v)) {
        if (item.y == InvalidOffset) continue;
        const float3 n = m.FaceNormal(item.y);
        const float d = -dot(n, m.Position(m.Conn.VertexOf(m.Conn.FaceHalfedges(item.y).x)));
        if (isfinite(d) && length(n) > 0.f) q.Add(n, d, 1.f);
    }
    m.Conn.ForEachIncidentEdge(v, [&](uint e) {
        if (m.Conn.EdgeFaceCount(e) != 1u) return;
        flags |= SimplifyBoundary;
        const uint2 ends = m.Ends(e), faces = m.Conn.EdgeFaces(e);
        const float3 direction = m.Position(ends.y) - m.Position(ends.x);
        const float3 normal = cross(direction, m.FaceNormal(faces.x != InvalidOffset ? faces.x : faces.y));
        const float length = metal::length(normal);
        if (length > 0.f) q.Add(normal / length, -dot(normal / length, m.Position(ends.x)), 100.f);
    });
    q.Store(m.Quadric(v));
    m.Words(m.FlagRun)[v] = flags;
}
// Lock endpoints on sharp, primitive or corner attribute boundaries.
kernel void SimplifyEdgeLocks(JOB_TABLE_ARGS(SimplifyPass)) {
    const SimplifyAt at{b, table, jobs, group, lane};
    const uint e = BlockHandle(at.I, b, at.Job.Edges);
    if (e == InvalidOffset) return;
    const SimplifyMesh m{at};
    device const SimplifyJob &pc = at.Job;
    bool locked = BindlessBuffer(uchar, b, pc.Arenas.EdgeSharpnessSlot)[m.Conn.EdgeAddress(e)] != 0u;
    const uint h = m.Conn.EdgeHalfedge(e), o = m.Conn.Opposite(h);
    const uint2 faces = m.Conn.EdgeFaces(e), ends = m.Ends(e);
    locked = locked || m.Conn.FaceSides(ends.x, ends.y) > 2u;
    if (faces.x != InvalidOffset && faces.y != InvalidOffset) {
        if (pc.Layers.FacePrimitives.Slot != InvalidSlot) {
            device const uint *primitives = BindlessBuffer(uint, b, pc.Layers.FacePrimitives.Slot) + pc.Layers.FacePrimitives.Offset;
            locked = locked || primitives[faces.x] != primitives[faces.y];
        }
        // The corners at the arriving end are h and the one before o, and at the leaving end the one before h and o.
        const uint2 pairs[2] = {uint2(h, m.Conn.Previous(o)), uint2(m.Conn.Previous(h), o)};
        for (uint side = 0u; side < 2u; ++side) {
            const uint c = pairs[side].x, k = pairs[side].y;
            for (uint set = 0u; set < 4u; ++set) {
                if (!(pc.CornerAttributes & (MeshAttributeBit_TexCoord0 << set))) continue;
                device const packed_float2 *uvs = BindlessBuffer(packed_float2, b, pc.Layers.CornerUvs[set].Slot) + pc.Layers.CornerUvs[set].Offset;
                locked = locked || any(float2(uvs[c]) != float2(uvs[k]));
            }
            if (pc.CornerAttributes & MeshAttributeBit_Color0) {
                device const packed_float4 *colors = BindlessBuffer(packed_float4, b, pc.Layers.CornerColor.Slot) + pc.Layers.CornerColor.Offset;
                locked = locked || any(float4(colors[c]) != float4(colors[k]));
            }
            if (pc.CornerAttributes & MeshAttributeBit_Tangent) {
                device const packed_float4 *tangents = BindlessBuffer(packed_float4, b, pc.Layers.CornerTangent.Slot) + pc.Layers.CornerTangent.Offset;
                locked = locked || any(float4(tangents[c]) != float4(tangents[k]));
            }
        }
    }
    if (!locked) return;
    device atomic_uint *flags = AtomicWord(m.Words(m.FlagRun));
    atomic_fetch_or_explicit(&flags[ends.x], SimplifyLocked, memory_order_relaxed);
    atomic_fetch_or_explicit(&flags[ends.y], SimplifyLocked, memory_order_relaxed);
}
kernel void SimplifyFaceTriangles(JOB_TABLE_ARGS(SimplifyPass)) {
    const SimplifyAt at{b, table, jobs, group, lane};
    const uint f = BlockHandle(at.I, b, at.Job.Faces);
    if (f == InvalidOffset) return;
    const SimplifyMesh m{at};
    const uint2 range = m.Conn.FaceHalfedges(f);
    bool selected = false;
    for (uint h = range.x; h < range.y; ++h) selected = selected || m.Selected(m.Conn.VertexOf(h));
    if (!selected || range.y - range.x < 3u) return;
    atomic_fetch_add_explicit(AtomicWord(m.Words(m.Job.Counts)) + 2u, range.y - range.x - 2u, memory_order_relaxed);
}

// Whether collapsing `b` onto `a` at `position` keeps the faces around them simple, unflipped and distinct.
inline bool SimplifyValid(SimplifyMesh m, uint a, uint b, float3 position) {
    // The third vertices of the triangles on the edge, and the first vertices beside a
    uint users = 0u, triangles = 0u, around = 0u, opposite[2] = {InvalidOffset, InvalidOffset}, ring[SimplifyRingHeld];
    for (const auto item : m.Conn.Fan(a)) {
        if (item.y == InvalidOffset) continue;
        const uint2 beside = m.Beside(item);
        for (uint side = 0u; side < 2u; ++side, ++around) {
            if (around < SimplifyRingHeld) ring[around] = beside[side];
        }
        const SimplifyLoop loop = m.Loop(item.y);
        if (!m.Has(loop, b)) continue;
        uint third = InvalidOffset;
        for (uint k = 0u; k < loop.Count; ++k) {
            const uint v = m.VertexAt(loop, k), n = m.VertexAt(loop, k + 1u < loop.Count ? k + 1u : 0u);
            if ((v == a && n == b) || (v == b && n == a)) ++users;
            if (v != a && v != b) third = v;
        }
        if (loop.Count == 3u && third != InvalidOffset && triangles < 2u) opposite[triangles++] = third;
    }
    if (users < 1u || users > 2u) return false;
    const bool boundary_a = (m.Flags(a) & SimplifyBoundary) != 0u, boundary_b = (m.Flags(b) & SimplifyBoundary) != 0u;
    if (boundary_a != boundary_b || (boundary_a && users != 1u)) return false;
    // A vertex beside both ends must be the third vertex of a triangle on the edge.
    for (const auto item : m.Conn.Fan(b)) {
        if (item.y == InvalidOffset) continue;
        const uint2 beside = m.Beside(item);
        for (uint side = 0u; side < 2u; ++side) {
            const uint c = beside[side];
            if (c == a || c == b || c == opposite[0] || c == opposite[1]) continue;
            bool shared = around > SimplifyRingHeld && m.Adjacent(a, c);
            for (uint i = 0u; i < min(around, SimplifyRingHeld); ++i) shared = shared || ring[i] == c;
            if (shared) return false;
        }
    }
    uint kept = 0u;
    bool valid = true;
    m.ForAffected(a, b, [&](uint f, const thread SimplifyLoop &loop) {
        if (!valid) return;
        const SimplifyLoop merged = m.Merged(loop, a, b);
        const uint count = merged.Count;
        if (count < 3u) return;
        const auto at = [&](uint k) { return m.MergedAt(merged, loop, a, b, k); };
        const float3 before = m.Area(loop.Count, [&](uint k) { return m.VertexAt(loop, k); }, a, false, position), after = m.Area(count, at, a, true, position);
        if (!(dot(before, after) > 1e-6f * length(before) * length(after)) || !(length(after) > 1e-8f * length(before))) {
            valid = false;
            return;
        }
        for (uint i = 0u; i < count && valid; ++i) {
            const uint v = at(i);
            for (uint j = i + 1u; j < count; ++j) valid = valid && at(j) != v;
        }
        for (const auto item : m.Conn.Fan(at(0u) == a ? at(1u) : at(0u))) {
            const uint g = item.y;
            if (!valid || g == InvalidOffset || g <= f) continue;
            const SimplifyLoop other = m.Loop(g);
            if (!(m.Has(other, a) || m.Has(other, b))) continue;
            const SimplifyLoop other_merged = m.Merged(other, a, b);
            if (other_merged.Count != count) continue;
            bool same = true;
            for (uint i = 0u; i < count && same; ++i) {
                const uint v = at(i);
                bool found = false;
                for (uint j = 0u; j < count; ++j) found = found || m.MergedAt(other_merged, other, a, b, j) == v;
                same = found;
            }
            if (same) valid = false;
        }
        ++kept;
    });
    return valid && kept > 0u;
}

// Collapse selected unlocked edges toward the lower handle at the cheaper position.
kernel void SimplifyCandidates(JOB_TABLE_ARGS(SimplifyPass)) {
    const SimplifyAt at{b, table, jobs, group, lane};
    const uint e = BlockHandle(at.I, b, at.Job.Edges);
    if (e == InvalidOffset) return;
    const SimplifyMesh m{at};
    device float *errors = m.Floats(m.Job.Errors);
    errors[e] = INFINITY;
    m.Words(m.Job.Winners)[e] = 0u;
    const uint2 ends = m.Ends(e);
    const uint a = ends.x, c = ends.y;
    if (a == c) return;
    const uint flags_a = m.Flags(a), flags_c = m.Flags(c);
    if (!(flags_a & SimplifySelected) || !(flags_c & SimplifySelected) || (flags_a & SimplifyLocked) || (flags_c & SimplifyLocked)) return;
    SimplifyQuadric q = SimplifyQuadric::Load(m.Quadric(a));
    q.Add(SimplifyQuadric::Load(m.Quadric(c)));
    const float3 at_a = m.Position(a), at_c = m.Position(c);
    const float3 p = q.Cost(at_c) < q.Cost(at_a) ? at_c : at_a;
    const float cost = q.Cost(p);
    if (!(cost < m.Job.MaxCost) || !SimplifyValid(m, a, c, p)) return;
    uint reduction = 0u;
    m.ForAffected(a, c, [&](uint, const thread SimplifyLoop &loop) {
        const uint count = m.Merged(loop, a, c).Count;
        reduction += (loop.Count - 2u) - (count >= 3u ? count - 2u : 0u);
    });
    errors[e] = cost;
    device float *positions = m.Floats(m.Job.Positions) + 3u * e;
    positions[0] = p.x;
    positions[1] = p.y;
    positions[2] = p.z;
    m.Words(m.Job.Reductions)[e] = reduction;
}
// A proposal's election priority is its cost's exponent and four leading mantissa bits, then a hash of its ends.
inline uint2 SimplifyPriority(float cost, uint2 ends) {
    return uint2(cost > 0.f ? as_type<uint>(cost) >> 19u : 0u, HashPair(ends.x, ends.y));
}
// Return true on the first successful visit to another edge on a face at either endpoint.
template<typename Visit> bool SimplifyAnyNear(SimplifyMesh m, uint e, uint2 ends, Visit visit) {
    for (uint side = 0u; side < 2u; ++side) {
        for (const auto item : m.Conn.Fan(side ? ends.y : ends.x)) {
            if (item.y == InvalidOffset) continue;
            const uint2 range = m.Conn.FaceHalfedges(item.y);
            for (uint h = range.x; h < range.y; ++h) {
                const uint g = m.Conn.Edge(h);
                if (g != e && visit(g)) return true;
            }
        }
    }
    return false;
}
// A cost's bits once costs at most `floor` take it.
inline uint SimplifyFloored(float cost, float floor) { return as_type<uint>(cost > floor ? cost : floor); }

// Elect a proposal within threshold if it has the minimum priority among undecided face neighbors, breaking ties by lower endpoints.
// Alternate with SimplifyBlock until no further proposals qualify.
// Count collapses by pass parity.
kernel void SimplifyElect(JOB_TABLE_ARGS(SimplifyPass)) {
    const SimplifyAt at{b, table, jobs, group, lane};
    const uint pass = at.Pass.Parameter;
    if (pass && !at.Elected(pass - 1u)) return;
    const uint e = BlockHandle(at.I, b, at.Job.Edges);
    if (e == InvalidOffset) return;
    const SimplifyMesh m{at};
    device const float *errors = m.Floats(m.Job.Errors);
    device uint *winners = m.Words(m.Job.Winners);
    const float cost = errors[e], threshold = m.Job.Threshold;
    if (winners[e] || !isfinite(cost) || !(cost <= threshold)) return;
    const uint2 ends = m.Ends(e), priority = SimplifyPriority(cost, ends);
    const bool beaten = SimplifyAnyNear(m, e, ends, [&](uint g) {
        const float other = errors[g];
        if (!isfinite(other) || !(other <= threshold)) return false;
        const uint2 o = m.Ends(g), other_priority = SimplifyPriority(other, o);
        if (other_priority.x != priority.x) return other_priority.x < priority.x;
        if (other_priority.y != priority.y) return other_priority.y < priority.y;
        return o.x != ends.x ? o.x < ends.x : o.y < ends.y;
    });
    if (beaten) return;
    winners[e] = 1u;
    device atomic_uint *counts = AtomicWord(m.Words(m.Job.Counts));
    atomic_fetch_add_explicit(counts, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(counts + 1u, m.Words(m.Job.Reductions)[e], memory_order_relaxed);
    atomic_fetch_add_explicit(counts + SimplifyElected + (pass & 1u), 1u, memory_order_relaxed);
}
// Block undecided neighbors of winners after a successful Elect pass and reset the next pass count.
kernel void SimplifyBlock(JOB_TABLE_ARGS(SimplifyPass)) {
    const SimplifyAt at{b, table, jobs, group, lane};
    const uint pass = at.Pass.Parameter;
    if (at.I == 0u) at.Elected(pass) = 0u;
    if (!at.Elected(pass - 1u)) return;
    const uint e = BlockHandle(at.I, b, at.Job.Edges);
    if (e == InvalidOffset) return;
    const SimplifyMesh m{at};
    device float *errors = m.Floats(m.Job.Errors);
    device const uint *winners = m.Words(m.Job.Winners);
    if (winners[e] || !isfinite(errors[e])) return;
    if (SimplifyAnyNear(m, e, m.Ends(e), [&](uint g) { return winners[g] != 0u; })) errors[e] = INFINITY;
}

constant uint SimplifyLevelMasks[3] = {0u, 0xfff80000u, 0xffffff80u};
constant uint SimplifyLevelShifts[3] = {19u, 7u, 0u};
// Skip selection after a shortfall and skip trim selection unless trimming.
inline bool SimplifySelects(const thread SimplifyAt &at) {
    const uint parameter = at.Pass.Parameter;
    if ((parameter & SimplifySelectWinners) && !at.Trims()) return false;
    return !(parameter & 3u) || at.Job.Bits != as_type<uint>(INFINITY);
}
// Bin reductions matching the selected cost prefix at this histogram level.
// Use floored proposal costs and exact winner costs.
kernel void SimplifyHistogram(JOB_TABLE_ARGS(SimplifyPass)) {
    const SimplifyAt at{b, table, jobs, group, lane};
    if (!SimplifySelects(at)) return;
    const uint e = BlockHandle(at.I, b, at.Job.Edges);
    if (e == InvalidOffset) return;
    const uint level = at.Pass.Parameter & 3u;
    const bool winners = (at.Pass.Parameter & SimplifySelectWinners) != 0u;
    const float cost = reinterpret_cast<device const float *>(at.Words(at.Job.Errors))[e];
    if (!isfinite(cost) || (winners && !at.Words(at.Job.Winners)[e])) return;
    const uint bits = SimplifyFloored(cost, winners ? 0.f : at.Job.Floor), mask = SimplifyLevelMasks[level];
    if ((bits & mask) != (level ? at.Job.Bits : 0u)) return;
    device atomic_uint *bins = AtomicWord(at.Words(at.Job.Histogram));
    atomic_fetch_add_explicit(bins + ((bits & ~mask) >> SimplifyLevelShifts[level]), at.Words(at.Job.Reductions)[e], memory_order_relaxed);
}
// Use one threadgroup per record to append the first bin reaching the target and reset all bins.
// Target the budget for proposals and one more for winners, preserving infinity on shortfall through later levels.
kernel void SimplifySelect(JOB_TABLE_ARGS(SimplifyPass), uint simd_lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const SimplifyAt at{b, table, jobs, group, lane};
    if (!SimplifySelects(at)) return;
    constexpr uint Per = SimplifyHistogramBins / JobTileThreads;
    const uint level = at.Pass.Parameter & 3u;
    const bool winners = (at.Pass.Parameter & SimplifySelectWinners) != 0u;
    device SimplifyJob &job = at.Job;
    device uint *bins = at.Words(job.Histogram) + lane * Per;
    uint sum = 0u;
    for (uint k = 0u; k < Per; ++k) sum += bins[k];
    threadgroup uint totals[JobTileThreads / 32u];
    const uint within = simd_prefix_exclusive_sum(sum);
    if (simd_lane == 31u) totals[simd] = within + sum;
    const uint bits = level ? job.Bits : 0u, below = level ? job.Below : 0u, target = winners ? job.Budget + 1u : job.Budget;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint start = below + within;
    for (uint s = 0u; s < simd; ++s) start += totals[s];
    const bool found = start < target && start + sum >= target, short_of = lane == JobTileThreads - 1u && start + sum < target;
    if (found) {
        uint bin = 0u, running = start;
        for (; running + bins[bin] < target; ++bin) running += bins[bin];
        job.Bits = bits | ((lane * Per + bin) << SimplifyLevelShifts[level]);
        job.Below = running;
        job.At = bins[bin];
    } else if (short_of) {
        job.Bits = as_type<uint>(INFINITY);
        job.Below = start + sum;
        job.At = 0u;
    }
    for (uint k = 0u; k < Per; ++k) bins[k] = 0u;
    if (!((found && level == 2u) || short_of)) return;
    if (winners) {
        job.Kept = job.Below ? job.Bits - 1u : job.Bits;
        job.Reduced = job.Below ? job.Below : job.At;
        return;
    }
    job.Crossing = job.Bits;
    // Match meshoptimizer's 1.5× limit above the first cost meeting the budget because each selected collapse excludes nearby candidates.
    job.Threshold = 1.5f * as_type<float>(job.Bits);
    device uint *counts = at.Words(job.Counts);
    counts[0] = counts[1] = counts[SimplifyElected] = 0u;
}
// Compare unfloored winner costs against the selected trim limit.
kernel void SimplifyTrim(JOB_TABLE_ARGS(SimplifyPass)) {
    const SimplifyAt at{b, table, jobs, group, lane};
    if (!at.Trims()) return;
    const uint e = BlockHandle(at.I, b, at.Job.Edges);
    if (e == InvalidOffset) return;
    device uint *winners = at.Words(at.Job.Winners);
    if (winners[e] && SimplifyFloored(reinterpret_cast<device const float *>(at.Words(at.Job.Errors))[e], 0.f) > at.Job.Kept) winners[e] = 0u;
}
