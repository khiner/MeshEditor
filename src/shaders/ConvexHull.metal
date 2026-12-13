// Strict IEEE arithmetic without contraction makes every pass compute the same height for a point over a face.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// Quickhull over point sets in rounds.
// Insert at least the lowest proposing apex per open set each round.
#include "ConnectivityRead.metal"
#include "OrderedFloat.metal"
#include "gpu/ConvexHull.h"

#define HULL_ARGS(index) uint index [[thread_position_in_grid]], device const BindlessSet &b [[buffer(BufferIndex_Bindless)]], constant HullJob &job [[buffer(BufferIndex_PushConstants)]]
#define HULL_CONTEXT const JobRuns ctx{BindlessBufferMutable(uint, b, job.Scratch)}

// Locate p in sets sorted by first point.
template<typename Sets> inline uint SetContaining(Sets sets, uint count, uint p) {
    return PartitionPoint(count, [&](uint k) { return sets[k].First <= p; }) - 1u;
}

struct HullPoints {
    device HullSet *Sets;
    device const packed_float3 *Positions;
    device uint *Faces;
    uint SetCount;

    float3 Position(uint p) const { return float3(Positions[p]); }
    uint SetOf(uint p) const { return SetContaining(Sets, SetCount, p); }
};
inline bool Growing(uint status) { return status == HullSetOpen || status == HullSetPlanar; }
inline HullPoints Points(JobRuns ctx, HullJob job) { return {ctx.Run<HullSet>(job.SetRecords), ctx.Run<packed_float3>(job.Positions), ctx.Run<uint>(job.PointFace), job.Sets}; }

inline float Height(HullFace face, float3 p) {
    const float4 plane = float4(face.Plane);
    return dot(plane.xyz, p) - plane.w;
}
inline bool Outside(HullFace face, float3 p) { return Height(face, p) > face.Tolerance; }
// Include faces within tolerance of p to prevent nearly coplanar faces from splitting the horizon.
inline bool Sees(HullFace face, float3 p) { return Height(face, p) > -face.Tolerance; }
inline void ClearRound(thread HullFace &face) {
    face.ApexHeight = 0u;
    face.Apex = InvalidOffset;
    face.Claim = InvalidOffset;
    face.Next = InvalidOffset;
    face.Accepted = 0u;
    face.FirstNew = InvalidOffset;
}
inline HullFace MakeFace(HullPoints points, uint3 v, uint set, float tolerance) {
    const float3 a = points.Position(v.x), normal = cross(points.Position(v.y) - a, points.Position(v.z) - a);
    HullFace face;
    face.V = packed_uint3(v);
    face.Across = packed_uint3(uint3(InvalidOffset));
    face.Plane = packed_float4(float4(normal, dot(normal, a)));
    face.Tolerance = length(normal) * tolerance;
    face.Set = set;
    ClearRound(face);
    return face;
}
inline float3 VertexPosition(device const BindlessSet &b, constant HullPointsJob &pc, ConnectivityRef at, uint handle) {
    return float3(BindlessBuffer(Vertex, b, pc.VertexSlot)[ConnectivityView{b, at}.VertexAddress(handle)].Position);
}
inline device packed_float3 *HullPositions(device const BindlessSet &b, constant HullPointsJob &pc) {
    return reinterpret_cast<device packed_float3 *>(BindlessBufferMutable(uint, b, pc.Positions.Slot) + pc.Positions.Offset);
}

kernel void HullGather(JOB_TABLE_ARGS(HullPointsJob)) {
    JOB_THREAD(pc, i);
    if (i >= pc.Count) return;
    const uint handle = BindlessBuffer(uint, b, pc.FirstHandles.Slot)[pc.FirstHandles.Offset + i];
    HullPositions(b, pc)[i] = packed_float3(VertexPosition(b, pc, pc.First, handle));
}

// Form pairwise vertex sums in the first record's space.
kernel void HullSums(JOB_TABLE_ARGS(HullPointsJob)) {
    JOB_THREAD(pc, p);
    if (p >= pc.Count) return;
    device const HullSumSet *sets = reinterpret_cast<device const HullSumSet *>(BindlessBuffer(uint, b, pc.Sets.Slot) + pc.Sets.Offset);
    const HullSumSet set = sets[SetContaining(sets, pc.SetCount, p)];
    const uint j = p - set.First;
    const uint a = BindlessBuffer(uint, b, pc.FirstHandles.Slot)[pc.FirstHandles.Offset + set.FirstA + j / set.CountB];
    const uint c = BindlessBuffer(uint, b, pc.SecondHandles.Slot)[pc.SecondHandles.Offset + set.FirstB + j % set.CountB];
    HullPositions(b, pc)[p] = packed_float3(VertexPosition(b, pc, pc.First, a) + pc.SecondSign * VertexPosition(b, pc, pc.Second, c) + float3(pc.SecondOffset));
}

// Measure squared distance to the first point, two-seed line or three-seed plane by stage.
inline float SeedDistance(HullPoints points, HullSet set, uint stage, float3 p) {
    const float3 a = points.Position(set.First);
    if (stage == 0u) return distance_squared(p, a);
    const float3 ab = points.Position(set.Seed[0]) - a;
    if (stage == 1u) return length(cross(ab, p - a));
    return abs(dot(cross(ab, points.Position(set.Seed[1]) - a), p - a));
}

kernel void HullSeedMax(HULL_ARGS(p)) {
    HULL_CONTEXT;
    if (p >= job.Points) return;
    const HullPoints points = Points(ctx, job);
    const uint s = points.SetOf(p);
    const HullSet set = points.Sets[s];
    if (set.Status != HullSetOpen) return;
    atomic_fetch_max_explicit(AtomicWord(&points.Sets[s].Best[job.Stage]), OrderedBits(SeedDistance(points, set, job.Stage, points.Position(p))), memory_order_relaxed);
}

// Break distance ties by lowest point index.
kernel void HullSeedElect(HULL_ARGS(p)) {
    HULL_CONTEXT;
    if (p >= job.Points) return;
    const HullPoints points = Points(ctx, job);
    const uint s = points.SetOf(p);
    const HullSet set = points.Sets[s];
    if (set.Status != HullSetOpen || OrderedBits(SeedDistance(points, set, job.Stage, points.Position(p))) != set.Best[job.Stage]) return;
    atomic_fetch_min_explicit(AtomicWord(&points.Sets[s].Seed[job.Stage]), p, memory_order_relaxed);
}

// For planar sets, lift the fourth seed by the set extent above the first point unless the seeds are collinear.
// Emit degenerate faces for empty hulls and compact them out in round one.
kernel void HullSeedFaces(HULL_ARGS(s)) {
    HULL_CONTEXT;
    if (s >= job.Sets) return;
    const HullPoints points = Points(ctx, job);
    const HullSet set = points.Sets[s];
    device HullFace *faces = ctx.Run<HullFace>(job.Next) + 4u * s;
    uint seed[4] = {set.First, set.Seed[0], set.Seed[1], set.Seed[2]};
    const float extent = sqrt(OrderedFloat(set.Best[0]));
    bool open = set.Status == HullSetOpen;
    if (open && OrderedFloat(set.Best[2]) < HullFlat) {
        const float3 a = points.Position(seed[0]), normal = cross(points.Position(seed[1]) - a, points.Position(seed[2]) - a);
        const float length2 = dot(normal, normal);
        open = length2 > 0.f && extent > 0.f;
        if (open) {
            seed[3] = job.Points + s;
            ctx.Run<packed_float3>(job.Positions)[seed[3]] = packed_float3(a + normal * (extent * rsqrt(length2)));
            points.Sets[s].Status = HullSetPlanar;
        }
    }
    if (!open) {
        if (set.Status == HullSetOpen) points.Sets[s].Status = HullSetFlat;
        for (uint k = 0u; k < 4u; ++k) faces[k] = MakeFace(points, uint3(set.First), s, 0.f);
        return;
    }
    const float tolerance = HullTolerance * extent;
    points.Sets[s].Tolerance = tolerance;
    const uint3 triples[4] = {uint3(0u, 1u, 2u), uint3(0u, 1u, 3u), uint3(0u, 2u, 3u), uint3(1u, 2u, 3u)};
    for (uint k = 0u; k < 4u; ++k) {
        const uint3 v = uint3(seed[triples[k].x], seed[triples[k].y], seed[triples[k].z]);
        HullFace face = MakeFace(points, v, s, tolerance);
        if (Height(face, points.Position(seed[3u - k])) > 0.f) face = MakeFace(points, v.xzy, s, tolerance);
        faces[k] = face;
    }
    for (uint a = 0u; a < 4u; ++a) {
        const uint3 va = uint3(faces[a].V);
        uint3 across = uint3(InvalidOffset);
        for (uint k = 0u; k < 3u; ++k) {
            const uint from = va[(k + 1u) % 3u], to = va[k];
            for (uint c = 0u; c < 4u; ++c) {
                const uint3 vc = uint3(faces[c].V);
                for (uint m = 0u; m < 3u; ++m) {
                    if (c != a && vc[m] == from && vc[(m + 1u) % 3u] == to) across[k] = 4u * s + c;
                }
            }
        }
        faces[a].Across = packed_uint3(across);
    }
}

kernel void HullPropose(HULL_ARGS(p)) {
    HULL_CONTEXT;
    if (p >= job.Points) return;
    const HullPoints points = Points(ctx, job);
    const uint f = points.Faces[p];
    if (f >= job.Faces) return;
    device HullFace *faces = ctx.Run<HullFace>(job.Current);
    atomic_fetch_max_explicit(AtomicWord(&faces[f].ApexHeight), OrderedBits(Height(faces[f], points.Position(p))), memory_order_relaxed);
}

// Break height ties by lowest point index and track the lowest proposing face per set.
kernel void HullElect(HULL_ARGS(p)) {
    HULL_CONTEXT;
    if (p >= job.Points) return;
    const HullPoints points = Points(ctx, job);
    const uint f = points.Faces[p];
    if (f >= job.Faces) return;
    device HullFace *faces = ctx.Run<HullFace>(job.Current);
    if (OrderedBits(Height(faces[f], points.Position(p))) != faces[f].ApexHeight) return;
    atomic_fetch_min_explicit(AtomicWord(&faces[f].Apex), p, memory_order_relaxed);
    atomic_fetch_min_explicit(AtomicWord(&points.Sets[faces[f].Set].Lowest), f, memory_order_relaxed);
}

// Maximum claimed faces per proposal except the lowest in each set
constant uint HullClaimCapacity = 64u;

inline bool Holds(thread const uint *faces, uint count, uint f) {
    for (uint i = 0u; i < count; ++i) {
        if (faces[i] == f) return true;
    }
    return false;
}

// Assign each face to the lowest proposal with a connected region visible from its apex.
// Use face links for the lowest proposal's worklist because its claims are permanent.
// Search other regions breadth-first and reject on a lower proposal or capacity overflow.
kernel void HullClaim(HULL_ARGS(f)) {
    HULL_CONTEXT;
    if (f >= job.Faces) return;
    device HullFace *faces = ctx.Run<HullFace>(job.Current);
    const uint apex = faces[f].Apex;
    if (apex == InvalidOffset) return;
    atomic_fetch_add_explicit(AtomicWord(ctx.Run<uint>(job.Proposals)), 1u, memory_order_relaxed);
    const HullPoints points = Points(ctx, job);
    const float3 p = points.Position(apex);
    atomic_fetch_min_explicit(AtomicWord(&faces[f].Claim), f, memory_order_relaxed);
    device uint &lowest = points.Sets[faces[f].Set].Lowest;
    if (lowest == f) {
        lowest = InvalidOffset;
        faces[f].Accepted = 1u;
        uint head = f;
        for (uint iterations = 0u; head != InvalidOffset && iterations <= job.Faces; ++iterations) {
            const uint g = head;
            head = atomic_load_explicit(AtomicWord(&faces[g].Next), memory_order_relaxed);
            const uint3 across = uint3(faces[g].Across);
            for (uint i = 0u; i < 3u; ++i) {
                const uint h = across[i];
                if (!Sees(faces[h], p) || atomic_fetch_min_explicit(AtomicWord(&faces[h].Claim), f, memory_order_relaxed) == f) continue;
                atomic_store_explicit(AtomicWord(&faces[h].Next), head, memory_order_relaxed);
                head = h;
            }
        }
        return;
    }
    uint region[HullClaimCapacity];
    region[0] = f;
    uint count = 1u;
    for (uint i = 0u; i < count; ++i) {
        const uint3 across = uint3(faces[region[i]].Across);
        for (uint e = 0u; e < 3u; ++e) {
            const uint h = across[e];
            if (!Sees(faces[h], p) || Holds(region, count, h)) continue;
            if ((h < f && faces[h].Apex != InvalidOffset) || count == HullClaimCapacity) return;
            region[count++] = h;
            atomic_fetch_min_explicit(AtomicWord(&faces[h].Claim), f, memory_order_relaxed);
        }
    }
    faces[f].Accepted = 1u;
}

// Accept a complete region owning its proposing face only if no adjacent face has a lower claim.
// Edge-disjoint accepted regions produce the same cones as sequential insertions.
kernel void HullAccept(HULL_ARGS(g)) {
    HULL_CONTEXT;
    if (g >= job.Faces) return;
    device HullFace *faces = ctx.Run<HullFace>(job.Current);
    const HullFace face = faces[g];
    if (face.Apex != InvalidOffset && face.Claim != g) faces[g].Accepted = 0u;
    const uint k = face.Claim;
    if (k == InvalidOffset) return;
    const uint3 across = uint3(face.Across);
    for (uint i = 0u; i < 3u; ++i) {
        if (faces[across[i]].Claim < k) {
            faces[k].Accepted = 0u;
            return;
        }
    }
}

inline uint SlotOf(uint3 values, uint value) { return values.x == value ? 0u : values.y == value ? 1u : 2u; }

// Count outgoing horizon edges around v from edge m of region face c.
inline uint Exits(device const HullFace *faces, uint k, uint v, uint c, uint m, uint cap) {
    const uint start = c;
    uint exits = 0u;
    for (uint n = 0u; n <= cap; ++n) {
        const uint a = uint3(faces[c].Across)[m];
        if (faces[c].Claim == k && faces[a].Claim != k) ++exits;
        m = SlotOf(uint3(faces[a].V), v);
        c = a;
        if (c == start) break;
    }
    return exits;
}

// Replace faces in accepted regions with one new face per horizon edge.
// Reject the set if a horizon visits any vertex twice.
kernel void HullHorizons(HULL_ARGS(g)) {
    HULL_CONTEXT;
    if (g > job.Faces) return;
    device uint *new_count = ctx.Run<uint>(job.NewCount), *survivor = ctx.Run<uint>(job.Survivor);
    if (g == job.Faces) {
        new_count[g] = 0u;
        survivor[g] = 0u;
        return;
    }
    const HullPoints points = Points(ctx, job);
    device const HullFace *faces = ctx.Run<HullFace>(job.Current);
    const HullFace face = faces[g];
    const bool open = Growing(points.Sets[face.Set].Status);
    const uint k = face.Claim;
    const bool held = k != InvalidOffset && faces[k].Accepted != 0u;
    survivor[g] = open && !held ? 1u : 0u;
    uint count = 0u;
    if (held) {
        const uint3 across = uint3(face.Across), v = uint3(face.V);
        for (uint i = 0u; i < 3u; ++i) {
            if (faces[across[i]].Claim == k) continue;
            ++count;
            if (Exits(faces, k, v[(i + 1u) % 3u], g, (i + 1u) % 3u, job.Faces) > 1u) points.Sets[face.Set].Status = HullSetAbandoned;
        }
    }
    new_count[g] = count;
}

// After surviving faces, index new faces by the first new index for c plus earlier horizon edges.
inline uint NewFaceOf(device const HullFace *faces, device const uint *new_first, uint survivors, uint c, uint m) {
    const uint k = faces[c].Claim;
    const uint3 across = uint3(faces[c].Across);
    uint ordinal = 0u;
    for (uint j = 0u; j < m; ++j) ordinal += faces[across[j]].Claim != k ? 1u : 0u;
    return survivors + new_first[c] + ordinal;
}
// Use arriving to select the incoming horizon edge at v in place of the outgoing edge.
inline uint Fan(device const HullFace *faces, device const uint *new_first, uint survivors, uint k, uint v, uint c, uint m, uint cap, bool arriving) {
    for (uint n = 0u; n <= cap; ++n) {
        const uint a = uint3(faces[c].Across)[m];
        if (faces[a].Claim != k) return NewFaceOf(faces, new_first, survivors, c, m);
        m = (SlotOf(uint3(faces[a].V), v) + (arriving ? 2u : 0u)) % 3u;
        c = a;
    }
    return InvalidOffset;
}

// Compact surviving faces, reset round state and redirect links across horizon edges to new neighbors.
kernel void HullScatter(HULL_ARGS(f)) {
    HULL_CONTEXT;
    if (f >= job.Faces) return;
    device const uint *survivor = ctx.Run<uint>(job.Survivor), *new_first = ctx.Run<uint>(job.NewCount);
    if (survivor[f] == survivor[f + 1u]) return;
    device const HullFace *faces = ctx.Run<HullFace>(job.Current);
    HullFace face = faces[f];
    uint3 across = uint3(face.Across);
    for (uint i = 0u; i < 3u; ++i) {
        const uint h = across[i];
        if (survivor[h] != survivor[h + 1u]) {
            across[i] = survivor[h];
            continue;
        }
        across[i] = NewFaceOf(faces, new_first, job.Survivors, h, SlotOf(uint3(faces[h].Across), f));
    }
    face.Across = packed_uint3(across);
    ClearRound(face);
    ctx.Run<HullFace>(job.Next)[survivor[f]] = face;
}

// Join each horizon edge to its apex and link the survivor and adjacent cone faces.
kernel void HullEmit(HULL_ARGS(g)) {
    HULL_CONTEXT;
    if (g >= job.Faces) return;
    device const uint *survivor = ctx.Run<uint>(job.Survivor), *new_first = ctx.Run<uint>(job.NewCount);
    if (new_first[g] == new_first[g + 1u]) return;
    const HullPoints points = Points(ctx, job);
    device HullFace *faces = ctx.Run<HullFace>(job.Current);
    device HullFace *next = ctx.Run<HullFace>(job.Next);
    const HullFace face = faces[g];
    const uint k = face.Claim, apex = faces[k].Apex;
    const float tolerance = points.Sets[face.Set].Tolerance;
    const uint3 across = uint3(face.Across), v = uint3(face.V);
    uint n = job.Survivors + new_first[g];
    for (uint i = 0u; i < 3u; ++i) {
        if (faces[across[i]].Claim == k) continue;
        const uint from = v[i], to = v[(i + 1u) % 3u];
        HullFace created = MakeFace(points, uint3(from, to, apex), face.Set, tolerance);
        created.Across = packed_uint3(uint3(survivor[across[i]], Fan(faces, new_first, job.Survivors, k, to, g, (i + 1u) % 3u, job.Faces, false), Fan(faces, new_first, job.Survivors, k, from, g, (i + 2u) % 3u, job.Faces, true)));
        next[n] = created;
        atomic_fetch_min_explicit(AtomicWord(&faces[k].FirstNew), n, memory_order_relaxed);
        ++n;
    }
}

// Treat flat or abandoned sets as interior and update surviving face indices after compaction.
// Reassign points from replaced faces to the first excluding cone face or mark them inside.
// In the first round every point joins the first seed face it lies outside of.
kernel void HullAssign(HULL_ARGS(p)) {
    HULL_CONTEXT;
    if (p >= job.Points) return;
    const HullPoints points = Points(ctx, job);
    const uint f = points.Faces[p];
    if (f == HullPointInside || f == HullPointUsed) return;
    device const HullFace *next = ctx.Run<HullFace>(job.Next);
    const float3 position = points.Position(p);
    if (f == HullPointUnassigned) {
        const uint s = points.SetOf(p);
        uint assigned = HullPointInside;
        if (Growing(points.Sets[s].Status)) {
            for (uint k = 0u; k < 4u; ++k) {
                if (any(uint3(next[4u * s + k].V) == p)) assigned = HullPointUsed;
            }
            for (uint k = 0u; k < 4u && assigned == HullPointInside; ++k) {
                if (Outside(next[4u * s + k], position)) assigned = 4u * s + k;
            }
        }
        points.Faces[p] = assigned;
        return;
    }
    device const HullFace *faces = ctx.Run<HullFace>(job.Current);
    const HullFace face = faces[f];
    if (!Growing(points.Sets[face.Set].Status)) {
        points.Faces[p] = HullPointInside;
        return;
    }
    const uint k = face.Claim;
    if (k == InvalidOffset || faces[k].Accepted == 0u) {
        points.Faces[p] = ctx.Run<uint>(job.Survivor)[f];
        return;
    }
    const HullFace proposing = faces[k];
    if (proposing.Apex == p) {
        points.Faces[p] = HullPointUsed;
        return;
    }
    uint assigned = HullPointInside;
    const uint start = proposing.FirstNew;
    for (uint g = start, n = 0u; g != InvalidOffset && n <= job.NewFaces; ++n) {
        if (Outside(next[g], position)) {
            assigned = g;
            break;
        }
        g = uint3(next[g].Across).y;
        if (g == start) break;
    }
    points.Faces[p] = assigned;
}
