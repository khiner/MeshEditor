#include "ConnectivityRead.metal"
#include "OrderedFloat.metal"
#include "gpu/RecalculateNormalsJob.h"

constant uint NormalVolumeFraction = 36u; // Fixed-point bits below the cube of a component's bounds diagonal

struct NormalRecalcContext {
    device const BindlessSet &B;
    constant RecalculateNormalsJob &Pc;
    ConnectivityView View;
    JobRuns Runs;
    NormalRecalcContext(device const BindlessSet &b, constant JobTablePushConstants &table, constant RecalculateNormalsJob &pc) : B(b), Pc(pc), View{b, pc.Connectivity}, Runs(ScratchOf(b, table)) {}
    uint Face(uint i) const { return BlockHandle(i, B, Pc.Blocks); }
    uint Halfedge(uint i) const { return BlockHandle(i, B, Pc.HalfedgeBlocks); }
    float3 Position(uint h) const { return float3(BindlessBuffer(Vertex, B, Pc.VertexSlot)[View.VertexAddress(View.VertexOf(h))].Position); }
    uint Root(uint face) const { return Runs.Run(Pc.Labels)[face] >> 1u; }
    uint Parity(uint face) const { return Runs.Run(Pc.Labels)[face] & 1u; }
    device uint *Component(uint root) const { return Runs.Run(Pc.Components) + NormalComponentWords * root; }
};

inline void AtomicAdd64(device atomic_uint *low, device atomic_uint *high, long value) {
    const uint low_part = uint(value), high_part = uint(ulong(value) >> 32u);
    const uint before = atomic_fetch_add_explicit(low, low_part, memory_order_relaxed);
    const uint carry = before + low_part < before ? 1u : 0u;
    atomic_fetch_add_explicit(high, high_part + carry, memory_order_relaxed);
}
inline long Read64(device const uint *words) { return long((ulong(words[1]) << 32u) | ulong(words[0])); }

// For edges shared by two faces, record the opposite face and set parity for matching directions.
kernel void RecalculateNormalNeighbors(JOB_TABLE_ARGS(RecalculateNormalsJob)) {
    JOB_THREAD(pc, i);
    const NormalRecalcContext ctx{b, table, pc};
    const uint h = ctx.Halfedge(i);
    if (h == InvalidOffset) return;
    const uint face = ctx.View.HalfedgeFace(h);
    uint neighbor = InvalidOffset;
    if (face != InvalidOffset && ctx.View.FaceSides(ctx.View.From(h), ctx.View.VertexOf(h)) == 2u) {
        const uint other = ctx.View.OtherSide(h, face);
        if (other != InvalidOffset) neighbor = ctx.View.HalfedgeFace(other) << 1u | (ctx.View.VertexOf(other) == ctx.View.VertexOf(h) ? 1u : 0u);
    }
    ctx.Runs.Run(pc.Neighbors)[h] = neighbor;
}

kernel void RecalculateNormalLabelInit(JOB_TABLE_ARGS(RecalculateNormalsJob)) {
    JOB_THREAD(pc, i);
    const NormalRecalcContext ctx{b, table, pc};
    const uint face = ctx.Face(i);
    if (face == InvalidOffset) return;
    ctx.Runs.Run(pc.Labels)[face] = face << 1u;
}
// Propagate minimum labels through parents and neighbors with path parity until unchanged.
kernel void RecalculateNormalLink(JOB_TABLE_ARGS(RecalculateNormalsJob)) {
    JOB_THREAD(pc, i);
    const NormalRecalcContext ctx{b, table, pc};
    const uint face = ctx.Face(i);
    if (face == InvalidOffset) return;
    device uint *labels = ctx.Runs.Run(pc.Labels);
    const uint current = labels[face];
    const uint through = labels[current >> 1u];
    uint least = min(current, through ^ (current & 1u));
    const uint2 range = ctx.View.FaceHalfedges(face);
    for (uint h = range.x; h < range.y; ++h) {
        const uint neighbor = ctx.Runs.Run(pc.Neighbors)[h];
        if (neighbor == InvalidOffset) continue;
        const uint label = labels[neighbor >> 1u];
        least = min(least, label ^ (neighbor & 1u));
    }
    if (least >> 1u < current >> 1u) {
        labels[face] = least;
        ctx.Runs.Run(pc.Changed)[0] = 1u;
    }
}
kernel void RecalculateNormalMarkSeeds(JOB_TABLE_ARGS(RecalculateNormalsJob)) {
    JOB_THREAD(pc, i);
    if (i >= pc.SelectionCount) return;
    const NormalRecalcContext ctx{b, table, pc};
    ctx.Component(ctx.Root(ctx.Runs.Run(pc.Selection)[i]))[NormalComponentMarked] = 1u;
}
kernel void RecalculateNormalBounds(JOB_TABLE_ARGS(RecalculateNormalsJob)) {
    JOB_THREAD(pc, i);
    const NormalRecalcContext ctx{b, table, pc};
    const uint face = ctx.Face(i);
    if (face == InvalidOffset) return;
    device uint *component = ctx.Component(ctx.Root(face));
    if (!component[NormalComponentMarked]) return;
    const uint2 loop = ctx.View.FaceHalfedges(face);
    float3 least = ctx.Position(loop.x), greatest = least;
    for (uint h = loop.x + 1u; h < loop.y; ++h) {
        const float3 p = ctx.Position(h);
        least = min(least, p);
        greatest = max(greatest, p);
    }
    for (uint axis = 0u; axis < 3u; ++axis) {
        atomic_fetch_max_explicit(AtomicWord(component + NormalComponentLeast + axis), ~OrderedBits(least[axis]), memory_order_relaxed);
        atomic_fetch_max_explicit(AtomicWord(component + NormalComponentGreatest + axis), OrderedBits(greatest[axis]), memory_order_relaxed);
    }
}
// Add six times signed fan volume relative to the bounds center with winding aligned to the lowest face.
// Use fixed-point volumes in cubed bounds-diagonal units for order-independent sums.
kernel void RecalculateNormalVolumes(JOB_TABLE_ARGS(RecalculateNormalsJob)) {
    JOB_THREAD(pc, i);
    const NormalRecalcContext ctx{b, table, pc};
    const uint face = ctx.Face(i);
    if (face == InvalidOffset) return;
    device uint *component = ctx.Component(ctx.Root(face));
    if (!component[NormalComponentMarked]) return;
    float3 least, greatest;
    for (uint axis = 0u; axis < 3u; ++axis) {
        least[axis] = OrderedFloat(~component[NormalComponentLeast + axis]);
        greatest[axis] = OrderedFloat(component[NormalComponentGreatest + axis]);
    }
    const float3 center = (least + greatest) * .5f;
    const float diagonal = max(distance(least, greatest), FLT_MIN);
    const uint2 loop = ctx.View.FaceHalfedges(face);
    const float3 first = (ctx.Position(loop.x) - center) / diagonal;
    float3 previous = (ctx.Position(loop.x + 1u) - center) / diagonal;
    float volume = 0.f;
    for (uint h = loop.x + 2u; h < loop.y; ++h) {
        const float3 p = (ctx.Position(h) - center) / diagonal;
        volume += dot(first, cross(previous, p));
        previous = p;
    }
    const long units = long(rint(volume * float(1ul << NormalVolumeFraction)));
    AtomicAdd64(AtomicWord(component + NormalComponentVolume), AtomicWord(component + NormalComponentVolume + 1u), ctx.Parity(face) ? -units : units);
    for (uint h = loop.x; h < loop.y; ++h) {
        if (ctx.Runs.Run(pc.Neighbors)[h] == InvalidOffset) {
            atomic_store_explicit(AtomicWord(component + NormalComponentOpen), 1u, memory_order_relaxed);
            break;
        }
    }
}
// Flip selected faces only in closed components when parity disagrees with signed volume.
kernel void RecalculateNormalFlips(JOB_TABLE_ARGS(RecalculateNormalsJob)) {
    JOB_THREAD(pc, i);
    if (i >= pc.SelectionCount) return;
    const NormalRecalcContext ctx{b, table, pc};
    const uint face = ctx.Runs.Run(pc.Selection)[i];
    device const uint *component = ctx.Component(ctx.Root(face));
    ctx.Runs.Run(pc.Flips)[i] = component[NormalComponentOpen] ? 0u : ctx.Parity(face) ^ uint(Read64(component + NormalComponentVolume) < 0);
}
