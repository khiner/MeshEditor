#include "Bindless.metal"
#include "BooleanCollider.metal"
#include "ConnectivityRead.metal"
#include "OrderedFloat.metal"
#include "PlaneFrame.h"
#include "gpu/Hash.h"
#include "gpu/UnwrapJob.h"

constant uint UnwrapFlatnessBits = 12u; // High key bits, above the hash bits that order equally flat picks

struct UnwrapFrame {
    float3 U, V;
    // `turn` holds the cosine and sine of a rotation in the plane.
    UnwrapFrame(float3 sum, float2 turn = float2(1.f, 0.f)) {
        const float3 normal = NormalizeOrZero(sum);
        float3 u, v;
        TopoPlaneFrame(dot(normal, normal) == 0.f ? float3(0.f, 0.f, 1.f) : normal, u, v);
        U = turn.x * u - turn.y * v;
        V = turn.y * u + turn.x * v;
    }
    float2 Flat(float3 p) const { return TopoProject(p, U, V); }
};

struct UnwrapContext {
    FACE_JOB_CONTEXT(UnwrapContext, UnwrapJob)
    device uint &Label(uint face) const { return Runs.Run(Pc.Labels)[face]; }
    device UnwrapChart &Chart(uint chart) const { return Runs.Run<UnwrapChart>(Pc.Charts)[chart]; }
    float3 Sum(uint chart) const { return float3(Chart(chart).Sum); }
    uint Ordinal(uint face) const { return Runs.Run(Pc.Ordinals)[Label(face)]; }
    device uint &Crossed(uint face) const { return Runs.Run(Pc.Crossed)[Ordinal(face)]; }
    // Least texture coordinates, then the greatest negated
    float4 PlacedBox(uint face) const {
        const uint2 loop = View.FaceHalfedges(face);
        float4 box = float4(INFINITY);
        for (uint h = loop.x; h < loop.y; ++h) {
            const float2 uv = float2(Runs.Run<packed_float2>(Pc.Uvs)[h]);
            box = min(box, float4(uv, -uv));
        }
        return box;
    }

    // Cosine of the sum of two angles from their cosines, or -1 when either is a quarter turn or more
    static float Added(float a, float b) {
        if (a <= 0.f || b <= 0.f) return -1.f;
        a = min(a, 1.f), b = min(b, 1.f);
        return a * b - sqrt((1.f - a * a) * (1.f - b * b));
    }
    // Symmetric in a and b. Zero unless each chart's spread plus its normal's turn to the joined normal stays within the limit.
    uint Key(uint a, uint b) const {
        const float3 sum_a = Sum(a), sum_b = Sum(b), normal_a = NormalizeOrZero(sum_a), normal_b = NormalizeOrZero(sum_b);
        float flatness = 1.f;
        if (dot(normal_a, normal_a) != 0.f && dot(normal_b, normal_b) != 0.f) {
            const float3 joined = NormalizeOrZero(sum_a + sum_b);
            if (min(Added(OrderedFloat(Chart(a).Spread), dot(normal_a, joined)), Added(OrderedFloat(Chart(b).Spread), dot(normal_b, joined))) < Pc.Limit) return 0u;
            flatness = saturate(dot(normal_a, normal_b));
        }
        const uint levels = (1u << UnwrapFlatnessBits) - 2u;
        return (1u + uint(flatness * float(levels))) << (32u - UnwrapFlatnessBits) | HashPair(HashPair(min(a, b), max(a, b)), Pc.Round) >> UnwrapFlatnessBits;
    }
    // Send a chart to a heavier pick that picks it back or when the round's hash selects it.
    bool Sent(uint chart) const {
        const uint pick = Chart(chart).Choice;
        if (pick == InvalidOffset) return false;
        const float weight = length_squared(Sum(chart)), other = length_squared(Sum(pick));
        if (other < weight || (other == weight && pick > chart)) return false;
        return Chart(pick).Choice == chart || (HashPair(chart, Pc.Round) & 1u) != 0u;
    }
    // A sent chart takes none, so no chart joins a chart that itself joins.
    uint Taker(uint chart) const { return Label(chart) == chart && Sent(chart) && !Sent(Chart(chart).Choice) ? Chart(chart).Choice : InvalidOffset; }
};

// Faces wound the same way along a shared edge fold over each other, so only oppositely wound pairs are neighbors.
kernel void UnwrapNeighbors(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Halfedge, h);
    const uint other = ctx.View.ManifoldOther(h);
    ctx.Runs.Run(pc.Neighbors)[h] = other != InvalidOffset && ctx.View.VertexOf(other) != ctx.View.VertexOf(h) ? ctx.View.HalfedgeFace(other) : InvalidOffset;
}

kernel void UnwrapFaces(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    const uint2 loop = ctx.View.FaceHalfedges(face);
    const float3 first = ctx.Position(loop.x);
    float3 normal = float3(0.f);
    for (uint h = loop.x + 1u; h + 1u < loop.y; ++h) normal += .5f * cross(ctx.Position(h) - first, ctx.Position(h + 1u) - first);
    ctx.Runs.Run<packed_float3>(pc.Normals)[face] = packed_float3(normal);
    ctx.Label(face) = face;
    ctx.Chart(face) = {.Sum = packed_float3(normal), .Added = {0, 0, 0}};
}

// Apply the sums the last round's Join added and start a round.
kernel void UnwrapTake(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    device UnwrapChart &chart = ctx.Chart(face);
    const float3 sum = float3(chart.Sum), added = float3(chart.Added[0], chart.Added[1], chart.Added[2]);
    chart = {.Sum = packed_float3(sum + added * (length(sum) / float(UnwrapSumParts))), .Spread = OrderedBits(1.f), .Choice = InvalidOffset, .Widest = OrderedBits(1.f), .Added = {0, 0, 0}};
}
// Relabel each face and reduce each chart's spread.
kernel void UnwrapFollow(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    const uint chart = ctx.Label(ctx.Label(face));
    ctx.Label(face) = chart;
    const float3 normal = NormalizeOrZero(float3(ctx.Runs.Run<packed_float3>(pc.Normals)[face])), around = NormalizeOrZero(ctx.Sum(chart));
    if (dot(normal, normal) == 0.f || dot(around, around) == 0.f) return;
    atomic_fetch_min_explicit(AtomicWord(&ctx.Chart(chart).Spread), OrderedBits(dot(normal, around)), memory_order_relaxed);
}
// Reduce each chart's greatest neighbor key.
kernel void UnwrapBest(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    const uint chart = ctx.Label(face);
    const uint2 loop = ctx.View.FaceHalfedges(face);
    uint best = 0u, of = InvalidOffset;
    for (uint h = loop.x; h < loop.y; ++h) {
        const uint across = ctx.Runs.Run(pc.Neighbors)[h];
        if (across == InvalidOffset) continue;
        const uint other = ctx.Label(across);
        if (other == chart) continue;
        const uint key = ctx.Key(chart, other);
        if (key > best || (key == best && other < of)) best = key, of = other;
    }
    ctx.Runs.Run<packed_uint2>(pc.Picks)[face] = packed_uint2(best, of);
    if (!best) return;
    atomic_fetch_max_explicit(AtomicWord(&ctx.Chart(chart).Best), best, memory_order_relaxed);
    ctx.Runs.Run(pc.Changed)[0] = 1u;
}
kernel void UnwrapPick(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    device UnwrapChart &chart = ctx.Chart(ctx.Label(face));
    const uint2 pick = uint2(ctx.Runs.Run<packed_uint2>(pc.Picks)[face]);
    if (pick.x && pick.x == chart.Best) atomic_fetch_min_explicit(AtomicWord(&chart.Choice), pick.y, memory_order_relaxed);
}
// Add each sent chart's weight to its taker in shares, rounded up, with its faces' least cosine to the taker's normal.
kernel void UnwrapSend(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    const uint taker = ctx.Taker(face);
    const float3 sum = ctx.Sum(face);
    const float weight = length(sum);
    if (taker == InvalidOffset || weight == 0.f) return;
    device UnwrapChart &to = ctx.Chart(taker);
    const float3 around = float3(to.Sum);
    atomic_fetch_add_explicit(AtomicWord(&to.Sent), uint(ceil(weight / length(around) * float(pc.Shares))) + 1u, memory_order_relaxed);
    const float widest = UnwrapContext::Added(OrderedFloat(ctx.Chart(face).Spread), dot(sum / weight, normalize(around)));
    atomic_fetch_min_explicit(AtomicWord(&to.Widest), OrderedBits(widest), memory_order_relaxed);
}
// Join a sent chart to a taker that picks it or stays within the limit with all charts sent to it.
kernel void UnwrapJoin(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    const uint taker = ctx.Taker(face);
    if (taker == InvalidOffset) return;
    device UnwrapChart &to = ctx.Chart(taker);
    if (to.Choice != face) {
        // The normal turns by at most the angle whose sine is the sent weight over the chart's own.
        const float turn = float(to.Sent) / float(pc.Shares);
        if (turn >= 1.f || UnwrapContext::Added(OrderedFloat(min(to.Spread, to.Widest)), sqrt(1.f - turn * turn)) < pc.Limit) return;
    }
    ctx.Label(face) = taker;
    const float weight = length(float3(to.Sum));
    if (weight == 0.f) return;
    const int3 parts = int3(rint(ctx.Sum(face) / weight * float(UnwrapSumParts)));
    for (uint k = 0u; k < 3u; ++k) atomic_fetch_add_explicit(reinterpret_cast<device atomic_int *>(&to.Added[k]), parts[k], memory_order_relaxed);
}

kernel void UnwrapCharts(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    ctx.Runs.Run(pc.Ordinals)[face] = uint(ctx.Label(face) == face);
}
kernel void UnwrapBounds(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    device uint *bounds = ctx.Runs.Run(pc.Bounds) + 4u * UnwrapTurns * ctx.Ordinal(face);
    const uint2 loop = ctx.View.FaceHalfedges(face);
    for (uint k = 0u; k < UnwrapTurns; ++k) {
        const float angle = float(k) * (M_PI_2_F / float(UnwrapTurns));
        const UnwrapFrame frame{ctx.Sum(ctx.Label(face)), float2(cos(angle), sin(angle))};
        float4 greatest = float4(-INFINITY);
        for (uint h = loop.x; h < loop.y; ++h) {
            const float2 p = frame.Flat(ctx.Position(h));
            greatest = max(greatest, float4(-p, p));
        }
        for (uint axis = 0u; axis < 4u; ++axis) atomic_fetch_max_explicit(AtomicWord(bounds + 4u * k + axis), OrderedBits(greatest[axis]), memory_order_relaxed);
    }
}
kernel void UnwrapCorners(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Halfedge, h);
    const uint face = ctx.View.HalfedgeFace(h);
    float2 uv = float2(0.f);
    if (face != InvalidOffset) {
        const float4 placement = float4(ctx.Runs.Run<packed_float4>(pc.Placements)[ctx.Ordinal(face)]);
        uv = UnwrapFrame{ctx.Sum(ctx.Label(face)), placement.xy}.Flat(ctx.Position(h)) + placement.zw;
    }
    ctx.Runs.Run<packed_float2>(pc.Uvs)[h] = packed_float2(uv);
}

// Place unchecked faces in order of the Morton code of the cell containing the box center.
// The run before the scan counts each cell's faces, and the run after it overwrites what that one placed.
kernel void UnwrapSort(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    if (ctx.Runs.Run(pc.Checked)[face]) return;
    const float4 box = ctx.PlacedBox(face);
    const float cells = float(1u << pc.CellBits);
    const float2 middle = min(clamp(.5f * (box.xy - box.zw), 0.f, 1.f) * cells, cells - 1.f);
    const uint cell = SpreadBits2(uint(middle.x)) << 1u | SpreadBits2(uint(middle.y));
    const uint place = atomic_fetch_add_explicit(AtomicWord(ctx.Runs.Run(pc.Cells) + cell), 1u, memory_order_relaxed);
    ctx.Runs.Run(pc.Sorted)[place] = face;
    ctx.Runs.Run<packed_float4>(pc.Boxes)[pc.Leaves + place] = packed_float4(box);
}
// Compute three levels of boxes above Level per pass.
kernel void UnwrapRefit(JOB_TABLE_ARGS(UnwrapJob)) {
    JOB_THREAD(pc, i);
    const uint node = (1u << (pc.Level - min(pc.Level, 3u))) + i;
    if (node >= 1u << pc.Level) return;
    device packed_float4 *boxes = ScratchOf(b, table).Run<packed_float4>(pc.Boxes);
    const uint span = pc.Level - (31u - clz(node));
    float4 box = float4(INFINITY);
    for (uint under = node << span; under < (node + 1u) << span; ++under) box = min(box, float4(boxes[under]));
    boxes[node] = packed_float4(box);
}

// Penetration depth of two counterclockwise triangles, zero when disjoint
inline float UnwrapReach(float3x2 a, float3x2 b) {
    float reach = INFINITY;
    for (uint which = 0u; which < 2u; ++which) {
        const float3x2 of = which ? b : a, against = which ? a : b;
        for (uint e = 0u; e < 3u; ++e) {
            const float2 side = of[(e + 1u) % 3u] - of[e];
            const float size = length(side);
            if (size == 0.f) return 0.f;
            const float2 out = float2(side.y, -side.x) / size;
            reach = min(reach, -min3(dot(out, against[0] - of[e]), dot(out, against[1] - of[e]), dot(out, against[2] - of[e])));
            if (reach <= 0.f) return 0.f;
        }
    }
    return reach;
}
// Of two overlapping faces of a chart, mark the lower along the chart's normal to leave, or the higher handle at equal height.
// Find candidates by texture-space boxes but compare in the chart's plane, whose coordinates do not depend on the packing.
kernel void UnwrapOver(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    if (ctx.Runs.Run(pc.Checked)[face]) return;
    const uint chart = ctx.Label(face);
    const float3 sum = ctx.Sum(chart), along = NormalizeOrZero(sum);
    const UnwrapFrame frame{sum};
    const uint2 loop = ctx.View.FaceHalfedges(face);
    const float4 mine = ctx.PlacedBox(face) - 1e-5f;
    const auto flat = [&](uint h) { return frame.Flat(ctx.Position(h)); };
    const auto height = [&](uint2 of) {
        float total = 0.f;
        for (uint h = of.x; h < of.y; ++h) total += dot(along, ctx.Position(h));
        return total / float(of.y - of.x);
    };
    const float2 first = flat(loop.x);
    const float level = height(loop);
    bool over = false, leaves = false;
    const auto compare = [&](uint other) {
        if (other == face || ctx.Label(other) != chart) return;
        const uint2 other_loop = ctx.View.FaceHalfedges(other);
        const float2 other_first = flat(other_loop.x);
        bool reaches = false;
        for (uint h = loop.x + 1u; h + 1u < loop.y && !reaches; ++h) {
            const float3x2 here{first, flat(h), flat(h + 1u)};
            for (uint g = other_loop.x + 1u; g + 1u < other_loop.y && !reaches; ++g) reaches = UnwrapReach(here, float3x2{other_first, flat(g), flat(g + 1u)}) > pc.Tolerance;
        }
        if (!reaches) return;
        over = true;
        const float theirs = height(other_loop);
        leaves = level < theirs || (level == theirs && other < face);
    };
    // Descend where boxes meet, else advance to the next node outside the subtree: increment, then halve while even.
    for (uint node = 1u; !leaves;) {
        const float4 box = float4(ctx.Runs.Run<packed_float4>(pc.Boxes)[node]);
        const bool meets = all(box <= -mine.zwxy);
        if (meets && node < pc.Leaves) {
            node *= 2u;
            continue;
        }
        if (meets) compare(ctx.Runs.Run(pc.Sorted)[node - pc.Leaves]);
        node += 1u;
        node >>= ctz(node);
        if (node == 1u) break;
    }
    ctx.Runs.Run(pc.Parts)[face] = uint(leaves);
    if (over) ctx.Crossed(face) = ctx.Runs.Run(pc.Changed)[0] = 1u;
}

// Restart labels in self-overlapping charts, whose parts keep the chart's sum and so its projection, and mark the rest checked.
kernel void UnwrapSplit(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    const uint chart = ctx.Label(face);
    device uint &part = ctx.Runs.Run(pc.Parts)[face];
    if (!ctx.Crossed(face)) {
        part = chart << 1u;
        ctx.Runs.Run(pc.Checked)[face] = 1u;
        return;
    }
    part |= (pc.Cuts < UnwrapMostCuts ? chart : face) << 1u;
    ctx.Label(face) = face;
    if (chart != face) ctx.Chart(face).Sum = ctx.Chart(chart).Sum;
}
// Propagate the least label among same-part neighbors.
kernel void UnwrapLink(JOB_TABLE_ARGS(UnwrapJob)) {
    FACE_JOB_THREAD(UnwrapContext, Face, face);
    device const uint *parts = ctx.Runs.Run(pc.Parts);
    const uint current = ctx.Label(face);
    uint least = min(current, ctx.Label(current));
    const uint2 loop = ctx.View.FaceHalfedges(face);
    for (uint h = loop.x; h < loop.y; ++h) {
        const uint across = ctx.Runs.Run(pc.Neighbors)[h];
        if (across != InvalidOffset && parts[across] == parts[face]) least = min(least, ctx.Label(across));
    }
    if (least < current) {
        ctx.Label(face) = least;
        ctx.Runs.Run(pc.Changed)[0] = 1u;
    }
}

struct UnwrapPlacing {
    device UnwrapRaster &Raster;
    device uint &Top;
    device uint *Mask, *Grown, *Occupancy;
    uint RowWords;
    UnwrapPlacing(JobRuns runs, constant UnwrapJob &pc, uint variant, uint raster)
        : Raster(runs.Run<UnwrapRaster>(pc.Rasters)[variant * pc.RasterCount + raster]), Top(runs.Run(pc.Tops)[variant]), Mask(runs.Run(pc.Masks) + Raster.Mask), Grown(runs.Run(pc.Grown) + Raster.Mask),
          Occupancy(runs.Run(pc.Occupancy) + variant * UnwrapGridCells * UnwrapStripWords), RowWords((Raster.Width + 31u) / 32u) {}
    void Mark(device uint *cells, uint row, uint from, uint to) const {
        for (uint word = from / 32u; word <= to / 32u; ++word) {
            const uint bits = ~0u << (max(from, 32u * word) % 32u) & ~0u >> (31u - min(to - 32u * word, 31u));
            atomic_fetch_or_explicit(AtomicWord(cells + row * RowWords + word), bits, memory_order_relaxed);
        }
    }
};
// Mark the cells each triangle touches one row span at a time, and the spans dilated by Border in Grown.
kernel void UnwrapRaster(JOB_TABLE_ARGS(UnwrapJob)) {
    JOB_THREAD(pc, i);
    const UnwrapContext ctx{b, table, pc};
    const uint slots = pc.Blocks.Count * MeshElementBlockSize, face = ctx.Face(i % slots), variant = i / slots;
    if (face == InvalidOffset || variant >= UnwrapVariants) return;
    const uint raster = ctx.Runs.Run(pc.RasterOf)[ctx.Ordinal(face)];
    if (raster == InvalidOffset) return;
    const UnwrapPlacing placing{ctx.Runs, pc, variant, raster};
    const float2 origin = float2(placing.Raster.Origin);
    const float scale = placing.Raster.Scale;
    const uint width = placing.Raster.Width, height = placing.Raster.Height;
    const auto cell = [&](uint h) { return (float2(ctx.Runs.Run<packed_float2>(pc.Uvs)[h]) - origin) * scale + float(pc.Border); };
    const uint2 loop = ctx.View.FaceHalfedges(face);
    const float2 first = cell(loop.x);
    for (uint h = loop.x + 1u; h + 1u < loop.y; ++h) {
        const float2 corners[3] = {first, cell(h), cell(h + 1u)};
        const float low = min3(corners[0].y, corners[1].y, corners[2].y), high = max3(corners[0].y, corners[1].y, corners[2].y);
        const int last = min(int(height) - 1, int(floor(high)));
        for (int row = max(0, int(floor(low))); row <= last; ++row) {
            const float bottom = float(row), top = bottom + 1.f;
            float left = INFINITY, right = -INFINITY;
            for (uint k = 0u; k < 3u; ++k) {
                const float2 p = corners[k], q = corners[(k + 1u) % 3u], y = float2(p.y, q.y);
                if (max(y.x, y.y) < bottom || min(y.x, y.y) > top) continue;
                // Ends of the edge's part within the row
                const float2 x = y.x == y.y ? float2(p.x, q.x) : p.x + (q.x - p.x) * ((clamp(y, bottom, top) - y.x) / (y.y - y.x));
                left = min3(left, x.x, x.y), right = max3(right, x.x, x.y);
            }
            const uint2 span = uint2(clamp(floor(float2(left, right)), 0.f, float(width - 1u)));
            placing.Mark(placing.Mask, uint(row), span.x, span.y);
            const uint wide_from = max(span.x, pc.Border) - pc.Border, wide_to = min(span.y + pc.Border, width - 1u);
            for (uint near = max(uint(row), pc.Border) - pc.Border; near <= min(uint(row) + pc.Border, height - 1u); ++near) placing.Mark(placing.Grown, near, wide_from, wide_to);
        }
    }
}

// Each thread finds the first free column in one word of columns for one bottom row, and the lowest top row then leftmost column wins.
// A run of chart cells is blocked at every column within its length of a placed cell, computed by OR-ing doubling shifts.
kernel void UnwrapBlock(JOB_TABLE_ARGS(UnwrapJob)) {
    JOB_THREAD(pc, i);
    const uint per_variant = UnwrapGridCells * UnwrapStripWords;
    if (i >= UnwrapVariants * per_variant) return;
    const uint y = i % per_variant / UnwrapStripWords, word = i % UnwrapStripWords;
    const UnwrapPlacing placing{ScratchOf(b, table), pc, i / per_variant, pc.Raster};
    const uint height = placing.Raster.Height, last = UnwrapGridCells - placing.Raster.Width;
    // Rows above every placed cell are empty, so only the first can win.
    if (placing.Top == InvalidOffset || y > min(placing.Top, UnwrapGridCells - height) || 32u * word > last) return;
    const auto placed = [&](uint row, uint at) { return at < UnwrapStripWords ? placing.Occupancy[row * UnwrapStripWords + at] : 0u; };
    uint blocked = 0u;
    for (uint r = 0u; r < height && blocked != ~0u; ++r) {
        for (uint k = 0u; k < placing.RowWords; ++k) {
            uint cells = placing.Mask[r * placing.RowWords + k];
            if (!cells) continue;
            const uint low = placed(y + r, word + k), middle = placed(y + r, word + k + 1u), high = placed(y + r, word + k + 2u);
            if (!(low | middle | high)) continue;
            while (cells) {
                // Next run of set bits
                const uint first = ctz(cells), length = ctz(~(cells >> first));
                cells &= cells + (1u << first);
                ulong met = (ulong(low) | ulong(middle) << 32u) >> first;
                if (first) met |= ulong(high) << (64u - first);
                uint span = 1u;
                for (; 2u * span <= length; span *= 2u) met |= met >> span;
                blocked |= uint(met | met >> (length - span));
            }
        }
    }
    const uint x = 32u * word + ctz(~blocked);
    if (blocked != ~0u && x <= last) atomic_fetch_min_explicit(AtomicWord(&placing.Raster.Place), (y + height) << 16u | x, memory_order_relaxed);
}
// OR the placed chart's dilated cells into its strip, one row per thread.
kernel void UnwrapStamp(JOB_TABLE_ARGS(UnwrapJob)) {
    JOB_THREAD(pc, i);
    const uint variant = i / pc.Rows, r = i % pc.Rows;
    if (variant >= UnwrapVariants) return;
    const UnwrapPlacing placing{ScratchOf(b, table), pc, variant, pc.Raster};
    const uint place = placing.Raster.Place, height = placing.Raster.Height;
    if (r == 0u) placing.Top = place == InvalidOffset ? InvalidOffset : max(placing.Top, place >> 16u);
    if (r >= height || place == InvalidOffset) return;
    device uint *strip = placing.Occupancy + ((place >> 16u) - height + r) * UnwrapStripWords + (place & 0xFFFFu) / 32u;
    for (uint k = 0u; k < placing.RowWords; ++k) {
        const uint2 cells = as_type<uint2>(ulong(placing.Grown[r * placing.RowWords + k]) << (place % 32u));
        strip[k] |= cells.x;
        if (cells.y) strip[k + 1u] |= cells.y;
    }
}
