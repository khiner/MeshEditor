#pragma once

#include "gpu/MeshletLimit.h"

// A patch count and a depth are small enough for one bounded reduction per block.
// Only the block totals cross the queue before the output buffers are reserved.
inline uint RequestedDepth(float curved, float linear, float tolerance) {
    if (!isfinite(curved) || !isfinite(linear)) return InvalidOffset;
    uint depth = 0;
    while (curved + linear > tolerance && depth < 24u) {
        curved *= .25f;
        linear *= .5f;
        ++depth;
    }
    return depth;
}

struct CutEdges {
    device const SurfaceInterval *Data;
    SurfaceSlice Slice;
    SurfaceInterval operator[](uint i) const { return Data[SurfaceIndex(Slice, i)]; }
};

// Restrict a cubic to one half by de Casteljau subdivision. Reversing
// the other half is immaterial for the norms of its derivative controls.
inline void HalfSpan(thread float3 *p, uint step, bool right) {
    const float3 a = p[right ? 3 * step : 0], d = p[right ? 0 : 3 * step];
    const float3 b = p[right ? 2 * step : step], c = p[right ? step : 2 * step];
    p[0] = a;
    p[step] = .5f * (a + b);
    p[2 * step] = .25f * (a + 2.f * b + c);
    p[3 * step] = .125f * (a + d + 3.f * (b + c));
}

// A whole 4x4 tile can become a 2x2 tile with all eight boundary
// midpoints. No extra edge negotiation, topology table or indirect pass.
inline uint CoarseTiles(device const SurfacePatch &patch, device const packed_float3 *points, float tolerance, float cells) {
    if (patch.LimitCorners || !(tolerance > 0.f)) return 0;
    float3 net[16];
    RelativeBezier(net, patch, [&](uint k) { return points[k]; });
    uint mask = 0;
    for (uint q = 0; q < 4; ++q) {
        float3 p[16];
        for (uint i = 0; i < 16; ++i) p[i] = net[i];
        for (uint i = 0; i < 4; ++i) HalfSpan(p + 4 * i, 1, q & 1);
        for (uint i = 0; i < 4; ++i) HalfSpan(p + i, 4, q & 2);
        const auto bounds = BezierSecond(p);
        if (!(bounds.Sum() * .125f <= tolerance)) continue;
        // The tangent hull must stay in one hemisphere. Below unit error
        // the interpolated normal also stays on the analytic normal's side.
        float slope;
        const float normal = BezierNormalError(p, bounds, slope);
        if (normal >= 0.f && normal < cells) mask |= 1u << q;
    }
    return mask;
}

kernel void SurfaceProject(JOB_TABLE_ARGS(SurfaceCutJob)) {
    JOB_TILE_THREAD(pc, i, SurfaceBalanceWidth);
    if (!pc.ClipCount || i >= pc.Count) return;
    const uint p = pc.First + i;
    const auto bounds = BindlessBuffer(SurfaceEnvelope, b, pc.Bounds)[pc.FirstEnvelope + i];
    const auto patches = BindlessBuffer(SurfacePatch, b, pc.Patches);
    const auto controls = BindlessBuffer(packed_float3, b, pc.Controls) + pc.ControlBase;
    const float3 c = .5f * (float3(bounds.Min) + float3(bounds.Max));
    const float3 radius = .5f * (float3(bounds.Max) - float3(bounds.Min));
    const float limit = SurfaceProjectionMargin * pc.Tolerance;
    const auto requestAt = [&](float scale) {
        const auto project = [&](float error) { return error == 0.f ? 0.f : error * scale; };
        uint d = RequestedDepth(project(bounds.Error), 0.f, limit);
        if (pc.Grids != InvalidSlot) {
            const auto g = BindlessBuffer(SurfaceGrid, b, pc.Grids)[p];
            if (d < g.BreakDepth && (g.BreakError > 0.f || g.LinearError > 0.f))
                d = min(g.BreakDepth, RequestedDepth(project(bounds.Error + g.BreakError), project(g.LinearError), limit));
        }
        return d;
    };
    uint depth = pc.SecondaryScale > 0.f ? requestAt(pc.SecondaryScale) : 0u;
    float maxScale = pc.SecondaryScale;
    bool visible = pc.SecondaryScale > 0.f;
    for (uint j = 0; j < pc.ClipCount; ++j) {
        const float4x4 clip = BindlessBuffer(mat4, b, pc.Clips)[pc.FirstClip + j].Unpack();
        const float4x4 rows = transpose(clip);
        const float3 x = rows[0].xyz, y = rows[1].xyz, z = rows[2].xyz, w = rows[3].xyz;
        const float4 q = clip * float4(c, 1.f);
        // Reject only if the whole displaced hull lies outside a homogeneous clip plane.
        const auto outside = [&](float h, float3 row) { return h + dot(abs(row), radius) < 0.f; };
        if (outside(q.w - q.z, w - z) || outside(q.z, z) ||
            outside(q.w + q.x, w + x) || outside(q.w - q.x, w - x) ||
            outside(q.w + q.y, w + y) || outside(q.w - q.y, w - y)) continue;
        visible = true;
        // On the clipped hull W >= near and both projected coordinates are in [-1,1].
        // Bound the derivative of each ratio there, including patches straddling the eye.
        const float distance = max(pc.Near, q.w - dot(abs(w), radius));
        const float2 extent = abs(q.xy) + float2(dot(abs(x), radius), dot(abs(y), radius));
        // Bound the largest singular value of the pixel Jacobian via its 2x2 Gram matrix.
        const float2 ratio = min(1.f, extent / distance);
        const float2 screen = float2(pc.HalfExtent);
        const float2 crossW = abs(float2(dot(x, w), dot(y, w)));
        const float ww = dot(w, w);
        const float2 diag = screen * screen * (float2(dot(x, x), dot(y, y)) + ratio * (2.f * crossW + ratio * ww));
        const float off = screen.x * screen.y * (abs(dot(x, y)) + dot(ratio, crossW.yx) + ratio.x * ratio.y * ww);
        const float norm = sqrt(.5f * (diag.x + diag.y + length(float2(diag.x - diag.y, 2.f * off))));
        const float scale = distance > 0.f ? norm / distance : INFINITY;
        maxScale = max(maxScale, scale);
        const uint request = requestAt(scale);
        if (request <= depth) continue;
        const auto patch = patches[SurfaceIndex(pc.PatchBase, i)];
        if (request && patch.LimitCorners && patch.LimitCorners != SurfaceRing && (pc.Grids == InvalidSlot || !BindlessBuffer(SurfaceGrid, b, pc.Grids)[p].Size)) {
            const auto pixel = [&](uint k) {
                const float4 hit = clip * float4(float3(controls[k]), 1.f);
                return hit.w > 0.f ? hit.xy * (float2(pc.HalfExtent) / hit.w) : float2(INFINITY);
            };
            const auto support = BindlessBuffer(uint, b, pc.Patches) + pc.Support + patch.Boundary;
            bool covered = true;
            for (uint k = 0; k < 4 && covered; ++k) {
                const float2 a = pixel(patch.Controls[k]);
                for (uint h = 0; h < patch.LimitCorners && covered; ++h)
                    covered = distance_squared(a, pixel(support[h])) <= pc.Tolerance * pc.Tolerance;
            }
            if (covered) continue;
        }
        depth = request;
    }
    const uint field = visible && pc.Fields != InvalidSlot ? BindlessBuffer(uint2, b, pc.Fields)[p].x : 0u;
    depth = max(depth, field);
    uint coarse = 0;
    if (depth >= 3u && depth <= MaxSurfaceDepth && field < depth) {
        const uint n = 1u << (depth - 1u);
        // A displaced chart needs its own derivative bound. Its base cone
        // alone cannot exclude a fold after applying the offset.
        const auto grids = pc.Grids != InvalidSlot ? BindlessBuffer(SurfaceGrid, b, pc.Grids) : nullptr;
        if (!grids || (OffsetMethod(grids, p) != SurfaceMethod::Continuous && (!grids[p].Size || grids[p].Source == InvalidOffset)))
            coarse = CoarseTiles(patches[SurfaceIndex(pc.PatchBase, i)], controls, limit * float(n * n / 4) / maxScale, float(n * n / 4));
    }
    // A camera-only projection can reuse envelopes from a previous deformation.
    device auto &request = BindlessBufferMutable(uint, b, pc.Requests)[p];
    const uint cap = BindlessBuffer(SurfaceChart, b, pc.Patches)[SurfaceIndex(pc.Charts, i)].EndCap;
    const bool reopen = depth && cap && cap < SurfaceDomain::Isolation;
    // Offset edits only change connectivity when a finite quad flips.
    const uint dirty = pc.Refresh && bounds.Dirty ? SurfaceChange::Geometry | (bounds.Dirty & SurfaceChange::Topology) : 0u;
    BindlessBufferMutable(SurfacePlacement, b, pc.Placement)[p].Dirty =
        (coarse << 8) | dirty |
        (request != depth ? SurfaceChange::Request : 0u) | (reopen ? SurfaceChange::Refine : 0u);
    request = depth;
}

kernel void SurfaceClearEdges(JOB_TABLE_ARGS(SurfaceCutJob)) {
    JOB_TILE_THREAD(pc, i, SurfaceBalanceWidth);
    if (i >= pc.IntervalCount) return;
    const CutEdges edges{BindlessBuffer(SurfaceInterval, b, pc.Patches), pc.Intervals};
    const auto state = BindlessBufferMutable(SurfaceEdge, b, pc.Edges) + pc.FirstInterval;
    if (edges[i].Owner != InvalidOffset) {
        const uint bits = edges[i].Coordinate | edges[i + 1].Coordinate;
        // Save the previous cut until SurfaceCount has checked both sides.
        state[i].First = state[i].Step;
        state[i].Step = bits & -bits;
    }
}

// Minima only decrease. Each propagation crosses an edge at half the required
// density. All paths stop within the precision of the coarsest root.
kernel void SurfaceBalance(JOB_TABLE_ARGS(SurfaceCutJob)) {
    JOB_TILE_THREAD(pc, i, SurfaceBalanceWidth);
    if (i >= pc.Count) return;
    const uint round = table.Parameter;
    auto active = ScratchOf(b, table).Run<atomic_uint>(pc.Active);
    if (round > 1 && atomic_load_explicit(active, memory_order_relaxed) < round) return;
    const uint p = pc.First + i;
    const auto state = BindlessBufferMutable(SurfaceEdge, b, pc.Edges) + pc.FirstInterval;
    const auto chart = BindlessBuffer(SurfaceChart, b, pc.Patches)[SurfaceIndex(pc.Charts, p - pc.First)];
    device auto &place = BindlessBufferMutable(SurfacePlacement, b, pc.Placement)[p];
    device auto &divisions = place.Divisions;
    uint n = 0;
    if (!round) {
        // Save the old division count in the local offset until packing.
        place.Local = divisions;
        const uint depth = BindlessBuffer(uint, b, pc.Requests)[p];
        const uint d = chart.EndCap ? 0u : SurfaceDepth(depth);
        // On pressure cap only the costly requests. Lower-detail neighbors
        // keep their full request and all shared edges are balanced again.
        n = 1u << min(d, MaxSurfaceDepth - pc.Bias);
    } else {
        n = divisions;
        for (uint s = 0; s < 4; ++s) {
            const auto r = chart.Sides[s];
            uint spacing = InvalidOffset;
            for (uint j = min(r.Begin, r.End); j < max(r.Begin, r.End); ++j) {
                auto step = reinterpret_cast<device atomic_uint *>(&state[j].Step);
                spacing = min(spacing, atomic_load_explicit(step, memory_order_relaxed));
            }
            n = max(n, r.Span >> (1u + ctz(spacing)));
        }
        if (min(n, 2048u) == divisions) return;
        if (round < pc.Passes && simd_is_first() && atomic_exchange_explicit(active, round + 1, memory_order_relaxed) == round) {
            auto groups = ScratchOf(b, table).Run<atomic_uint>(pc.Arguments + 3 * (round - 1));
            atomic_fetch_max_explicit(groups, group - tile + (pc.Count + SurfaceBalanceWidth - 1) / SurfaceBalanceWidth, memory_order_relaxed);
        }
    }
    divisions = min(n, 2048u);
    for (uint s = 0; s < 4; ++s) {
        const auto r = chart.Sides[s];
        const uint spacing = max(1u, r.Span / divisions);
        for (uint j = min(r.Begin, r.End); j < max(r.Begin, r.End); ++j) {
            auto step = reinterpret_cast<device atomic_uint *>(&state[j].Step);
            atomic_fetch_min_explicit(step, spacing, memory_order_relaxed);
        }
    }
}

kernel void SurfaceCount(JOB_TABLE_ARGS(SurfaceCutJob)) {
    JOB_TILE_THREAD(pc, i, SurfaceBalanceWidth);
    if (i >= pc.Count) return;
    const uint p = pc.First + i;
    const CutEdges edges{BindlessBuffer(SurfaceInterval, b, pc.Patches), pc.Intervals};
    const auto state = BindlessBuffer(SurfaceEdge, b, pc.Edges) + pc.FirstInterval;
    const auto chart = BindlessBuffer(SurfaceChart, b, pc.Patches)[SurfaceIndex(pc.Charts, p - pc.First)];
    device auto &place = BindlessBufferMutable(SurfacePlacement, b, pc.Placement)[p];
    if (!pc.ClipCount) place.Dirty = 0u;
    const uint n = place.Divisions, k = min(n, 4u), tiles = (n / k) * (n / k);
    uint vertices = (n - 1u) * (n - 1u), samples = 0u;
    bool invalid = n > 1024u, changed = place.Local != n;
    for (uint s = 0; s < 4; ++s) {
        const auto r = chart.Sides[s];
        const uint step = r.Span / n;
        for (uint j = min(r.Begin, r.End); j < max(r.Begin, r.End); ++j) {
            const auto edge = edges[j];
            changed |= state[j].Step != state[j].First;
            const uint count = (edges[j + 1].Coordinate - edge.Coordinate) / state[j].Step;
            invalid |= step < 2u || !count || (state[j].Step != step && 2u * state[j].Step != step);
            samples += count;
            if (edge.Owner == i * 4u + s) vertices += count - 1u;
        }
    }
    const uint splits = samples - 4u * n;
    const bool reopen = chart.EndCap && (splits || n != 1u);
    invalid |= reopen || splits > 4u * n;
    if (reopen && chart.EndCap < SurfaceDomain::Isolation) place.Dirty |= SurfaceChange::Refine;
    if (changed) place.Dirty |= SurfaceChange::Topology;
    const uint depth = BindlessBuffer(uint, b, pc.Requests)[p];
    // A neighbor may have forced finer boundary segments after projection.
    const uint coarse = !splits && depth <= MaxSurfaceDepth && n == (1u << depth) ? (place.Dirty >> 8) : 0u;
    place.Dirty &= 255u;
    if (place.Coarse != coarse) place.Dirty |= SurfaceChange::Topology;
    place.Coarse = coarse;
    const uint reducedTiles = popcount(coarse) * (tiles / 4u);
    if (invalid) place.Dirty |= SurfaceChange::Failed;
    // Packing computes meshlet counts. Use that word to report the first reduced patch.
    const uint reduced = depth > MaxSurfaceDepth || (depth && chart.EndCap) ? i : InvalidOffset;
    place.First = {vertices - 8u * reducedTiles, tiles, tiles * (k + 1) * (k + 1) + splits - 8u * reducedTiles, 2u * n * n + splits - 16u * reducedTiles, reduced};
}

// A material edit changes grouping without changing the spline table.
inline uint SurfaceRoute(device const BindlessSet &b, constant SurfaceCutJob &pc, uint p) {
    if (pc.FacePrimitives.Slot == InvalidSlot) return pc.Routes.Offset;
    const uint face = BindlessBuffer(SurfacePatch, b, pc.Patches)[SurfaceIndex(pc.PatchBase, p - pc.First)].Face;
    const uint source = BindlessBuffer(uint, b, pc.FacePrimitives.Slot)[pc.FacePrimitives.Offset + face];
    return BindlessBuffer(uint, b, pc.Routes.Slot)[pc.Routes.Offset + 3u * source];
}

// Keep whole charts in patch order. Large charts already occupy a meshlet per tile.
// Local prefixes are bounded by 32 patches of at most 1024 by 1024 cells.
kernel void SurfacePack(JOB_TABLE_ARGS(SurfaceCutJob)) {
    JOB_TILE_THREAD(pc, block, SurfaceBalanceWidth);
    if (block >= (pc.Count + SurfaceBlockSize - 1) / SurfaceBlockSize) return;
    auto layout = BindlessBufferMutable(SurfacePlacement, b, pc.Placement);
    const uint begin = pc.First + block * SurfaceBlockSize, end = min(pc.First + pc.Count, begin + SurfaceBlockSize);
    SurfaceSize total = {};
    uint head = begin, primitive = InvalidOffset, reduced = InvalidOffset, dirty = 0;
    for (uint p = begin; p < end; ++p) {
        device auto &a = layout[p];
        const auto count = a.First;
        reduced = min(reduced, count.Meshlets);
        dirty |= a.Dirty;
        a.Dirty &= SurfaceChange::Geometry | SurfaceChange::Refine;
        const auto route = SurfaceRoute(b, pc, p);
        if (route != a.Primitive) dirty |= SurfaceChange::Topology;
        a.Primitive = route;
        const bool join = route == primitive && a.Divisions < 4u &&
            layout[head].Vertices + count.Corners <= uint(MeshletLimit::MaxVertices) &&
            layout[head].Triangles + count.Triangles <= uint(MeshletLimit::MaxTriangles);
        a.First = total;
        a.Local = join ? layout[head].Vertices : 0u;
        a.Vertices = a.Triangles = 0u;
        if (!join) {
            head = p;
            total.Meshlets += count.Tiles;
        }
        primitive = a.Divisions < 4u ? route : InvalidOffset;
        layout[head].Vertices += count.Corners;
        layout[head].Triangles += count.Triangles;
        total.Vertices += count.Vertices;
        total.Corners += count.Corners;
        total.Triangles += count.Triangles;
        total.Tiles += count.Tiles;
    }
    device auto &out = BindlessBufferMutable(SurfaceBlock, b, pc.Blocks)[pc.FirstBlock + block];
    out.Size = total;
    out.Reduced = reduced;
    out.Dirty = dirty;
}

kernel void SurfacePlace(JOB_TABLE_ARGS(SurfaceCutJob)) {
    JOB_TILE(pc);
    const uint p = pc.First + tile;
    const CutEdges edges{BindlessBuffer(SurfaceInterval, b, pc.Patches), pc.Intervals};
    const auto state = BindlessBufferMutable(SurfaceEdge, b, pc.Edges) + pc.FirstInterval;
    device auto &a = BindlessBufferMutable(SurfacePlacement, b, pc.Placement)[p];
    const auto blocks = BindlessBuffer(SurfaceBlock, b, pc.Blocks) + pc.FirstBlock;
    const auto block = blocks[tile / SurfaceBlockSize];
    const auto base = block.First;
    const auto chart = BindlessBuffer(SurfaceChart, b, pc.Patches)[SurfaceIndex(pc.Charts, p - pc.First)];
    const auto first = a.First;
    const uint n = a.Divisions, k = min(n, 4u), side = n / k;
    if (!lane) {
        uint connect = block.Dirty & (SurfaceChange::Topology | SurfaceChange::Connect);
        uint cursor = base.Vertices + first.Vertices + (n - 1) * (n - 1) - 8u * popcount(a.Coarse) * (side * side / 4u);
        for (uint s = 0; s < 4; ++s) {
            const auto r = chart.Sides[s];
            for (uint j = min(r.Begin, r.End); j < max(r.Begin, r.End); ++j) {
                const uint owner = edges[j].Owner;
                if (owner != 4 * tile + s) {
                    // A retained tile can reference a relocated neighbor's edge vertices.
                    connect |= blocks[owner / (4 * SurfaceBlockSize)].Dirty & SurfaceChange::Topology;
                    continue;
                }
                state[j].First = cursor;
                cursor += (edges[j + 1].Coordinate - edges[j].Coordinate) / state[j].Step - 1;
            }
        }
        // A retained block may have skipped projection and counting this frame.
        a.Dirty = (a.Dirty & block.Dirty & SurfaceChange::Geometry) | (block.Dirty & (SurfaceChange::Topology | SurfaceChange::Indices));
        if (connect) a.Dirty |= SurfaceChange::Connect;
    }
    if (!(block.Dirty & (SurfaceChange::Topology | SurfaceChange::Place | SurfaceChange::Connect | SurfaceChange::Indices))) return;
    const bool rebuild = block.Dirty & (SurfaceChange::Topology | SurfaceChange::Connect);
    uint2 extra = 0;
    for (uint start = 0; start < side * side; start += 32) {
        const uint t = start + lane, u = (t % side) * k, v = (t / side) * k;
        const auto tiles = BindlessBufferMutable(SurfaceTile, b, pc.Tiles) + base.Tiles + first.Tiles;
        const uint quadrant = uint(2u * u >= n) + 2u * uint(2u * v >= n);
        const uint shift = (a.Coarse >> quadrant) & 1u;
        uint mask = shift ? 255u : 0u;
        if (!rebuild && t < side * side) mask = tiles[t].Splits;
        if (!shift && rebuild && t < side * side) {
            for (uint s = 0; s < 4; ++s) {
                const uint4 starts(u, v, n - u - k, n - v - k);
                if (starts[(s + 1) & 3]) continue;
                const uint at = starts[s];
                const auto r = chart.Sides[s];
                for (uint j = 0; j < k; ++j) {
                    const uint coord = CoordinateAt(edges, r, (2 * (at + j) + 1) * (r.Span / (2 * n)));
                    const uint b0 = IntervalAt(edges, r, coord);
                    if ((coord - edges[b0].Coordinate) % state[b0].Step == 0u) mask |= 1u << (s * k + j);
                }
            }
        }
        const uint splits = popcount(mask);
        const uint width = k >> shift;
        const uint corners = (width + 1) * (width + 1), triangles = 2 * width * width;
        const uint2 count = uint2(corners, triangles) + splits;
        const uint2 offset = extra + simd_prefix_exclusive_sum(count);
        extra += simd_sum(count);
        if (t >= side * side) continue;
        const uint c = base.Corners + first.Corners + offset.x;
        const uint tri = base.Triangles + first.Triangles + offset.y;
        if (rebuild) tiles[t] = {p, c, tri, ushort(width), ushort(mask), ushort(u >> shift), ushort(v >> shift), ushort(n >> shift), ushort(a.Local)};
        else tiles[t].FirstTriangle = tri;
        if (!a.Local) {
            device auto &m = BindlessBufferMutable(MeshletRecord, b, pc.Meshlets)[base.Meshlets + first.Meshlets + t];
            m.Topology = 0;
            m.TriangleOffset = tri - pc.FirstTriangle;
            m.LocalTriangleOffset = tri;
            m.VertexOffset = c;
            m.TriangleCount = n < 4 ? a.Triangles : triangles + splits;
            m.VertexCount = n < 4 ? a.Vertices : corners + splits;
            m.Primitive = a.Primitive;
            m.GroupIndex = m.RefinedGroup = InvalidOffset;
        }
    }
}

kernel void SurfaceConnect(JOB_TABLE_ARGS(SurfaceCutJob)) {
    uint local;
    constant auto &pc = TileJobOf(jobs, b, table, group, local);
    device auto &record = BindlessBufferMutable(SurfaceTile, b, pc.Tiles)[pc.FirstTile + local];
    const auto tile = record;
    const uint p = tile.Patch, k = tile.Size;
    const auto chart = BindlessBuffer(SurfaceChart, b, pc.Patches)[SurfaceIndex(pc.Charts, p - pc.First)];
    const CutEdges edges{BindlessBuffer(SurfaceInterval, b, pc.Patches), pc.Intervals};
    const auto state = BindlessBuffer(SurfaceEdge, b, pc.Edges) + pc.FirstInterval;
    const auto a = BindlessBuffer(SurfacePlacement, b, pc.Placement)[p];
    if (!(a.Dirty & SurfaceChange::Connect)) return;
    const uint n = a.Divisions, stride = n / tile.Divisions;
    const auto base = BindlessBuffer(SurfaceBlock, b, pc.Blocks)[pc.FirstBlock + (p - pc.First) / SurfaceBlockSize].First;
    uint owners = 0;
    for (uint i = lane; i < TileCornerCount(tile); i += 32) {
        const uint2 uv = uint2(TileCoordinates(tile, i) * float(2 * n));
        const uint x = uv.x, y = uv.y;
        // Only one tile writes an interior point shared along a tile border.
        bool write = (x < 2 * stride * (tile.U + k) || x == 2 * n) && (y < 2 * stride * (tile.V + k) || y == 2 * n);
        uint index;
        if (x && y && x < 2 * n && y < 2 * n) {
            const uint u = x / 2 - 1, v = y / 2 - 1;
            index = base.Vertices + a.First.Vertices;
            if (!a.Coarse) index += v * (n - 1) + u;
            else {
                // Store horizontal and vertical tile borders first. Every tile
                // has 16 border corners, so its existing corner prefix also
                // counts all preceding interiors, whether they hold 9 or 1.
                const uint lines = n / 4 - 1, horizontal = lines * (n - 1);
                if (v % 4 == 3) index += v / 4 * (n - 1) + u;
                else if (u % 4 == 3) index += horizontal + (v - v / 4) * lines + u / 4;
                else {
                    const uint t = v / 4 * (n / 4) + u / 4;
                    index += horizontal + lines * (3 * n / 4) + tile.FirstCorner - (base.Corners + a.First.Corners + 16 * t);
                    if (k == 4) index += v % 4 * 3 + u % 4;
                }
            }
        } else {
            const auto boundary = SurfaceBoundary(x, y, 2 * n);
            const uint s = boundary.x, t = boundary.y;
            const auto r = chart.Sides[s];
            const uint value = CoordinateAt(edges, r, t * (r.Span / (2 * n)));
            const uint j = IntervalAt(edges, r, value);
            if (value == edges[j].Coordinate || value == edges[j + 1].Coordinate) {
                const auto edge = edges[value == edges[j].Coordinate ? j : j + 1];
                index = pc.FirstVertex + edge.Vertex;
                write &= edge.CornerOwner == 4 * (p - pc.First) + s;
            } else {
                const auto edge = edges[j];
                index = state[j].First + (value - edge.Coordinate) / state[j].Step - 1;
                write &= edge.Owner == 4 * (p - pc.First) + s;
            }
        }
        if (write) owners |= 1u << (i / 32);
        BindlessBufferMutable(uint, b, pc.Corners)[tile.FirstCorner + i] = index;
    }
    for (uint i = 0; i < 2; ++i) {
        const uint mask = uint((simd_vote::vote_t)simd_ballot(owners & (1u << i)));
        if (!lane) record.Owners[i] = mask;
    }
}
