#include "VoxelGrid.h"
#include "gpu/VolumeConvert.h"

// Rows are tested against triangles in fixed point, so that a row through an edge crosses exactly one of the triangles that share it.
constant float RowSteps = 4096.f;

struct SurfaceElement {
    float3 A, B, C;
    float Radius; // Of a sphere at A
    float3 Lo, Hi;
};
struct Voxelizer {
    device uint *Words;
    constant VoxelizePushConstants &Pc;

    template<typename T = uint> device T *Run(uint offset) const { return reinterpret_cast<device T *>(Words + offset); }
    SurfaceElement Get(uint i) const {
        if (Pc.Spheres) {
            const float4 s = float4(Run<packed_float4>(Pc.Elements)[i]);
            return {s.xyz, s.xyz, s.xyz, s.w, s.xyz - s.w, s.xyz + s.w};
        }
        device const packed_float3 *p = Run<packed_float3>(Pc.Elements) + 3u * i;
        const float3 a(p[0]), b(p[1]), c(p[2]);
        return {a, b, c, 0.f, min3(a, b, c), max3(a, b, c)};
    }
    bool InBand(int nearest) const {
        const float d = float(nearest) / VoxelizeSteps;
        return d > -(Pc.Inner + BrickReach) && d <= Pc.Outer + BrickReach;
    }
    // Whether an element at this distance from a brick's center can be the nearest one to any of its voxels.
    bool Reaches(float d, int nearest) const { return d <= float(nearest + 1) / VoxelizeSteps + 2.f * BrickReach; }
};
#define VOXELIZE_ARGS uint i [[thread_position_in_grid]], device const BindlessSet &b [[buffer(BufferIndex_Bindless)]], constant VoxelizePushConstants &pc [[buffer(BufferIndex_PushConstants)]]
inline Voxelizer Make(device const BindlessSet &b, constant VoxelizePushConstants &pc) { return {BindlessBufferMutable(uint, b, pc.Scratch), pc}; }

inline float SquaredToSegment(float3 p, float3 a, float3 b) {
    const float3 edge = b - a, from = p - a;
    const float3 away = from - edge * saturate(dot(from, edge) / max(dot(edge, edge), 1e-20f));
    return dot(away, away);
}
inline float SquaredToTriangle(float3 p, float3 a, float3 b, float3 c) {
    const float3 normal = cross(b - a, c - a);
    const float size = dot(normal, normal);
    if (size > 0.f && dot(cross(normal, b - a), p - a) >= 0.f && dot(cross(normal, c - b), p - b) >= 0.f && dot(cross(normal, a - c), p - c) >= 0.f) {
        const float along = dot(normal, p - a);
        return along * along / size;
    }
    return min3(SquaredToSegment(p, a, b), SquaredToSegment(p, b, c), SquaredToSegment(p, c, a));
}

// Visit the cells whose centers are close enough to an element for the band, with the distance from each.
template<typename Visit> inline void VisitCells(thread const Voxelizer &v, thread const SurfaceElement &e, Visit visit) {
    constant VoxelizePushConstants &pc = v.Pc;
    const uint3 cells(pc.Cells);
    const float reach = pc.Outer + BrickReach, side = 8.f, middle = 3.5f;
    const int3 first = max(int3(ceil((e.Lo - reach - middle) / side)), 0), last = min(int3(floor((e.Hi + reach - middle) / side)), int3(cells) - 1);
    // Take each column of cells along the main axis of a triangle's normal, and only the part near the triangle's plane.
    const float3 normal = pc.Spheres ? float3(0) : cross(e.B - e.A, e.C - e.A), size = abs(normal);
    const uint w = size.x >= max(size.y, size.z) ? 0u : size.y >= size.z ? 1u :
                                                                           2u,
               s = (w + 1u) % 3u, t = (w + 2u) % 3u;
    const float longest = max3(e.Hi.x - e.Lo.x, e.Hi.y - e.Lo.y, e.Hi.z - e.Lo.z);
    const bool slab = !pc.Spheres && length(normal) > 1e-3f * longest * longest;
    const float half_slab = slab ? (reach + 1.f) * length(normal) / size[w] : 0.f;
    int3 cell;
    for (cell[t] = first[t]; cell[t] <= last[t]; ++cell[t]) {
        for (cell[s] = first[s]; cell[s] <= last[s]; ++cell[s]) {
            int from = first[w], to = last[w];
            if (slab) {
                const float across = normal[s] * (side * float(cell[s]) + middle - e.A[s]) + normal[t] * (side * float(cell[t]) + middle - e.A[t]);
                const float at = e.A[w] - across / normal[w];
                from = max(from, int(ceil((at - half_slab - middle) / side)));
                to = min(to, int(floor((at + half_slab - middle) / side)));
            }
            for (cell[w] = from; cell[w] <= to; ++cell[w]) {
                const float3 center = side * float3(cell) + middle;
                const float d = pc.Spheres ? distance(center, e.A) - e.Radius : sqrt(SquaredToTriangle(center, e.A, e.B, e.C));
                if (d <= reach) visit(BoxIndex(uint3(cell), cells), d);
            }
        }
    }
}

kernel void VoxelizeNearest(VOXELIZE_ARGS) {
    const Voxelizer v = Make(b, pc);
    device atomic_int *nearest = v.Run<atomic_int>(pc.Nearest);
    VisitCells(v, v.Get(i), [&](uint cell, float d) { atomic_fetch_min_explicit(&nearest[cell], int(floor(d * VoxelizeSteps)), memory_order_relaxed); });
}
// Count the elements near each brick, and then write them to its part of the list.
kernel void VoxelizeList(VOXELIZE_ARGS) {
    const Voxelizer v = Make(b, pc);
    device const int *nearest = v.Run<int>(pc.Nearest);
    device atomic_uint *next = v.Run<atomic_uint>(pc.Counts);
    VisitCells(v, v.Get(i), [&](uint cell, float d) {
        if (!v.InBand(nearest[cell]) || !v.Reaches(d, nearest[cell])) return;
        const uint at = atomic_fetch_add_explicit(&next[cell], 1u, memory_order_relaxed);
        if (pc.List) v.Run(pc.List)[at] = i;
    });
}

// Return the change of the winding number where the row through (y, z) along x crosses a triangle, and the first voxel after the crossing.
inline int CrossRow(thread const SurfaceElement &e, int2 row, thread int &after) {
    if (any(float2(row) < e.Lo.yz - 1.f) || any(float2(row) > e.Hi.yz + 1.f)) return 0;
    const int2 at = row * int(RowSteps);
    const int2 a = int2(rint(e.A.yz * RowSteps)) - at, c = int2(rint(e.C.yz * RowSteps)) - at, d = int2(rint(e.B.yz * RowSteps)) - at;
    const auto area = [](int2 p, int2 q) { return long(p.x) * long(q.y) - long(p.y) * long(q.x); };
    // Each is twice the area of the triangle from the row to an edge.
    long ab = area(a, d), bc = area(d, c), ca = area(c, a);
    const long total = ab + bc + ca;
    if (total == 0) return 0;
    const int sign = total > 0 ? 1 : -1;
    const auto inside = [&](long edge, int2 p, int2 q) {
        const int2 along = sign * (q - p);
        return edge * sign > 0 || (edge == 0 && (along.y > 0 || (along.y == 0 && along.x < 0)));
    };
    if (!inside(ab, a, d) || !inside(bc, d, c) || !inside(ca, c, a)) return 0;
    const float x = (float(bc) * e.A.x + float(ca) * e.B.x + float(ab) * e.C.x) / float(total);
    after = int(floor(clamp(x, e.Lo.x, e.Hi.x))) + 1;
    return -sign;
}

// One thread per row of voxels along x in a brick.
kernel void VoxelizeRows(VOXELIZE_ARGS) {
    const Voxelizer v = Make(b, pc);
    const VoxelizeBrick brick = v.Run<VoxelizeBrick>(pc.Bricks)[i >> 6u];
    const int3 first = int3(uint3(brick.Cell)) * 8;
    const int2 row = first.yz + int2(i >> 3u & 7u, i & 7u);
    int sum = 0;
    for (uint k = 0u; k < brick.Count; ++k) {
        int after;
        const int change = CrossRow(v.Get(v.Run(pc.List)[brick.First + k]), row, after);
        if (change && after >= first.x && after < first.x + 8) sum += change;
    }
    v.Run<int>(pc.Windings)[i] = sum;
}

// One threadgroup per brick.
kernel void VoxelizeValues(VOXELIZE_ARGS) {
    const Voxelizer v = Make(b, pc);
    const VoxelizeBrick brick = v.Run<VoxelizeBrick>(pc.Bricks)[i >> 9u];
    const int first = int(brick.Cell.x) * 8;
    const int3 voxel = int3(uint3(brick.Cell)) * 8 + BrickVoxel(i);
    const float3 p = float3(voxel);
    float d = max(pc.Inner, pc.Outer);
    if (pc.Spheres) {
        for (uint k = 0u; k < brick.Count; ++k) {
            const SurfaceElement e = v.Get(v.Run(pc.List)[brick.First + k]);
            d = min(d, distance(p, e.A) - e.Radius);
        }
    } else {
        int winding = v.Run<int>(pc.Windings)[(i >> 9u << 6u) + (i & 63u)];
        float nearest = d * d;
        for (uint k = 0u; k < brick.Count; ++k) {
            const SurfaceElement e = v.Get(v.Run(pc.List)[brick.First + k]);
            int after;
            if (const int change = CrossRow(e, voxel.yz, after); change && after >= first && after <= voxel.x) winding += change;
            const float3 away = max(max(e.Lo - p, p - e.Hi), 0.f);
            if (dot(away, away) < nearest) nearest = min(nearest, SquaredToTriangle(p, e.A, e.B, e.C));
        }
        d = winding ? -sqrt(nearest) : sqrt(nearest);
        if (abs(winding) > 1) atomic_store_explicit(v.Run<atomic_uint>(pc.Overlaps), 1u, memory_order_relaxed);
    }
    d -= pc.Offset;
    const bool active = pc.LevelSet ? abs(d) < pc.Band : d < 0.f;
    const float value = pc.LevelSet ? pc.Scale * clamp(d, -pc.Band, pc.Band) : !active ? 0.f :
        pc.Falloff > 0.f                                                               ? pc.Scale * min(-d / pc.Falloff, 1.f) :
                                                                                         pc.Scale;
    v.Run<half>(pc.Values)[i] = half(clamp(value, float(-HALF_MAX), float(HALF_MAX)));
    StoreBit(v.Run(pc.Active), i, active);
}
