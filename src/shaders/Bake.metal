// The triangles' bounds span fewer than 2^32 rows of texels in all.
#include "BakeTexels.metal"
#include "OpCall.metal"

inline uint BakeTriangleAddress(device const BindlessSet &b, thread const BakeJob &job, uint i) {
    if (job.Addresses.Slot != InvalidSlot) return BindlessBuffer(uint, b, job.Addresses.Slot)[job.Addresses.Offset + i];
    return job.Triangles.First * MeshElementBlockSize + i;
}
inline BakeTriangle BakeTriangleAt(device const BindlessSet &b, thread const BakeJob &job, uint address) { return BakeTriangleOf(b, job, BakeCorners(b, job, address)); }
// Bound texel centers inclusively with a tolerance for rounding, and encode an empty range with last < first.
inline float4 BakeBounds(BakeTriangle t, thread const BakeJob &job) {
    const float3 z = BakeDepths(t);
    const float2 size{float(job.Width), float(job.Height)};
    if (all(z <= 0.0f) || !any(cross(t.Q[1] - t.Q[0], t.Q[2] - t.Q[0]) != 0.0f)) return float4(0.0f, 0.0f, -1.0f, -1.0f);
    // A triangle that crosses the camera's plane can reach any texel.
    if (any(z <= 0.0f)) return float4(float2(0.0f), size - 1.0f);
    const float2 p = t.Q[0].xy / z.x, q = t.Q[1].xy / z.y, r = t.Q[2].xy / z.z, tolerance = 0.5f + size * RelativePrecision;
    return float4(max(ceil(min3(p, q, r) - tolerance), 0.0f), min(floor(max3(p, q, r) - 1.0f + tolerance), size - 1.0f));
}
// Bound the columns that the triangle covers in a row, with one more at each end for rounding, and use last < first for none.
inline float2 BakeSpan(BakeTriangle t, float4 bounds, float row) {
    // The corners' weights are linear along the row. Start in the middle of the bounds, with the rounding of BakeEdges for an edge along the row.
    const float middle = 0.5f * (bounds.x + bounds.z);
    t = BakeAround(t, float2(middle, row) + 0.5f);
    const float3 edges = BakeEdges(t, float2(0.0f));
    const float side = sign(dot(edges, BakeDepths(t)));
    float low = bounds.x, high = bounds.z;
    for (uint k = 0u; k < 3u; ++k) {
        const float3 a = t.Q[(k + 1u) % 3u], b = t.Q[(k + 2u) % 3u];
        const float slope = side * (a.y * b.z - a.z * b.y), crossing = middle - side * edges[k] / slope;
        if (slope > 0.0f) low = max(low, ceil(crossing) - 1.0f);
        else if (slope < 0.0f) high = min(high, floor(crossing) + 1.0f);
    }
    return float2(low, high);
}
inline device uint *BakeWords(device const BindlessSet &b, SlotOffset words) { return words.Slot == InvalidSlot ? nullptr : BindlessBufferMutable(uint, b, words.Slot) + words.Offset; }

// Count zero rows for triangles that cover no texel and append a zero terminator.
kernel void BakeTriangleCounts(JOB_TABLE_ARGS(BakeJob)) {
    JOB_THREAD(tiled, i);
    const BakeJob job = tiled;
    if (i > job.Slots) return;
    uint count = 0u;
    if (i < job.Slots && (job.Addresses.Slot != InvalidSlot || BlockHandle(i, b, job.Triangles) != InvalidOffset)) {
        const float4 bounds = BakeBounds(BakeTriangleAt(b, job, BakeTriangleAddress(b, job, i)), job);
        if (all(bounds.zw >= bounds.xy)) count = uint(bounds.w - bounds.y + 1.0f);
    }
    BakeWords(b, job.Counts)[i] = count;
}

// Store the smallest depth at each texel center, or the largest address of the triangles that cover it, in a view only at that depth.
// Stride rows from the scan by the larger of the texel count and triangle slot count.
kernel void BakeCoverTexels(JOB_TABLE_ARGS(BakeJob)) {
    JOB_THREAD(tiled, i);
    const BakeJob job = tiled;
    const uint slots = job.Slots, threads = max(job.Width * job.Height, slots);
    if (i >= threads) return;
    device const uint *first = BakeWords(b, job.Counts);
    device uint *nearest = BakeWords(b, job.Nearest), *covered = BakeWords(b, job.Texels);
    for (uint k = i; k < first[slots]; k += threads) {
        const uint slot = PartitionPoint(slots, [&](uint m) { return first[m + 1u] <= k; });
        const uint address = BakeTriangleAddress(b, job, slot);
        const BakeTriangle t = BakeTriangleAt(b, job, address);
        const float4 bounds = BakeBounds(t, job);
        const uint row = uint(bounds.y) + k - first[slot];
        const float2 span = BakeSpan(t, bounds, float(row));
        for (float column = span.x; column <= span.y; column += 1.0f) {
            const float depth = BakeDepth(t, float2(column, float(row)) + 0.5f);
            if (!(depth > 0.0f)) continue;
            const uint texel = row * job.Width + uint(column);
            if (job.StoresDepths) atomic_fetch_min_explicit(AtomicWord(nearest + texel), as_type<uint>(depth), memory_order_relaxed);
            else if (!nearest || nearest[texel] == as_type<uint>(depth)) atomic_fetch_max_explicit(AtomicWord(covered + texel), address + 1u, memory_order_relaxed);
        }
    }
}

// Compare the current triangle with eight neighbors at Step texels and break equal distances by larger address.
kernel void BakeMarginJump(JOB_TABLE_ARGS(BakeJob)) {
    JOB_THREAD(tiled, i);
    const BakeJob job = tiled;
    if (i >= job.Width * job.Height) return;
    device const uint *from = BakeWords(b, job.Texels);
    const int2 texel{int(i % job.Width), int(i / job.Width)};
    const float2 center = float2(texel) + 0.5f;
    const auto distance_to = [&](uint held) {
        const BakeTriangle t = BakeLayoutTriangle(b, job, BakeCorners(b, job, held - 1u));
        return BakeDistance(t, BakeNearest(t, center), center);
    };
    uint nearest = from[i];
    float distance = nearest ? distance_to(nearest) : INFINITY;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            const int2 at = texel + int2(x, y) * int(job.Step);
            if (any(at < 0) || at.x >= int(job.Width) || at.y >= int(job.Height)) continue;
            const uint held = from[uint(at.y) * job.Width + uint(at.x)];
            if (!held || held == nearest) continue;
            const float d = distance_to(held);
            if (d < distance || (d == distance && held > nearest)) {
                nearest = held;
                distance = d;
            }
        }
    }
    BakeWords(b, job.Jumped)[i] = nearest;
}

// Write a view's depth at each texel, or its normal in camera space from 0 to 1 and a one, with zeros for no triangle.
// A normal points to the side of the triangle that the camera sees.
kernel void BakeViewSurface(JOB_TABLE_ARGS(BakeJob)) {
    JOB_THREAD(tiled, i);
    const BakeJob job = tiled;
    if (i >= job.Width * job.Height) return;
    float4 out{0.0f};
    if (job.StoresDepths) {
        const uint nearest = BakeWords(b, job.Nearest)[i];
        if (nearest != BakeFar) out.x = as_type<float>(nearest);
    } else if (const uint held = BakeWords(b, job.Texels)[i]) {
        const uint3 corners = BakeCorners(b, job, held - 1u);
        const float3 weights = BakeWeights(BakeTriangleOf(b, job, corners), float2(i % job.Width, i / job.Width) + 0.5f);
        const float3 p = BakeSeen(b, job, corners.x), flat = cross(BakeSeen(b, job, corners.y) - p, BakeSeen(b, job, corners.z) - p);
        float3 normal = job.Camera.FromObject.Linear.Unpack() * OpTrianglePoint(b, tiled.Call, ConnectivityView{b, job.Call.Geometry.Connectivity}, corners, weights).Normal;
        if (!(length_squared(normal) > 0.0f)) normal = flat;
        out = float4(normalize(dot(flat, p) > 0.0f ? -normal : normal) * 0.5f + 0.5f, 1.0f);
    }
    OpWriteTexel(b, job.Output, i, job.Stride, reinterpret_cast<const thread uint *>(&out), job.Components);
}
