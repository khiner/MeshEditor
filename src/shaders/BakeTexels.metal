#pragma once
#include "ConnectivityRead.metal"
#include "gpu/BakeJob.h"

// Each corner's position in texels times its depth, and the depth, which is one in a layout.
struct BakeTriangle {
    float3 Q[3];
};
inline float2 BakeOrigin(uint tile) { return float2(tile % 10u, tile / 10u); }
inline uint3 BakeCorners(device const BindlessSet &b, thread const BakeJob &job, uint address) { return uint3(BindlessBuffer(packed_uint3, b, job.TrianglesSlot)[address]); }
// A corner's position in the camera's space
inline float3 BakeSeen(device const BindlessSet &b, thread const BakeJob &job, uint corner) {
    const ConnectivityView conn{b, job.Call.Geometry.Connectivity};
    return job.Camera.FromObject.Linear.Unpack() * float3(BindlessBuffer(Vertex, b, job.Call.Geometry.Positions)[conn.VertexAddress(conn.VertexOf(corner))].Position) + float3(job.Camera.FromObject.P);
}
// The margin pass reads up to nine triangles at a texel and calls this directly, without the code for a view.
inline BakeTriangle BakeLayoutTriangle(device const BindlessSet &b, thread const BakeJob &job, uint3 corners) {
    BakeTriangle t;
    for (uint c = 0u; c < 3u; ++c) {
        const float2 uv = float2(BindlessBuffer(packed_float2, b, job.Texcoords.ValuesSlot)[job.Texcoords.Offset + corners[c]]) - BakeOrigin(job.Tile);
        t.Q[c] = float3(float2(uv.x, 1.0f - uv.y) * float2(job.Width, job.Height), 1.0f);
    }
    return t;
}
inline BakeTriangle BakeTriangleOf(device const BindlessSet &b, thread const BakeJob &job, uint3 corners) {
    if (job.Texcoords.ValuesSlot != InvalidSlot) return BakeLayoutTriangle(b, job, corners);
    BakeTriangle t;
    for (uint c = 0u; c < 3u; ++c) {
        const float3 p = BakeSeen(b, job, corners[c]);
        t.Q[c] = float3(0.5f * float2(job.Width, job.Height) * (float2(p.x, -p.y) / float2(job.Camera.Extent) - p.z), -p.z);
    }
    return t;
}
inline float3 BakeDepths(BakeTriangle t) { return float3(t.Q[0].z, t.Q[1].z, t.Q[2].z); }
// Measure the corners' positions from a texel position.
inline BakeTriangle BakeAround(BakeTriangle t, float2 at) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    for (uint c = 0u; c < 3u; ++c) t.Q[c].xy -= t.Q[c].z * at;
    return t;
}
// Each corner's weight at a texel position, times a factor they share.
// Without fused operations, the triangles on both sides of an edge get exactly opposite values and cover complementary texels.
inline float3 BakeEdges(BakeTriangle t, float2 at) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    t = BakeAround(t, at);
    const float2 p = t.Q[0].xy, q = t.Q[1].xy, r = t.Q[2].xy;
    return float3(q.x * r.y - q.y * r.x, r.x * p.y - r.y * p.x, p.x * q.y - p.y * q.x);
}
inline float3 BakeWeights(BakeTriangle t, float2 at) {
    const float3 edges = BakeEdges(t, at);
    return edges / (edges.x + edges.y + edges.z);
}
// The depth at a texel position that the triangle covers, boundary included, and otherwise zero.
inline float BakeDepth(BakeTriangle t, float2 at) {
    const float3 edges = BakeEdges(t, at);
    if (!any(edges != 0.0f) || (any(edges < 0.0f) && any(edges > 0.0f))) return 0.0f;
    return max(dot(edges, BakeDepths(t)) / (edges.x + edges.y + edges.z), 0.0f);
}
// Return a layout's weights at the position inside the triangle or the nearest edge point outside.
inline float3 BakeNearest(BakeTriangle t, float2 c) {
    const float3 inside = BakeWeights(t, c);
    if (all(inside >= 0.0f)) return inside;
    float nearest = INFINITY;
    float3 weights = inside;
    for (uint k = 0u; k < 3u; ++k) {
        const uint next = (k + 1u) % 3u;
        const float2 a = t.Q[k].xy, ab = t.Q[next].xy - a;
        const float s = clamp(dot(c - a, ab) / max(dot(ab, ab), FLT_MIN), 0.0f, 1.0f);
        const float d = distance_squared(a + s * ab, c);
        if (d >= nearest) continue;
        nearest = d;
        weights = float3(0.0f);
        weights[k] = 1.0f - s;
        weights[next] = s;
    }
    return weights;
}
inline float BakeDistance(BakeTriangle t, float3 w, float2 c) { return distance(w.x * t.Q[0].xy + w.y * t.Q[1].xy + w.z * t.Q[2].xy, c); }
