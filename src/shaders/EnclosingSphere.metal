#pragma once
#include "gpu/MeshletRecord.h"

// Cone culling applies only when every triangle's first local index flags a flat face normal.
// `local` points at the cluster's first local triangle, and `position` reads a local vertex.
template<typename ReadPosition>
inline void FitClusterBounds(thread MeshletRecord &record, device const uchar *local, ReadPosition position) {
    float3 lo = float3(INFINITY), hi = float3(-INFINITY), lower[3], upper[3];
    for (uint i = 0u; i < record.VertexCount; ++i) {
        const float3 p = position(i);
        for (uint k = 0u; k < 3u; ++k) {
            if (p[k] < lo[k]) { lo[k] = p[k]; lower[k] = p; }
            if (p[k] > hi[k]) { hi[k] = p[k]; upper[k] = p; }
        }
    }
    uint axis = 0u;
    for (uint k = 1u; k < 3u; ++k) if (dot(lower[k] - upper[k], lower[k] - upper[k]) > dot(lower[axis] - upper[axis], lower[axis] - upper[axis])) axis = k;
    float3 center = (lower[axis] + upper[axis]) * 0.5f;
    float radius = distance(lower[axis], upper[axis]) * 0.5f;
    const float3 box_center = (lo + hi) * 0.5f;
    float box_radius = 0.f;
    for (uint i = 0u; i < record.VertexCount; ++i) {
        const float3 p = position(i);
        const float d = distance(center, p);
        if (d > radius) { const float next = (radius + d) * 0.5f; center += (p - center) * ((next - radius) / d); radius = next; }
        box_radius = max(box_radius, distance(box_center, p));
    }
    if (box_radius < radius) { center = box_center; radius = box_radius; }
    for (uint i = 0u; i < record.VertexCount; ++i) radius = max(radius, distance(center, position(i)));
    record.Center = packed_float3(center);
    record.Radius = radius * 1.00001f + 1e-30f;
    record.ConeAxisCutoff = 127u << 24u;
    if (record.Topology != 0u) return;
    float3 normal_sum = float3(0);
    for (uint i = 0u; i < record.TriangleCount; ++i) {
        if ((local[i * 3u] & 0x80u) == 0u) return;
        const float3 a = position(local[i * 3u] & 63u), c = position(local[i * 3u + 1u] & 63u), d = position(local[i * 3u + 2u] & 63u);
        const float3 n = cross(c - a, d - a);
        if (dot(n, n) > 0.f) normal_sum += normalize(n);
    }
    if (dot(normal_sum, normal_sum) == 0.f) return;
    const float3 cone_axis = normalize(normal_sum);
    float minimum = 1.f;
    for (uint i = 0u; i < record.TriangleCount; ++i) {
        const float3 a = position(local[i * 3u] & 63u), c = position(local[i * 3u + 1u] & 63u), d = position(local[i * 3u + 2u] & 63u);
        const float3 n = cross(c - a, d - a);
        if (dot(n, n) > 0.f) minimum = min(minimum, dot(cone_axis, normalize(n)));
    }
    if (minimum <= 0.f) return;
    const int3 quantized = int3(round(cone_axis * 127.f));
    const float error = length(cone_axis - float3(quantized) / 127.f);
    const uint cutoff = uint(min(127.f, ceil((sqrt(max(0.f, 1.f - minimum * minimum)) + error) * 127.f + 1.f)));
    record.ConeAxisCutoff = uint(uchar(quantized.x)) | (uint(uchar(quantized.y)) << 8u) | (uint(uchar(quantized.z)) << 16u) | (cutoff << 24u);
}
