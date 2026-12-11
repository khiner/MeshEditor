// Fast math that keeps Inf and NaN semantics.
#pragma METAL fp math_mode(relaxed)
#include "RayGuide.h"
#include "gpu/BindlessBindings.h"
#include "gpu/ShadowFilterPushConstants.h"

using namespace metal;

constant int ShadowFilterTile = 16;
// The most pixels the filter reaches from a pixel along each axis.
constant int ShadowFilterReach = 4;
constant int ShadowFilterSpan = ShadowFilterTile + 2 * ShadowFilterReach;

// The surface a tile pixel holds, with a zero normal off every surface.
// The filter's row pass replaces its lights with their sums along its row.
struct ShadowFilterSurface {
    packed_half3 Normal, Shadowed, Unshadowed;
};

// The weight of a tile pixel for a pixel at `position` with `normal`, whose `inverse_footprint` is the reciprocal of the world distance between pixels at its depth, scaled by the square root of log2(e).
// It falls with the base-2 `spatial` exponent of the pixel distance, the tile pixel's distance from the pixel's plane in footprints, and the disagreement of their normals.
inline half ShadowFilterWeight(float3 position, float inverse_footprint, half3 normal, float4 geometry, half3 neighbor_normal, float spatial) {
    const half agreement = dot(normal, neighbor_normal);
    const half agreement2 = agreement * agreement, agreement4 = agreement2 * agreement2;
    const float plane = dot(float3(normal), geometry.xyz - position) * inverse_footprint;
    return half(exp2(spatial - plane * plane)) * agreement4 * agreement4;
}

// Adds to each surface pixel's color the unshadowed light of its sized and area lights, scaled by the ratio of their shadowed and unshadowed light filtered around it.
// The ratio is Heitz, Hill and McGuire's estimator, which keeps the detail of the pixel's own unshadowed light.
// The filter weighs a neighbor by its distance, the agreement of its normal and its distance from the pixel's plane.
// It filters the tile's rows and then its columns, and each pass weighs a neighbor against the surface at the middle of the pass's span.
// A tile whose surfaces all receive all or none of their sized and area lights' light adds each pixel's own shadowed light, which the filter would give.
kernel void ShadowFilterKernel(
    texture2d<float, access::read> shadowed [[texture(0)]],
    texture2d<float, access::read> unshadowed [[texture(1)]],
    depth2d<float, access::read> depth [[texture(2)]],
    texture2d<float, access::read_write> color [[texture(3)]],
    constant ShadowFilterPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 local [[thread_position_in_threadgroup]],
    uint index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    // A tile pixel's world position, and the reciprocal of its footprint scaled for `ShadowFilterWeight`, or zero off every surface.
    threadgroup float4 geometry[ShadowFilterSpan * ShadowFilterSpan];
    threadgroup ShadowFilterSurface surfaces[ShadowFilterSpan * ShadowFilterSpan];
    // Whether a tile surface receives some of its lights' light, and whether one misses some.
    threadgroup atomic_uint lit, shadowed_seen;
    const int2 extent = int2(color.get_width(), color.get_height());
    const int2 pixel = int2(group * uint(ShadowFilterTile) + local);
    const bool inside = all(pixel < extent);
    const int2 origin = int2(group) * ShadowFilterTile - ShadowFilterReach;
    constexpr uint Threads = ShadowFilterTile * ShadowFilterTile;
    if (index == 0u) {
        atomic_store_explicit(&lit, 0u, memory_order_relaxed);
        atomic_store_explicit(&shadowed_seen, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool any_lit = false, any_shadowed = false;
    for (uint i = index; i < uint(ShadowFilterSpan * ShadowFilterSpan); i += Threads) {
        const int2 p = origin + int2(i % uint(ShadowFilterSpan), i / uint(ShadowFilterSpan));
        // Until the geometry pass, a surface pixel's geometry holds its pixel and depth.
        float4 g(0);
        ShadowFilterSurface surface{};
        if (all(p >= 0) && all(p < extent)) {
            const float z = depth.read(uint2(p));
            if (z > 0.0f) {
                const float4 s = shadowed.read(uint2(p)), u = unshadowed.read(uint2(p));
                any_lit |= any(s.rgb > 0.0f);
                any_shadowed |= any(s.rgb < u.rgb * 0.999f);
                surface = {packed_half3(half3(DecodeRayNormal(float2(s.a, u.a)))), packed_half3(half3(s.rgb)), packed_half3(half3(u.rgb))};
                g = float4(float2(p), z, 1);
            }
        }
        geometry[i] = g;
        surfaces[i] = surface;
    }
    any_lit = simd_any(any_lit);
    any_shadowed = simd_any(any_shadowed);
    if (simd_lane == 0u) {
        if (any_lit) atomic_store_explicit(&lit, 1u, memory_order_relaxed);
        if (any_shadowed) atomic_store_explicit(&shadowed_seen, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&lit, memory_order_relaxed) == 0u || atomic_load_explicit(&shadowed_seen, memory_order_relaxed) == 0u) {
        if (inside && depth.read(uint2(pixel)) > 0.0f) color.write(color.read(uint2(pixel)) + float4(shadowed.read(uint2(pixel)).rgb, 0.0f), uint2(pixel));
        return;
    }
    const float4x4 clip_to_world = pc.ClipToWorld.Unpack();
    for (uint i = index; i < uint(ShadowFilterSpan * ShadowFilterSpan); i += Threads) {
        const float4 g = geometry[i];
        if (g.w == 0.0f) continue;
        const float3 position = RayWorldPoint(g.xy, g.z, float2(extent), clip_to_world);
        const float footprint = distance(RayWorldPoint(g.xy + float2(1, 0), g.z, float2(extent), clip_to_world), position);
        geometry[i] = float4(position, sqrt(M_LOG2E_F) / max(footprint, 1e-12f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sigma = pc.Radius;
    const int reach = min(int(ceil(2.0f * sigma)), ShadowFilterReach);
    const float falloff = -0.5f * M_LOG2E_F / (sigma * sigma);
    // Each row the column pass reads sums its tile columns along the row.
    const uint rows = uint(ShadowFilterTile + 2 * reach) * ShadowFilterTile;
    half3 row_shadowed[2], row_unshadowed[2];
    for (uint k = 0; k < 2; ++k) {
        row_shadowed[k] = row_unshadowed[k] = half3(0);
        const uint i = index + k * Threads;
        if (i >= rows) break;
        const int at = (int(i / ShadowFilterTile) + ShadowFilterReach - reach) * ShadowFilterSpan + int(i % ShadowFilterTile) + ShadowFilterReach;
        const float4 g = geometry[at];
        if (g.w == 0.0f) continue;
        const half3 normal = half3(surfaces[at].Normal);
        for (int x = -reach; x <= reach; ++x) {
            const ShadowFilterSurface neighbor = surfaces[at + x];
            const half weight = ShadowFilterWeight(g.xyz, g.w, normal, geometry[at + x], half3(neighbor.Normal), falloff * float(x * x));
            row_shadowed[k] += weight * half3(neighbor.Shadowed);
            row_unshadowed[k] += weight * half3(neighbor.Unshadowed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 2; ++k) {
        const uint i = index + k * Threads;
        if (i >= rows) break;
        const int at = (int(i / ShadowFilterTile) + ShadowFilterReach - reach) * ShadowFilterSpan + int(i % ShadowFilterTile) + ShadowFilterReach;
        surfaces[at].Shadowed = packed_half3(row_shadowed[k]);
        surfaces[at].Unshadowed = packed_half3(row_unshadowed[k]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!inside) return;
    const int at = (int(local.y) + ShadowFilterReach) * ShadowFilterSpan + int(local.x) + ShadowFilterReach;
    const float4 g = geometry[at];
    if (g.w == 0.0f) return;
    const half3 normal = half3(surfaces[at].Normal);
    float3 sum_shadowed(0), sum_unshadowed(0);
    for (int y = -reach; y <= reach; ++y) {
        const ShadowFilterSurface neighbor = surfaces[at + y * ShadowFilterSpan];
        const half weight = ShadowFilterWeight(g.xyz, g.w, normal, geometry[at + y * ShadowFilterSpan], half3(neighbor.Normal), falloff * float(y * y));
        sum_shadowed += float3(weight * half3(neighbor.Shadowed));
        sum_unshadowed += float3(weight * half3(neighbor.Unshadowed));
    }
    const float3 ratio = select(float3(0), sum_shadowed / sum_unshadowed, sum_unshadowed > 0.0f);
    color.write(color.read(uint2(pixel)) + float4(unshadowed.read(uint2(pixel)).rgb * ratio, 0.0f), uint2(pixel));
}
