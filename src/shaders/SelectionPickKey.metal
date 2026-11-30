#pragma once
#include "Bindless.metal"
#include "gpu/ElementSelectQuery.h"

// A depth's rank among the view's depths in 19 bits, lower for nearer.
// A perspective depth ranks by its float bits, which fall with distance at a constant relative step.
// An orthographic depth ranks by its distance from the view target's plane, on a scale that is linear near the plane and logarithmic far from it.
inline uint DepthRank(constant SceneViewUBO &view, float depth) {
    depth = metal::clamp(depth, 0.0f, 1.0f);
    if (view.ScreenPixelScale >= 0.0f) return (as_type<uint>(1.0f) - as_type<uint>(depth)) >> 13u;
    // The distance behind the target plane as a fraction of the plane's distance from the far plane.
    const float behind = 1.0f - depth / view.TargetDepth;
    const float bent = metal::sign(behind) * metal::log2(1.0f + metal::abs(behind) * 0x1p19f);
    const float nearest = metal::log2(1.0f + (1.0f / view.TargetDepth - 1.0f) * 0x1p19f), farthest = metal::log2(1.0f + 0x1p19f);
    return metal::min(uint((bent + nearest) / (nearest + farthest) * 0x1p19f), (1u << 19u) - 1u);
}

// Orders candidates by radial distance, depth rank, and then ID through atomic minimum operations.
inline uint PackElementPickKey(uint distance_sq, uint depth_rank) { return (distance_sq << 19) | depth_rank; }

// Reduces the first pass to a key and the second pass to the lowest ID with that key.
inline void WriteElementPick(
    device const BindlessSet &bindless, constant ElementSelectQuery &q, uint2 pixel, uint depth_rank, uint id
) {
    if (id == 0u || q.KeySlot == InvalidSlot) return;
    const int2 delta = int2(pixel) - int2(q.TargetPx);
    const uint distance_sq = uint(delta.x * delta.x + delta.y * delta.y);
    if (distance_sq > q.RadiusSq) return;

    device atomic_uint *key = BindlessBufferMutable(atomic_uint, bindless, q.KeySlot);
    const uint packed = PackElementPickKey(distance_sq, depth_rank);
    if (q.IdSlot == InvalidSlot) {
        atomic_fetch_min_explicit(key, packed, memory_order_relaxed);
        return;
    }
    if (packed != atomic_load_explicit(key, memory_order_relaxed)) return;
    atomic_fetch_min_explicit(BindlessBufferMutable(atomic_uint, bindless, q.IdSlot), id, memory_order_relaxed);
}
