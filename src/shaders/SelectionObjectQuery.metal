#pragma once
#include "SelectionPickKey.metal"
#include "gpu/ObjectSelectQuery.h"

// Sorts by current click epoch, radial distance, and depth rank so stale keys follow current candidates.
inline uint PackObjectPickKey(uint epoch_inv, uint dist_sq, uint depth_rank) {
    // Radial distance instead of its square keeps one-pixel resolution beyond sixteen pixels.
    const uint dist_u8 = metal::min(uint(metal::sqrt(float(dist_sq))), 0xffu);
    return (epoch_inv << 24u) | (dist_u8 << 16u) | (depth_rank >> 3u);
}

inline void WriteObjectSelect(
    device const BindlessSet &bindless, constant ObjectSelectQuery &q, uint2 pixel, uint depth_rank, uint id
) {
    if (id == 0u || id > q.MaxId) return;
    const uint bit = id - 1u;
    if (q.BoxResultSlot != InvalidSlot &&
        pixel.x >= q.Box.x && pixel.x <= q.Box.z && pixel.y >= q.Box.y && pixel.y <= q.Box.w) {
        device atomic_uint *bits = BindlessBufferMutable(atomic_uint, bindless, q.BoxResultSlot);
        atomic_fetch_or_explicit(&bits[bit >> 5u], 1u << (bit & 31u), memory_order_relaxed);
    }
    if (q.BestKeySlot == InvalidSlot) return;
    const int2 delta = int2(pixel) - int2(q.TargetPx);
    const uint dist_sq = uint(delta.x * delta.x + delta.y * delta.y);
    if (dist_sq > q.RadiusSq) return;
    device atomic_uint *keys = BindlessBufferMutable(atomic_uint, bindless, q.BestKeySlot);
    atomic_fetch_min_explicit(&keys[bit], PackObjectPickKey(q.EpochInv, dist_sq, depth_rank), memory_order_relaxed);
    device atomic_uint *seen = BindlessBufferMutable(atomic_uint, bindless, q.SeenBitsSlot);
    atomic_fetch_or_explicit(&seen[bit >> 5u], 1u << (bit & 31u), memory_order_relaxed);
}
