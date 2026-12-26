#pragma once

#include "gpu/Types.h"

#ifdef __METAL_VERSION__
#include "gpu/SceneViewUBO.h"
#endif

// List transparent fragments in front of each pixel's opaque surface.
// The header contains the total count including overflow and the dispatch arguments for stored entries.
// Store pixel heads after the header, followed by entries of triangle key, next index and linear pixel index.
// Shading replaces the pixel index and following word with color, and in a view with volumes the key with the distance from the view plane.
GPU_CONSTANT uint32_t FragmentListHeader = 4u, FragmentEntryWords = 4u;
GPU_CONSTANT uint32_t FragmentListEnd = ~0u;
GPU_CONSTANT uint32_t FragmentThreadgroup = 64u;

#ifdef __METAL_VERSION__
inline uint FragmentHead(constant SceneViewUBO &view, uint2 pixel) { return FragmentListHeader + pixel.y * view.PixelWidth + pixel.x; }
inline uint FragmentEntryWord(constant SceneViewUBO &view, uint entry) { return view.FragmentEntries + entry * FragmentEntryWords; }
inline uint2 FragmentPixel(constant SceneViewUBO &view, uint at) { return uint2(at % view.PixelWidth, at / view.PixelWidth); }
// Count every fragment and prepend its entry only if capacity permits.
inline void ListFragment(device uint *words, constant SceneViewUBO &view, uint2 pixel, uint key) {
    const uint entry = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(words), 1u, memory_order_relaxed);
    if (entry >= view.FragmentCapacity) return;
    device uint *listed = words + FragmentEntryWord(view, entry);
    listed[0] = key;
    listed[1] = atomic_exchange_explicit(reinterpret_cast<device atomic_uint *>(words + FragmentHead(view, pixel)), entry, memory_order_relaxed);
    listed[2] = pixel.y * view.PixelWidth + pixel.x;
}
#endif
