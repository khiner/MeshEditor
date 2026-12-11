#pragma once

#include "gpu/Types.h"

#ifdef __METAL_VERSION__
#include "gpu/SceneViewUBO.h"
#endif

// The fragment lists hold each pixel's transparent fragments in front of its opaque surface.
// The buffer's first words are a header: the count of listed fragments, including those past the lists' capacity, then the threadgroup dispatch arguments of the kernels that run once per held entry.
// Each pixel's first entry follows the header, then the entries.
// An entry holds its triangle's key, its next entry, and its pixel as y times the width plus x.
// The shading kernel replaces the pixel and the word after it with the fragment's color.
GPU_CONSTANT uint32_t FragmentListHeader = 4u, FragmentEntryWords = 4u;
// No fragment follows a list's last entry.
GPU_CONSTANT uint32_t FragmentListEnd = ~0u;
// The threadgroup width of the kernels that run once per held entry.
GPU_CONSTANT uint32_t FragmentThreadgroup = 64u;

#ifdef __METAL_VERSION__
// The word of the pixel's first entry.
inline uint FragmentHead(constant SceneViewUBO &view, uint2 pixel) { return FragmentListHeader + pixel.y * view.PixelWidth + pixel.x; }
// The first word of the entry.
inline uint FragmentEntryWord(constant SceneViewUBO &view, uint entry) { return view.FragmentEntries + entry * FragmentEntryWords; }
// The pixel of an entry's pixel word.
inline uint2 FragmentPixel(constant SceneViewUBO &view, uint at) { return uint2(at % view.PixelWidth, at / view.PixelWidth); }
// Adds an entry with the key to the front of the pixel's list, unless the lists are full.
inline void ListFragment(device uint *words, constant SceneViewUBO &view, uint2 pixel, uint key) {
    const uint entry = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(words), 1u, memory_order_relaxed);
    if (entry >= view.FragmentCapacity) return;
    device uint *listed = words + FragmentEntryWord(view, entry);
    listed[0] = key;
    listed[1] = atomic_exchange_explicit(reinterpret_cast<device atomic_uint *>(words + FragmentHead(view, pixel)), entry, memory_order_relaxed);
    listed[2] = pixel.y * view.PixelWidth + pixel.x;
}
#endif
