#pragma once

#include "gpu/Types.h"

#ifndef __METAL_VERSION__
#include <span>
#endif

// Element blocks use 256 slots for vertices, halfedges, edges, faces and triangles.
GPU_CONSTANT uint32_t MeshElementBlockSize = 256u;
GPU_CONSTANT uint32_t MeshElementBlockWords = MeshElementBlockSize / 32u;
// Use smaller blocks for the sparser render domains of clusters, cluster groups and primitives, with one mask word per block.
GPU_CONSTANT uint32_t RenderBlockSize = 8u;
static_assert(RenderBlockSize <= 32u, "A render block's mask is one word");

#ifndef __METAL_VERSION__
struct ElementHandle {
    uint32_t Value{InvalidOffset};
    auto operator<=>(const ElementHandle &) const = default;
};
#endif
