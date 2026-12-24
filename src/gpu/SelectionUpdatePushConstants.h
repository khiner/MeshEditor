#pragma once

#include "gpu/ConnectivityRef.h"

// Selection domains are vertex, edge and face, in that order.
// Seeds and marks also address the halfedge domain.
GPU_CONSTANT uint32_t SelectionHalfedgeDomain = 3u;

// Invalidate changed element blocks and all incident blocks.
// Word w covers the mesh's elements from 32w.
struct SelectionSeed {
    uint32_t Domain DEFAULT(), Word DEFAULT(), Bits DEFAULT();
};

// Derive the other two domains from Source when valid.
// Index the bits of Masks[d] and Hidden[d] by base plus handle and Leaves[d] by the base's block plus the mesh's block.
struct SelectionMeshUpdate {
    ConnectivityRef Connectivity DEFAULT();
    uint32_t FaceCount DEFAULT();
    uint32_t Source DEFAULT(InvalidOffset);
    GpuArray<SlotOffset, 3> Masks DEFAULT();
};

// Batch record offsets are words in the work slot.
// InvalidSlot Leaves disables aggregate writes.
// InvalidSlot Hidden treats all elements as visible.
// Use DirtyMask+1 words for open addressing from HashMix(key), with key = entry+1 and zero for empty slots.
// SeedUpdates maps Seeds to mesh updates.
// The dirty list contains count, two dispatch dimensions, then (domain << 30 | base's block + mesh block, update) pairs.
// A valid Staged offset redirects derived masks to eight words per dirty entry in list order.
struct SelectionUpdatePushConstants {
    uint32_t VerticesSlot DEFAULT(InvalidSlot);
    GpuArray<uint32_t, 4> Live DEFAULT(); // Vertex, edge, face and halfedge live bits
    GpuArray<uint32_t, 3> Leaves DEFAULT();
    GpuArray<uint32_t, 3> Hidden DEFAULT();
    uint32_t DirtyMask DEFAULT(), WorkSlot DEFAULT(InvalidSlot);
    uint32_t Updates DEFAULT(), Seeds DEFAULT(), SeedUpdates DEFAULT(), List DEFAULT();
    uint32_t SeedCount DEFAULT();
    uint32_t Staged DEFAULT(InvalidOffset);
};

// Scatter selected handles from (block of the mesh, first output index) pairs in ascending block order.
struct SelectionGatherPushConstants {
    SlotOffset Blocks DEFAULT();
    SlotOffset Output DEFAULT();
    uint32_t MaskSlot DEFAULT(InvalidSlot), Base DEFAULT(), Count DEFAULT();
};
