#pragma once

#include "gpu/ConnectivityRef.h"

// Selection domains are vertex, edge and face, in that order.
// Seeds and marks also address the halfedge domain.
GPU_CONSTANT uint32_t SelectionHalfedgeDomain = 3u;

// Invalidate changed element blocks and all incident blocks.
struct SelectionSeed {
    uint32_t Domain DEFAULT(), Word DEFAULT(), Bits DEFAULT();
};

// Derive the other two domains from Source when valid.
// Masks[d].Offset + a / 32 contains the bit for arena address a.
struct SelectionMeshUpdate {
    ConnectivityRef Connectivity DEFAULT();
    GpuArray<uint32_t, 3> Owners DEFAULT(); // The mesh's element sets, or InvalidOffset
    uint32_t FaceCount DEFAULT();
    uint32_t Source DEFAULT(InvalidOffset);
    GpuArray<SlotOffset, 3> Masks DEFAULT();
};

// Batch record offsets are words in the work slot.
// InvalidSlot Leaves disables aggregate writes.
// InvalidSlot Hidden treats all elements as visible.
// Use DirtyMask+1 words for open addressing from HashMix(key), with key = entry+1 and zero for empty slots.
// SeedUpdates maps Seeds to mesh updates.
// The dirty list contains count, two dispatch dimensions, then (domain << 30 | block, update) pairs.
// A valid Staged offset redirects derived masks to eight words per dirty entry in list order.
struct SelectionUpdatePushConstants {
    uint32_t VerticesSlot DEFAULT(InvalidSlot);
    uint32_t EdgeSharpnessSlot DEFAULT(InvalidSlot), FaceSharpnessSlot DEFAULT(InvalidSlot);
    GpuArray<uint32_t, 4> Blocks DEFAULT(); // Vertex, edge, face and halfedge membership
    GpuArray<uint32_t, 3> Leaves DEFAULT();
    GpuArray<uint32_t, 3> Hidden DEFAULT();
    uint32_t DirtyMask DEFAULT(), WorkSlot DEFAULT(InvalidSlot);
    uint32_t Updates DEFAULT(), Seeds DEFAULT(), SeedUpdates DEFAULT(), List DEFAULT();
    uint32_t SeedCount DEFAULT();
    uint32_t Staged DEFAULT(InvalidOffset);
};

// Scatter selected handles from (arena block, first output index) pairs in ascending local block order.
struct SelectionGatherPushConstants {
    SlotOffset Blocks DEFAULT();
    SlotOffset Output DEFAULT();
    uint32_t MaskSlot DEFAULT(InvalidSlot), BlocksSlot DEFAULT(InvalidSlot), Count DEFAULT();
};
