#pragma once
#include "gpu/SlotOffset.h"

// Recompute one node of a record's traversal tree from its children.
struct LodNodeRefitJob {
    uint32_t Node DEFAULT();
    SlotOffset Nodes DEFAULT();
    uint32_t NodeCount DEFAULT();
    uint32_t MeshletCount DEFAULT(); // One past the last live meshlet handle
    uint32_t FirstMeshlet DEFAULT(), FirstGroup DEFAULT(), MeshletLiveSlot DEFAULT();
    uint32_t MeshletSlot DEFAULT(InvalidSlot), GroupSlot DEFAULT(InvalidSlot);
};
