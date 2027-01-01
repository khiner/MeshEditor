#pragma once
#include "gpu/SlotOffset.h"

// Recompute one node of a record's traversal tree from its children.
struct LodNodeRefitJob {
    uint32_t Node DEFAULT();
    SlotOffset Nodes DEFAULT();
    uint32_t FirstItem DEFAULT(); // Tree index of meshlet zero
    uint32_t ChildEnd DEFAULT(); // Exclusive tree index of this level's children
    uint32_t FirstMeshlet DEFAULT(), FirstGroup DEFAULT(), MeshletLiveSlot DEFAULT();
    uint32_t MeshletSlot DEFAULT(InvalidSlot), GroupSlot DEFAULT(InvalidSlot);
};
