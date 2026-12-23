#pragma once
#include "gpu/MeshElementSet.h"
#include "gpu/SlotOffset.h"

// Recompute one node of a record's traversal tree from its children.
struct LodNodeRefitJob {
    uint32_t Node DEFAULT();
    SlotOffset Nodes DEFAULT();
    uint32_t NodeCount DEFAULT();
    uint32_t MeshletSet DEFAULT(InvalidOffset), GroupSet DEFAULT(InvalidOffset);
    SetArenaSlots MeshletSets DEFAULT(), GroupSets DEFAULT();
    uint32_t MeshletSlot DEFAULT(InvalidSlot), GroupSlot DEFAULT(InvalidSlot);
};
