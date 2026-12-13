#pragma once
#include "gpu/MeshElementSet.h"
#include "gpu/SlotOffset.h"

// Resolve refit handles through the record's node, meshlet, group and member sets.
struct LodNodeRefitJob {
    uint32_t Node DEFAULT();
    uint32_t NodeSet DEFAULT(InvalidOffset), MeshletSet DEFAULT(InvalidOffset), GroupSet DEFAULT(InvalidOffset), MemberSet DEFAULT(InvalidOffset);
};

// Refit Count nodes across records at a single depth.
struct LodNodeRefitPushConstants {
    SlotOffset Jobs DEFAULT();
    uint32_t Count DEFAULT();
    SetArenaSlots Nodes DEFAULT(), Meshlets DEFAULT(), Groups DEFAULT(), Members DEFAULT();
    uint32_t NodeSlot DEFAULT(), ParentSlot DEFAULT(), MeshletSlot DEFAULT(), GroupSlot DEFAULT(), MemberSlot DEFAULT(), ErrorSlot DEFAULT();
};
