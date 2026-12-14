#pragma once
#include "gpu/NamedAttributeRef.h"
#include "gpu/SlotOffset.h"

// Write point transforms by live rank with one tile per block.
// Store blocks in local order followed by inclusive live prefixes.
struct InstanceTransformsJob {
    SlotOffset Blocks DEFAULT(), Transforms DEFAULT();
    uint32_t BlockCount DEFAULT();
    uint32_t VertexSlot DEFAULT(), MembershipSlot DEFAULT();
    NamedAttributeRef Rotations DEFAULT(), Scales DEFAULT();
};

// Transform live vertices with one thread per address in [First, First + Count) using copy i / Bound for address First + i.
struct PlaceCopiesJob {
    SlotOffset PointData DEFAULT();
    SlotOffset Transforms DEFAULT();
    uint32_t First DEFAULT(), Bound DEFAULT(), Count DEFAULT();
    uint32_t VertexSlot DEFAULT(), MembershipSlot DEFAULT();
};
