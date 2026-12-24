#pragma once
#include "gpu/ElementWork.h"
#include "gpu/NamedAttributeRef.h"
#include "gpu/SlotOffset.h"

// Write point transforms by live rank with one tile per block.
struct InstanceTransformsJob {
    DomainBlocks Blocks DEFAULT();
    SlotOffset Transforms DEFAULT(), Handles DEFAULT();
    uint32_t VertexSlot DEFAULT();
    NamedAttributeRef Rotations DEFAULT(), Scales DEFAULT();
};

struct InstanceAttributeJob {
    SlotOffset Handles DEFAULT();
    NamedAttributeRef Source DEFAULT(), Destination DEFAULT();
    uint32_t Bound DEFAULT(), Count DEFAULT();
    AttributeType Type DEFAULT();
};

// Transform live vertices with one thread per address in [First, First + Count) using copy i / Bound for address First + i.
struct PlaceCopiesJob {
    SlotOffset PointData DEFAULT();
    SlotOffset Transforms DEFAULT();
    uint32_t First DEFAULT(), Bound DEFAULT(), Count DEFAULT();
    uint32_t VertexSlot DEFAULT(), LiveSlot DEFAULT();
};
