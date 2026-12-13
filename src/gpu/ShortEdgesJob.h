#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Use one thread per halfedge slot.
// Flag records any edge shorter than Distance.
// Junctions stores a count followed by edge and interior vertex pairs.
struct ShortEdgesJob {
    ConnectivityRef Connectivity DEFAULT();
    DomainBlocks Blocks DEFAULT();
    SlotOffset Flag DEFAULT();
    SlotOffset Junctions DEFAULT();
    uint32_t Capacity DEFAULT();
    uint32_t VertexSlot DEFAULT(InvalidSlot);
    float Distance DEFAULT();
};
