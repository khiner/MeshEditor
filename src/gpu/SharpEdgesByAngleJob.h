#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Use one thread per edge slot.
struct SharpEdgesByAngleJob {
    ConnectivityRef Connectivity DEFAULT();
    DomainBlocks Edges DEFAULT();
    SlotOffset SharpEdges DEFAULT(); // Bits by edge handle, all zero
    uint32_t FaceNormalsSlot DEFAULT(InvalidSlot);
    float CosAngle DEFAULT();
};
