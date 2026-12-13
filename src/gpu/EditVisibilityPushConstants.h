#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Mark newly hidden source handles before propagating changes to other domains.
// Order vertex, edge and face masks by arena address within each domain.
// Allocate one word per 32 handles below each domain bound.
struct EditVisibilityPushConstants {
    ConnectivityRef Connectivity DEFAULT();
    GpuArray<DomainBlocks, 3> Blocks DEFAULT();
    GpuArray<uint32_t, 3> HiddenSlot DEFAULT(), SelectionSlot DEFAULT();
    GpuArray<uint32_t, 3> Changes DEFAULT();
    uint32_t FaceCount DEFAULT();
    uint32_t ScratchSlot DEFAULT(InvalidSlot); // Scratch buffer for all offsets
    uint32_t Source DEFAULT();
    uint32_t Unselected DEFAULT(); // Hides the unselected elements instead of the selected
};
