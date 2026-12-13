#pragma once

#include "gpu/ElementHandleRange.h"
#include "gpu/ElementWork.h"

// Job indexes MeshTopologyJob in the scratch storage slot.
// ErrorSlot starts with the error word.
struct TopologyIdentityJob {
    uint32_t Job DEFAULT();
    SlotOffset Scratch DEFAULT();
    uint32_t FaceTriangleStartSlot DEFAULT(InvalidSlot);
    uint32_t ErrorSlot DEFAULT(InvalidSlot);
    GpuArray<SlotOffset, 2> Outputs DEFAULT(); // V, F
    GpuArray<ElementWork, 2> NewElements DEFAULT(); // Compact output ordinals
    GpuArray<ElementWork, 2> RetiredElements DEFAULT(); // Source handles
    GpuArray<ElementWork, 2> ReplacedElements DEFAULT(); // Old corners and triangles
    GpuArray<ElementHandleRange, 2> Inserted DEFAULT(); // The inserted handles of the new outputs, in compact order
};
