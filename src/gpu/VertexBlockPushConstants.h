#pragma once

#include "gpu/SlotOffset.h"

// Each canonical vertex block spans this many threadgroups, one lane per element slot.
GPU_CONSTANT uint32_t VertexBlockGroups = 4u;

struct VertexBlockPushConstants {
    SlotOffset Blocks DEFAULT(); // The mesh's ascending vertex blocks, from this dispatch's first block.
    uint32_t Instance DEFAULT();
    uint32_t MembershipSlot DEFAULT(InvalidSlot);
    // Static block bounds, InvalidSlot for a posed instance or a mesh without selection aggregates.
    uint32_t LeafSlot DEFAULT(InvalidSlot);
    // Posed block bounds, InvalidOffset for a static instance.
    uint32_t BoundsNamespace DEFAULT(InvalidOffset);
    uint32_t BoundsNodesSlot DEFAULT(InvalidSlot);
    uint32_t BoundsValuesSlot DEFAULT(InvalidSlot);
    uint32_t BoundsMembersSlot DEFAULT(InvalidSlot);
    // Excite mode draws only the selected vertices and picks them by their unoffset ids.
    uint32_t SoundPoints DEFAULT();
    // Use InvalidSlot to skip depth pyramid culling.
    uint32_t PyramidSamplerSlot DEFAULT(InvalidSlot);
    // Cull blocks below this projected diameter in pixels.
    float MinDiameterPixels DEFAULT();
};
