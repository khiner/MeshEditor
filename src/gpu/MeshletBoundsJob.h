#pragma once

#include "gpu/ElementWork.h"

struct MeshletBoundsJob {
    ElementWork MeshletAddresses DEFAULT();
    uint32_t Count DEFAULT(), First DEFAULT();
    uint32_t VertexBase DEFAULT(), LocalTriangleBase DEFAULT(); // The owner's payload range bases
    SlotOffset PointData DEFAULT();
    SlotOffset VertexTable DEFAULT(), CornerTable DEFAULT(); // Table ranges for resolving cluster vertex references
    uint32_t MeshletSlot DEFAULT(InvalidSlot), MeshletVertexSlot DEFAULT(InvalidSlot), LocalTrianglesSlot DEFAULT(InvalidSlot);
    uint32_t CornerSlot DEFAULT(InvalidSlot), VertexSlot DEFAULT(InvalidSlot);
};

GPU_CONSTANT uint32_t MeshletBoundsTile = 32u;
