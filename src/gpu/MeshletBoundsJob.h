#pragma once

#include "gpu/ElementWork.h"
#include "gpu/SplatLayers.h"

struct MeshletBoundsJob {
    ElementWork Meshlets DEFAULT(); // Meshlet handles, or the first Count handles without storage
    uint32_t Count DEFAULT(), FirstMeshlet DEFAULT();
    uint32_t VertexBase DEFAULT(), LocalTriangleBase DEFAULT(); // The owner's payload range bases
    SlotOffset PointData DEFAULT();
    SplatShape Splats DEFAULT();
    uint32_t FirstVertex DEFAULT(), FirstCorner DEFAULT(); // The mesh's first vertex and corner
    uint32_t MeshletSlot DEFAULT(InvalidSlot), MeshletVertexSlot DEFAULT(InvalidSlot), LocalTrianglesSlot DEFAULT(InvalidSlot);
    uint32_t CornerSlot DEFAULT(InvalidSlot), VertexSlot DEFAULT(InvalidSlot);
};

GPU_CONSTANT uint32_t MeshletBoundsTile = 32u;
