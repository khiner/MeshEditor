#pragma once

#include "gpu/Types.h"

struct PrimitiveRecord {
    uint32_t PrimitiveIndex DEFAULT();
    uint32_t Topology DEFAULT(); // Triangle, line or point, and one material can have all three
    uint32_t PrimitiveMaterialOffset DEFAULT(InvalidOffset);
    // Construction slice of the owner's triangle id range.
    uint32_t TriangleOffset DEFAULT(), TriangleCount DEFAULT();
    uint32_t MeshletCount DEFAULT();
    // Pinned instances enumerate the finest node's canonical membership.
    uint32_t Level0Count DEFAULT();
    // The full-run span root and the leaf covering the original-geometry prefix.
    uint32_t LodRootNode DEFAULT(InvalidOffset);
    uint32_t LodFinestNode DEFAULT(InvalidOffset);
    // Reuse one primitive-wide simplification scale across LOD rebuilds.
    float SimplifyScale DEFAULT();
    uint32_t LodAttributes DEFAULT(~0u);
};
