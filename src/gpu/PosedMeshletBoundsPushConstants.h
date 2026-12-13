#pragma once

#include "gpu/MeshElementSet.h"

// Expand pinned finest nodes through the member and meshlet sets on the GPU, with output addresses independent of rank.
struct PosedMeshletBoundsJob {
    uint32_t FirstGroup DEFAULT(), Count DEFAULT(), Instance DEFAULT();
    uint32_t Members DEFAULT(), MemberSet DEFAULT(), MeshletSet DEFAULT();
};

struct PosedMeshletBoundsPushConstants {
    uint32_t JobsSlot DEFAULT(), JobCount DEFAULT();
    uint32_t MeshletSlot DEFAULT();
    uint32_t MeshletVertexSlot DEFAULT();
    uint32_t PosedMeshletBoundsSlot DEFAULT();
    uint32_t PosedMeshletBoundsNodesSlot DEFAULT();
    SetArenaSlots Members DEFAULT(), Meshlets DEFAULT();
    uint32_t MemberSlot DEFAULT();
};
