#pragma once

#include "gpu/MeshElementSet.h"

// Bound the live meshlets among Count handles from First in one pose.
struct PosedMeshletBoundsJob {
    uint32_t FirstGroup DEFAULT(), Count DEFAULT(), Instance DEFAULT();
    uint32_t First DEFAULT(), MeshletSet DEFAULT();
};

struct PosedMeshletBoundsPushConstants {
    uint32_t JobsSlot DEFAULT(), JobCount DEFAULT();
    uint32_t MeshletSlot DEFAULT();
    uint32_t MeshletVertexSlot DEFAULT();
    SetArenaSlots Meshlets DEFAULT();
};
