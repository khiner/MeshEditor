#pragma once

// Bound the live meshlets among Count handles from First in one pose.
struct PosedMeshletBoundsJob {
    uint32_t FirstGroup DEFAULT(), Count DEFAULT(), Instance DEFAULT();
    uint32_t First DEFAULT();
};

struct PosedMeshletBoundsPushConstants {
    uint32_t JobsSlot DEFAULT(), JobCount DEFAULT();
    uint32_t MeshletSlot DEFAULT();
    uint32_t MeshletVertexSlot DEFAULT();
    uint32_t MeshletLiveSlot DEFAULT();
};
