#pragma once
#include "gpu/SlotOffset.h"

// Dispatch one tile per cluster from First for Count handles and resolve triangle IDs relative to the record's range base.
struct MeshletOwnersJob {
    uint32_t First DEFAULT(), Count DEFAULT();
    uint32_t FirstMeshlet DEFAULT(), TriangleIdBase DEFAULT(), Topology DEFAULT();
    SlotOffset Owners DEFAULT(); // Owner range for handles below HandleBound
    uint32_t HandleBound DEFAULT();
    uint32_t MeshletSlot DEFAULT(), TriangleIdsSlot DEFAULT(), ErrorSlot DEFAULT();
};
