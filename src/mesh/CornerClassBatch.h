#pragma once

#include "gpu/CornerClassificationPushConstants.h"
#include "mesh/TiledJobBatch.h"

// Use one job per nonempty mesh with vertex tiles in domain zero.
// Targets specify the mesh, incoming corner bound and whole-mesh coverage.
struct CornerClassBatch {
    struct Target {
        uint32_t StoreId, Incoming;
        bool Complete;
    };
    TiledJobBatch<CornerClassificationJob, 1> Jobs;
    std::vector<Target> Targets{};
};
