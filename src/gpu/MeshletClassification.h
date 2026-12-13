#pragma once

#include "gpu/VisibleMeshlet.h"

// Copy the resolved cluster to each selected draw list during compaction.
struct MeshletClassification {
    uint32_t Routes DEFAULT();
    VisibleMeshlet Entry DEFAULT();
};
