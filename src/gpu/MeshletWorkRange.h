#pragma once

#include "gpu/RenderTableRuns.h"

// Flatten ranges in WorkOffset order regardless of producer.
// Members indexes the first leaf member handle.
struct MeshletWorkRange {
    uint32_t Instance DEFAULT();
    uint32_t Members DEFAULT();
    uint32_t MeshletCount DEFAULT();
    uint32_t WorkOffset DEFAULT();
    RenderTableRuns Tables DEFAULT();
};
