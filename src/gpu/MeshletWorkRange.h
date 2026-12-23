#pragma once

#include "gpu/RenderTableRuns.h"

// List the live meshlets among 64 handles from First, in WorkOffset order across ranges.
struct MeshletWorkRange {
    uvec2 Live DEFAULT();
    uint32_t Instance DEFAULT();
    uint32_t First DEFAULT();
    uint32_t WorkOffset DEFAULT();
    RenderTableRuns Tables DEFAULT();
};
