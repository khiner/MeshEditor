#pragma once

#include "gpu/AABB.h"

GPU_CONSTANT uint32_t SelectionLiveSharp = 1u;
GPU_CONSTANT uint32_t SelectionLiveSmooth = 2u;

// Vertex blocks sum selected positions and both vertex and face blocks bound live geometry.
struct SelectionAggregate {
    vec3 PositionSum DEFAULT();
    uint32_t Selected DEFAULT();
    AABB Bounds DEFAULT();
    uint32_t LiveCount DEFAULT();
    uint32_t Flags DEFAULT();
    uint32_t Hidden DEFAULT();
};
