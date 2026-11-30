#pragma once

#include "gpu/AABB.h"

// The flags of an edge or face block: a live element of it is sharp, or smooth.
GPU_CONSTANT uint32_t SelectionLiveSharp = 1u;
GPU_CONSTANT uint32_t SelectionLiveSmooth = 2u;

// One canonical 256-element block of a selectable domain.
// Vertex blocks sum selected positions.
// Vertex and face blocks bound live geometry.
struct SelectionAggregate {
    vec3 PositionSum DEFAULT();
    uint32_t Selected DEFAULT();
    AABB Bounds DEFAULT();
    uint32_t LiveCount DEFAULT();
    uint32_t Flags DEFAULT();
    uint32_t Hidden DEFAULT();
};
