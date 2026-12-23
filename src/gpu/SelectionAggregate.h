#pragma once

#include "gpu/AABB.h"

// Vertex blocks sum selected positions and both vertex and face blocks bound live geometry.
struct SelectionAggregate {
    vec3 PositionSum DEFAULT();
    uint32_t Selected DEFAULT();
    AABB Bounds DEFAULT();
    uint32_t LiveCount DEFAULT();
    uint32_t Hidden DEFAULT();
};
