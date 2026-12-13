#pragma once

#include "Range.h"
#include "mesh/MeshSchema.h"

// Write tetrahedral wireframe ranges once on modal solve load for read-only rendering.
struct TetBuffers {
    Range Positions{};
    Range EdgeIndices{};
};
