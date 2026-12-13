#pragma once

#include "gpu/Types.h"

// Commit preserves positions and marks no vertices, while Refresh marks every candidate.
enum class GeometryEditMode : uint32_t {
    Commit = 0,
    Refresh = 1,
};
