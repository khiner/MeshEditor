#pragma once

#include "gpu/Types.h"

enum class MeshletRouteMode : uint32_t {
    Single = 0,
    Material = 1,
    Transmission = 2,
    // Solid and wireframe views draw lines and points as overlays.
    Visibility = 3,
    // Include lines and points in coverage for selection queries.
    Selection = 4,
};
