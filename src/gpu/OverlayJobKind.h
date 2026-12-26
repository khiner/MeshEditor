#pragma once

#include "gpu/Types.h"

enum class OverlayJobKind : uint32_t {
    Extras = 0,
    Bounds = 1,
    TetWire = 2,
    VolumeBounds = 3, // Nonzero SourceOffset for a volume without a drawn grid
};
