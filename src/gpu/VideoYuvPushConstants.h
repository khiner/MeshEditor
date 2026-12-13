#pragma once

#include "gpu/Types.h"

struct VideoYuvPushConstants {
    // The source texel at the capture region's top-left corner.
    uint32_t OriginX DEFAULT(), OriginY DEFAULT();
    // Use an even frame width.
    uint32_t Width DEFAULT(), Height DEFAULT();
};
