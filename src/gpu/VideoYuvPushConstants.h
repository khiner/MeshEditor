#pragma once

#include "gpu/Types.h"

struct VideoYuvPushConstants {
    // The source texel at the capture region's top-left corner.
    uint32_t OriginX DEFAULT(), OriginY DEFAULT();
    // The extent of the frame, whose width is even.
    uint32_t Width DEFAULT(), Height DEFAULT();
};
