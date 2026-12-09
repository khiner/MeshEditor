#pragma once

#include "gpu/Types.h"

struct VideoYuvPushConstants {
    // The source texel at the capture region's top-left corner.
    uint32_t OriginX DEFAULT(), OriginY DEFAULT();
    // The capture region's extent, which each plane holds in rows of Width bytes.
    uint32_t Width DEFAULT(), Height DEFAULT();
};
