#pragma once

#include "gpu/VisibilityShadingPushConstants.h"

// Rebase the visible cut's vertex handles into the sampled pose. Loose geometry follows the surface positions.
struct SurfaceMotionRef {
    uint32_t Slot DEFAULT(InvalidSlot), Vertices DEFAULT(), Loose DEFAULT();
};

struct MotionBlurTilesFlattenPushConstants {
    VisibilityShadingPushConstants Visibility DEFAULT();
    mat4 InvViewProj DEFAULT();
    uint32_t CameraMotion DEFAULT(), SurfaceMotionSlot DEFAULT(InvalidSlot), NextSurfaceMotionSlot DEFAULT(InvalidSlot);
};
