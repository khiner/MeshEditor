#pragma once

#include "gpu/Types.h"

struct ShadowFilterPushConstants {
    mat4 ClipToWorld DEFAULT();
    // The standard deviation of the filter's spatial weight, in pixels.
    float Radius DEFAULT();
};
