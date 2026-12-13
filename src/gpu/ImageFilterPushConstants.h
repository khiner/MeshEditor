#pragma once

#include "gpu/SlotOffset.h"

// Apply a separable filter with one thread per output texel.
// Center the filter at the output coordinate plus Offset along the active axis and clamp samples to the input bounds.
// Store Stride floats per texel in rows from the top.
// Weight box samples by overlap with Width and normalize Gaussian weights with standard deviation Width / 6.
struct ImageFilterPushConstants {
    SlotOffset Input DEFAULT(), Output DEFAULT();
    uint32_t InWidth DEFAULT(), InHeight DEFAULT(), OutWidth DEFAULT(), OutHeight DEFAULT(), Offset DEFAULT(), Stride DEFAULT(), Gaussian DEFAULT();
    float Width DEFAULT();
};
