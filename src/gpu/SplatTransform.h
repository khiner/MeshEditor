#pragma once

#include "gpu/SplatLayers.h"
#include "gpu/Transform.h"

// Turn and stretch Count splats from First, or the ones in Mask.
struct SplatTransformJob {
    SplatLayers Splats DEFAULT();
    uint32_t First DEFAULT(), Count DEFAULT();
    SlotOffset Mask DEFAULT();
    mat3 Linear DEFAULT(1.f);
    mat3 Turn DEFAULT(1.f); // The orthogonal part of Linear, which turns the harmonics
    // With transforms, one for each Bound splats replaces both matrices.
    SlotOffset Transforms DEFAULT();
    uint32_t Bound DEFAULT();
};
