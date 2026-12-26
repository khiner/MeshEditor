#pragma once

#include "gpu/SlotOffset.h"

// Spherical harmonics up to degree 3
GPU_CONSTANT uint32_t MaxHarmonics = 16u;
// A splat ends where its Gaussian is this many standard deviations from its center.
GPU_CONSTANT float SplatExtent = 3.f;
// Rays pass a splat where its opacity is lower than this.
GPU_CONSTANT float LeastRayOpacity = .01f;

struct SplatShape {
    SlotOffset Rotations DEFAULT(), Scales DEFAULT();
};
// The named attributes of a Gaussian cloud.
// Absent opacities read as one.
struct SplatLayers {
    SplatShape Shape DEFAULT();
    SlotOffset Opacities DEFAULT();
    uint32_t HarmonicSlot DEFAULT(InvalidSlot), HarmonicCount DEFAULT();
    GpuArray<uint32_t, MaxHarmonics> Harmonics DEFAULT();
};
