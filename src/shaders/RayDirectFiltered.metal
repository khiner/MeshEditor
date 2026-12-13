#pragma METAL fp math_mode(relaxed)
// Compile the single-ray SIMD kernel separately to isolate its register layout from glass and multi-ray kernels.
#define FILTER_AREA_SHADOWS
#include "RayLighting.metal"
