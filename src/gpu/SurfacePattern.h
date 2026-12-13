#pragma once

#include "gpu/Types.h"

// Store the patterned pixel count, dispatch arguments and linear pixel indices in that order.
GPU_CONSTANT uint32_t BufferIndex_PatternWork = 6u;
GPU_CONSTANT uint32_t SurfacePatternPixels = 4u;
// Store append count, dispatch arguments for groups of 64, listed count and two words per entry.
// Transfer the append count to the listed count and reset it before the next hit kernel.
GPU_CONSTANT uint32_t BufferIndex_PatternHits = 12u, BufferIndex_PatternQueue = 13u, BufferIndex_PatternPrograms = 14u;
GPU_CONSTANT uint32_t PatternHitsListed = 4u, PatternHitEntries = 8u;
