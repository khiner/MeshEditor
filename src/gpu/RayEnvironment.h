#pragma once
#include "gpu/Types.h"
GPU_CONSTANT uint32_t RayEnvironmentSize = 64u;
GPU_CONSTANT uint32_t RayEnvironmentRows = 6u * RayEnvironmentSize;
GPU_CONSTANT uint32_t RayEnvironmentStride = RayEnvironmentSize + 1u;
GPU_CONSTANT uint32_t RayEnvironmentMarginal = RayEnvironmentRows * RayEnvironmentStride;
// Complemented indices denote the independent 2D sampler table.
constexpr uint32_t DistributionRows(uint32_t slot) { return int32_t(slot) < 0 ? RayEnvironmentSize : RayEnvironmentRows; }
