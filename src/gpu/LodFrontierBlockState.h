#pragma once

#include "gpu/Types.h"

struct LodFrontierBlockState {
    uint32_t NodeCount DEFAULT();
    uint32_t MeshletCount DEFAULT();
};
