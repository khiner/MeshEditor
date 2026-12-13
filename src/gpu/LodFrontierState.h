#pragma once

#include "gpu/Types.h"

struct LodFrontierState {
    uint32_t NodeCount DEFAULT();
    uint32_t BlockCount DEFAULT();
};
