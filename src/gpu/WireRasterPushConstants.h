#pragma once

#include "gpu/MeshletDrawPushConstants.h"

struct WireRasterPushConstants {
    MeshletDrawPushConstants Meshlet DEFAULT();
    uint32_t CoverageSlot DEFAULT(InvalidSlot);
};
