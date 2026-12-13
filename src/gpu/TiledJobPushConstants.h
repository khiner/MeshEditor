#pragma once

#include "gpu/Types.h"

// Index jobs, tiles and scratch in words from the batch storage slot.
struct TiledJobPushConstants {
    uint32_t StorageSlot DEFAULT(InvalidSlot);
    uint32_t JobsOffset DEFAULT(), TileMapOffset DEFAULT(), ScratchOffset DEFAULT();
    uint32_t FirstTile DEFAULT();
};
