#pragma once

#include "gpu/Types.h"

// Posed-buffer slots are in SceneViewUBO.
struct BoundsReducePushConstants {
    uint32_t BoundsEntrySlot DEFAULT();
    uint32_t BoundsSlot DEFAULT();
    uint32_t TileMapSlot DEFAULT();
    uint32_t ValuesSlot DEFAULT();
    uint32_t NodesSlot DEFAULT();
    uint32_t MembersSlot DEFAULT();
    uint32_t FirstTile DEFAULT();
    uint32_t Level DEFAULT();
    uint32_t Displacement DEFAULT(); // Word offset of displaced positions in the tile buffer, or zero for the base pose.
};
