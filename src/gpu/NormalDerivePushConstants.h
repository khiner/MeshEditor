#pragma once

#include "gpu/Types.h"

// Phase 0 writes face normals to FaceNormalSlot for phase 1 to gather vertex and sector values.
// FirstTile and the buffer slots select the dispatch's tile range and posed or base storage.
struct NormalDerivePushConstants {
    uint32_t EntriesSlot DEFAULT();
    uint32_t EdgeSharpnessSlot DEFAULT();
    uint32_t FaceSharpnessSlot DEFAULT();
    uint32_t TileMapSlot DEFAULT();
    uint32_t FirstTile DEFAULT();
    uint32_t Phase DEFAULT();
    uint32_t PositionSlot DEFAULT();
    uint32_t PositionNodesSlot DEFAULT();
    uint32_t VertexNormalSlot DEFAULT();
    uint32_t VertexNormalNodesSlot DEFAULT();
    uint32_t PosedSectorNodesSlot DEFAULT();
    uint32_t PosedSectorValuesSlot DEFAULT();
    uint32_t FaceNormalSlot DEFAULT();
    uint32_t FaceNormalNodesSlot DEFAULT();
    uint32_t BaseFaceNormalSlot DEFAULT();
};
