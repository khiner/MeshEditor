#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Tile the compact order for sparse vertex work and the mesh's vertex blocks otherwise.
struct CornerClassificationJob {
    ConnectivityRef Connectivity DEFAULT();
    ElementWork Vertices DEFAULT();
    uint32_t VertexCount DEFAULT();
    SlotOffset CornerSectors DEFAULT(), SharpFaces DEFAULT(), SharpEdges DEFAULT();
    ElementWork DirtyBlocks DEFAULT(), NeededBlocks DEFAULT();
    uint32_t State DEFAULT(); // Batch scratch words: incoming count, then face/edge flags
};

struct CornerClassificationPushConstants {
    uint32_t StorageSlot DEFAULT(InvalidSlot), JobsOffset DEFAULT(), TileMapOffset DEFAULT(), ScratchOffset DEFAULT();
    uint32_t FirstTile DEFAULT();
    uint32_t VertexLiveSlot DEFAULT(InvalidSlot);
};
