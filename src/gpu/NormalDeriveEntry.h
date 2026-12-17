#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Finite control points before the final projection, in a mesh read view or packed scratch.
struct LimitSamples {
    SlotOffset Positions DEFAULT(), Table DEFAULT();
};
struct NormalDeriveEntry {
    LimitSamples Limit DEFAULT();
    uint32_t PositionNamespace DEFAULT(InvalidOffset);
    SlotOffset Morph DEFAULT();
    uint32_t MorphTargetIndex DEFAULT(), MorphTargetCount DEFAULT();
    uint32_t VerticesSlot DEFAULT(InvalidSlot);
    uint32_t VertexBlocksSlot DEFAULT();
    ConnectivityRef Connectivity DEFAULT();
    uint32_t FaceBlocksSlot DEFAULT();
    SlotOffset CornerSectors DEFAULT(), NormalSectors DEFAULT();
    uint32_t VertexNormalNamespace DEFAULT(InvalidOffset);
    uint32_t SectorNamespace DEFAULT(InvalidOffset);
    uint32_t FaceNormalNamespace DEFAULT(InvalidOffset);
    // Absent work uses tiles of live blocks.
    ElementWork VerticesWork DEFAULT(), FacesWork DEFAULT();
    uint32_t VertexWorkCount DEFAULT(), FaceWorkCount DEFAULT();
};
