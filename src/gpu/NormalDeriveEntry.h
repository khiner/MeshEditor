#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Finite control points before the final projection, in a mesh read view or packed scratch.
struct LimitSamples {
    SlotOffset Positions DEFAULT();
    uint32_t Vertices DEFAULT(); // Positions are Vertex records instead of packed points
};
struct NormalDeriveEntry {
    LimitSamples Limit DEFAULT();
    uint32_t FirstPosition DEFAULT(InvalidOffset); // The pose's positions, absent for base normals
    SlotOffset Morph DEFAULT();
    uint32_t MorphTargetIndex DEFAULT(), MorphTargetCount DEFAULT();
    uint32_t VerticesSlot DEFAULT(InvalidSlot);
    uint32_t VertexLiveSlot DEFAULT(), FaceLiveSlot DEFAULT();
    ConnectivityRef Connectivity DEFAULT();
    SlotOffset CornerSectors DEFAULT(), NormalSectors DEFAULT(), SharpFaces DEFAULT(), SharpEdges DEFAULT();
    // Destinations by handle. Base normals write sectors to NormalSectors.
    uint32_t FirstVertexNormal DEFAULT(), FirstFaceNormal DEFAULT(), FirstCornerNormal DEFAULT(InvalidOffset);
    // Absent work uses tiles of live blocks.
    ElementWork VerticesWork DEFAULT(), FacesWork DEFAULT();
    uint32_t VertexWorkCount DEFAULT(), FaceWorkCount DEFAULT();
};
