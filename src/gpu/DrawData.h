#pragma once
#include "gpu/ConnectivityRef.h"

#include "gpu/EditSelectionStorage.h"

struct DrawData {
    uint32_t VertexSlot DEFAULT(InvalidSlot);
    SlotOffset IndexSlotOffset DEFAULT(); // Corner vertex handles, or an extras record's bone and joint index run
    uint32_t FirstInstance DEFAULT();
    uint32_t TriangleSlot DEFAULT(InvalidSlot);
    uint32_t CornerClassMode DEFAULT(InvalidOffset);
    // Omit layer slots absent from the draw topology.
    SlotOffset CustomNormals DEFAULT(), SharpFaces DEFAULT(), SharpEdges DEFAULT();
    uint32_t AttributeRow DEFAULT(); // The mesh's row of named attribute references
    ConnectivityRef Connectivity DEFAULT();
    uint32_t FaceCount DEFAULT();
    EditSelectionStorage Selection DEFAULT();
    uint32_t SkinGroups DEFAULT(); // Groups of four joint influences per vertex, zero without an armature
    uint32_t ArmatureDeformOffset DEFAULT(InvalidOffset);
    uint32_t MorphWeightsOffset DEFAULT(InvalidOffset);
    uint32_t MorphTargetCount DEFAULT();
    // Authored morph normals combine base normals with weighted authored deltas.
    uint32_t MorphShadingAuthored DEFAULT(), SkinShadingAuthored DEFAULT();
    // The first values of the current pose. PosedFaces and PosedCorners follow the vertices after FirstNormal.
    uint32_t FirstPosition DEFAULT(InvalidOffset);
    uint32_t FirstNormal DEFAULT(InvalidOffset);
    uint32_t FirstMorphNormal DEFAULT(InvalidOffset);
    uint32_t PosedFaces DEFAULT(), PosedCorners DEFAULT();
    uint32_t InstanceMaterialOffset DEFAULT(InvalidOffset);
    uint32_t PrimitiveMaterialOffset DEFAULT(InvalidOffset);
    SlotOffset ElementPrimitives DEFAULT();
    SlotOffset Skin DEFAULT(), Morph DEFAULT();
    SlotOffset CornerSectors DEFAULT(), NormalSectors DEFAULT();
    SlotOffset PointData DEFAULT();
};
