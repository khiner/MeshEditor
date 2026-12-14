#pragma once
#include "gpu/ConnectivityRef.h"

#include "gpu/EditSelectionStorage.h"

// Resolve record-relative handles through connectivity tables independently of primitive ranges.
struct DrawData {
    uint32_t VertexSlot DEFAULT(InvalidSlot);
    SlotOffset IndexSlotOffset DEFAULT(); // Corner vertex handles, or an extras record's bone and joint index run
    uint32_t ModelSlot DEFAULT(InvalidSlot);
    uint32_t FirstInstance DEFAULT();
    uint32_t TriangleSlot DEFAULT(InvalidSlot);
    uint32_t CornerClassMode DEFAULT(InvalidOffset);
    // Omit layer slots absent from the draw topology.
    SlotOffset CustomNormals DEFAULT();
    SlotOffset CornerTangent DEFAULT();
    SlotOffset CornerColor DEFAULT();
    GpuArray<SlotOffset, 4> CornerUvs DEFAULT();
    ConnectivityRef Connectivity DEFAULT();
    uint32_t FaceCount DEFAULT();
    EditSelectionStorage Selection DEFAULT();
    uint32_t SkinGroups DEFAULT(); // Groups of four joint influences per vertex, zero without an armature
    uint32_t ArmatureDeformOffset DEFAULT(InvalidOffset);
    uint32_t MorphDeformOffset DEFAULT(InvalidOffset);
    uint32_t MorphWeightsOffset DEFAULT(InvalidOffset);
    uint32_t MorphTargetCount DEFAULT();
    // Authored morph normals combine base normals with weighted authored deltas.
    uint32_t MorphShadingAuthored DEFAULT();
    // Current-pose values keyed by vertex, sector root and face arena addresses.
    uint32_t PositionNamespace DEFAULT(InvalidOffset);
    uint32_t MorphNormalNamespace DEFAULT(InvalidOffset);
    uint32_t VertexNormalNamespace DEFAULT(InvalidOffset);
    uint32_t SectorNamespace DEFAULT(InvalidOffset);
    uint32_t FaceNormalNamespace DEFAULT(InvalidOffset);
    uint32_t InstanceMaterialOffset DEFAULT(InvalidOffset);
    uint32_t PrimitiveMaterialOffset DEFAULT(InvalidOffset);
    SlotOffset ElementPrimitives DEFAULT();
    SlotOffset Skin DEFAULT(), Morph DEFAULT();
    SlotOffset CornerSectors DEFAULT(), NormalSectors DEFAULT();
    SlotOffset PointData DEFAULT();
};
