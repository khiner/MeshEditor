#pragma once
#include "gpu/ConnectivityRef.h"
#include "gpu/ElementLayers.h"
#include "gpu/MeshDisplay.h"
#include "gpu/SplatLayers.h"

struct MeshRecord {
    MeshDisplay Display DEFAULT();
    uint32_t VertexSlot DEFAULT(InvalidSlot);
    SlotOffset IndexSlotOffset DEFAULT(); // Corner vertex handles, or an extras record's bone and joint index run
    SlotOffset AuxIndices DEFAULT(); // An extras record's bone adjacency and ring index run
    uint32_t TriangleSlot DEFAULT(InvalidSlot);
    uint32_t CornerClassMode DEFAULT(InvalidOffset);
    ConnectivityRef Connectivity DEFAULT();
    uint32_t FaceCount DEFAULT();
    uint32_t MorphShadingAuthored DEFAULT();
    uint32_t PrimitiveMaterialOffset DEFAULT(InvalidOffset);
    ElementLayers Layers DEFAULT();
    SlotOffset PointData DEFAULT();
    SplatLayers Splats DEFAULT();
    // Face picks on the shaded preview resolve to the editable cage.
    SlotOffset CageFaces DEFAULT();
    uint32_t CageMesh DEFAULT();
    uint32_t SkinShadingAuthored DEFAULT();
};
