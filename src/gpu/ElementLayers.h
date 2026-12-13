#pragma once

#include "gpu/SlotOffset.h"

// Omit the slot for absent layers.
// Index layer values by offset + handle, up to the domain handle bound.
struct ElementLayers {
    SlotOffset FacePrimitives DEFAULT(), VertexPrimitives DEFAULT();
    SlotOffset Skin DEFAULT(), Morph DEFAULT();
    SlotOffset CornerTangent DEFAULT(), CornerColor DEFAULT(), VertexColor DEFAULT();
    GpuArray<SlotOffset, 4> CornerUvs DEFAULT();
    SlotOffset CustomNormals DEFAULT();
    SlotOffset CornerSectors DEFAULT(), NormalSectors DEFAULT();
};
