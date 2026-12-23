#pragma once

#include "gpu/SlotOffset.h"

// Omit the slot for absent layers.
// Index layer values by offset + handle, up to the domain handle bound.
struct ElementLayers {
    SlotOffset FacePrimitives DEFAULT(), VertexPrimitives DEFAULT();
    SlotOffset Skin DEFAULT(), Morph DEFAULT();
    SlotOffset CustomNormals DEFAULT();
    SlotOffset SharpFaces DEFAULT(), SharpEdges DEFAULT(); // Offsets in bits
    SlotOffset CornerSectors DEFAULT(), NormalSectors DEFAULT();
};
