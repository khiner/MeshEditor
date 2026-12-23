#pragma once

#include "gpu/ElementWork.h"
#include "gpu/NamedAttributeRef.h"

// UV (0, 0) is the upper left of the bake grid and texel (x, y) spans [x, x + 1] by [y, y + 1].
// Allocate one count per triangle slot plus a terminator.
// Texels and Jumped store a triangle address plus one per texel, or zero for no triangle.
struct BakeJob {
    DomainBlocks Triangles DEFAULT();
    uint32_t TrianglesSlot DEFAULT(InvalidSlot); // Triangle arena, by address
    NamedAttributeRef Texcoords DEFAULT(); // The attribute with the layout
    SlotOffset Counts DEFAULT(), Texels DEFAULT(), Jumped DEFAULT();
    uint32_t Width DEFAULT(), Height DEFAULT();
    SlotOffset Addresses DEFAULT(); // Optional subset of arena addresses covering this tile
    uint32_t Slots DEFAULT(), Tile DEFAULT();
    uint32_t Step DEFAULT(); // The margin pass's jump in texels
};

GPU_CONSTANT uint32_t BakeTile = 256u;
