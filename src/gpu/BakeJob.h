#pragma once

#include "gpu/OpDriver.h"

// Looks along its own -z, with y up.
struct TexelCamera {
    Affine FromObject DEFAULT(); // From the mesh's space to the camera's
    vec2 Extent DEFAULT(); // Half the width and height of the view at distance one
};

// Every pass that draws a mesh to a top-down grid of texels reads this job. Texel (x, y) spans [x, x + 1] by [y, y + 1].
// With Texcoords, a triangle covers its place in the layout, and otherwise its place in the view of Camera.
// Allocate one count per triangle slot plus a terminator.
// Texels and Jumped store a triangle address plus one per texel, or zero for no triangle.
struct BakeJob {
    OpCall Call DEFAULT(); // With corner geometry
    DomainBlocks Triangles DEFAULT();
    uint32_t TrianglesSlot DEFAULT(InvalidSlot); // Triangle arena, by address
    NamedAttributeRef Texcoords DEFAULT(); // The attribute with the layout
    TexelCamera Camera DEFAULT();
    SlotOffset Counts DEFAULT(), Texels DEFAULT(), Jumped DEFAULT();
    SlotOffset Nearest DEFAULT(); // The smallest depth at each texel of a view as a float's bits, or BakeFar for no triangle
    uint32_t StoresDepths DEFAULT(); // Whether the cover pass stores the depths in Nearest, or the triangles with those depths in Texels
    uint32_t Width DEFAULT(), Height DEFAULT();
    SlotOffset Addresses DEFAULT(); // Optional subset of arena addresses covering this tile
    uint32_t Slots DEFAULT(), Tile DEFAULT();
    uint32_t Step DEFAULT(); // The margin pass's jump in texels
    // Write the first Components words of a value in Stride words per texel.
    // Evaluate at the texel center or nearest triangle point within Margin texels and write zero beyond it.
    SlotOffset Output DEFAULT();
    uint32_t Margin DEFAULT(), Components DEFAULT(), Stride DEFAULT();
};

GPU_CONSTANT uint32_t BakeFar = 0x7f7fffffu; // The largest float
