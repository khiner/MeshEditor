#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"
#include "gpu/OpPoint.h"

struct OpOutput {
    NamedAttributeRef Attribute DEFAULT();
    AttributeType Type DEFAULT();
};

// Read zero for missing layers except ColorAbsent for colors.
// Resolve a corner's vertex and face through connectivity and use the vertex position and shading normal.
struct OpGeometry {
    uint32_t Positions DEFAULT(InvalidSlot); // Vertex arena, by address
    uint32_t Normals DEFAULT(InvalidSlot); // Vertex or face normals, by address, and vertex normals for corners
    // Index face normals and sharpness by address and sector roots, normals and custom offsets by handle.
    uint32_t FaceNormals DEFAULT(InvalidSlot), FaceSharpness DEFAULT(InvalidSlot), ClassMode DEFAULT(InvalidOffset);
    SlotOffset CornerSectors DEFAULT(), NormalSectors DEFAULT(), CustomNormals DEFAULT();
    SlotOffset Tangents DEFAULT(), Colors DEFAULT(); // By handle
    GpuArray<SlotOffset, 4> Texcoords DEFAULT(); // By handle, with V down
    vec4 ColorAbsent DEFAULT();
    ConnectivityRef Connectivity DEFAULT();
};

struct OpCall {
    OpProgramRef Program DEFAULT();
    float Frame DEFAULT(), Time DEFAULT();
    DomainBlocks Blocks DEFAULT();
    OpGeometry Geometry DEFAULT();
};

// Evaluate live elements with one tile per block and one thread per slot.
struct OpElementsJob {
    OpCall Call DEFAULT();
    uint32_t OutputCount DEFAULT();
    GpuArray<OpOutput, OpMaxOutputs> Outputs DEFAULT();
};

// Use one tile per block and one thread per element slot.
// Mark true elements in eight mask words per block starting at Masks.Offset + 8b for block b.
struct OpMasksJob {
    OpCall Call DEFAULT();
    SlotOffset Masks DEFAULT();
};

// A single thread writes Words output words to Result.
struct OpPointPushConstants {
    OpProgramRef Program DEFAULT();
    SlotOffset Result DEFAULT();
    float Frame DEFAULT(), Time DEFAULT();
    uint32_t Words DEFAULT();
};

// Write the first Components words of output zero in top-down rows of Stride words per texel using one thread per texel.
// Store triangle addresses plus one, or zero for uncovered texels.
// Evaluate at the texel center or nearest triangle point within Margin texels and return zero beyond it.
// Use corner geometry for the call.
struct OpTexelsJob {
    OpCall Call DEFAULT();
    SlotOffset Texels DEFAULT(), Output DEFAULT();
    uint32_t TrianglesSlot DEFAULT(InvalidSlot); // Triangle arena, by address
    uint32_t Width DEFAULT(), Height DEFAULT(), Margin DEFAULT(), UvSet DEFAULT(), Components DEFAULT(), Stride DEFAULT(), Tile DEFAULT();
};

// Write the first Components words of output zero in top-down rows of Stride floats per texel including the apron.
// Texel (x, y) has the coordinates ((x + 0.5 - Apron) / Width, 1 - (y + 0.5 - Apron) / Height) in every set.
struct OpGridPushConstants {
    OpProgramRef Program DEFAULT();
    SlotOffset Output DEFAULT();
    float Frame DEFAULT(), Time DEFAULT();
    uint32_t Width DEFAULT(), Height DEFAULT(), Apron DEFAULT(), Components DEFAULT(), Stride DEFAULT(), Tile DEFAULT();
};
