#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"
#include "gpu/OpPoint.h"
#include "gpu/Transform.h"
#include "gpu/VolumeGrid.h"

struct OpOutput {
    NamedAttributeRef Attribute DEFAULT();
    AttributeType Type DEFAULT();
};

// Read zero for missing layers.
// Resolve a corner's vertex and face through connectivity and use the vertex position and shading normal.
struct OpGeometry {
    uint32_t Positions DEFAULT(InvalidSlot); // Vertex arena, by address
    uint32_t Normals DEFAULT(InvalidSlot); // Vertex or face normals, by address, and vertex normals for corners
    uint32_t FaceNormals DEFAULT(InvalidSlot), ClassMode DEFAULT(InvalidOffset); // Face normals by address
    SlotOffset SharpFaces DEFAULT(), CornerSectors DEFAULT(), NormalSectors DEFAULT(), CustomNormals DEFAULT(); // By handle
    NamedAttributeRef Tangents DEFAULT(); // By handle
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

// Each thread evaluates one point and writes Words output words to Result in order.
// Every grid that a voxel program reads is zero at the first point. Then each in turn is one, then each in turn is missing, and last all are missing.
struct OpPointPushConstants {
    OpProgramRef Program DEFAULT();
    SlotOffset Result DEFAULT();
    float Frame DEFAULT(), Time DEFAULT();
    uint32_t Attributes DEFAULT(), Words DEFAULT(); // Attributes of a voxel program
};

// Write the first Components words of output zero in top-down rows of Stride words per texel using one thread per texel.
// Store triangle addresses plus one, or zero for uncovered texels.
// Evaluate at the texel center or nearest triangle point within Margin texels and return zero beyond it.
// Use corner geometry for the call.
struct OpTexelsJob {
    OpCall Call DEFAULT();
    SlotOffset Texels DEFAULT(), Output DEFAULT();
    uint32_t TrianglesSlot DEFAULT(InvalidSlot); // Triangle arena, by address
    NamedAttributeRef Texcoords DEFAULT(); // The attribute with the layout
    uint32_t Width DEFAULT(), Height DEFAULT(), Margin DEFAULT(), Components DEFAULT(), Stride DEFAULT(), Tile DEFAULT();
};

// The attribute reference a grid program's coordinates hold, which names no values.
GPU_CONSTANT NamedAttributeRef GridCoordinates{0u, 0u};
// Write the first Components words of output zero in top-down rows of Stride floats per texel including the apron.
// Texel (x, y) has the coordinates ((x + 0.5 - Apron) / Width, 1 - (y + 0.5 - Apron) / Height).
struct OpGridPushConstants {
    OpProgramRef Program DEFAULT();
    SlotOffset Output DEFAULT();
    float Frame DEFAULT(), Time DEFAULT();
    uint32_t Width DEFAULT(), Height DEFAULT(), Apron DEFAULT(), Components DEFAULT(), Stride DEFAULT(), Tile DEFAULT();
};

// The outputs of a volume program, which are colors per unit length.
enum class VolumePart : uint32_t {
    Absorption,
    Scattering,
    Phase, // Scattering times the mean cosine of its angle
    Emission,
    AddedEmission, // The other half of emission that is a sum
    Count,
};
GPU_CONSTANT uint32_t VolumePartCount = uint32_t(VolumePart::Count);
// Evaluate a voxel program at each voxel of some bricks and then at the center of each of some tiles.
struct OpVoxelsPushConstants {
    OpProgramRef Program DEFAULT();
    SlotOffset Reads DEFAULT(); // One VolumeRead per attribute
    float Frame DEFAULT(), Time DEFAULT();
    uint32_t Attributes DEFAULT();
    uint32_t Missing DEFAULT(); // A bit per attribute that keeps its default value
    VolumeBuffers Store DEFAULT(); // For the attributes
    Affine ObjectFromVoxel DEFAULT();
    SlotOffset Corners DEFAULT(); // The minimum voxel of each brick
    SlotOffset Cubes DEFAULT(); // The VolumeTile of each tile
    uint32_t BrickCount DEFAULT(), TileCount DEFAULT();
    // The stored values. Bricks have halves if Half is set, and tiles have three words each.
    AttributeType Type DEFAULT();
    uint32_t Half DEFAULT();
    // Offsets in the buffer at slot Output for the parts to store. The first is the output of a program with one.
    uint32_t Output DEFAULT(InvalidSlot);
    GpuArray<uint32_t, VolumePartCount> Bricks DEFAULT(InvalidOffset, InvalidOffset, InvalidOffset, InvalidOffset, InvalidOffset), Tiles DEFAULT();
};
