#pragma once

#include "gpu/NamedAttributeRef.h"
#include "gpu/Transform.h"

#ifdef __METAL_VERSION__
using VoxelCoord = metal::packed_int3;
#else
using VoxelCoord = std::array<int32_t, 3>;
#endif

// Bricks hold 8³ voxels and nodes hold 16³ bricks.
GPU_CONSTANT uint32_t VolumeBrickLog2 = 3u, VolumeNodeLog2 = 7u, VolumeNodeBricks = 4096u;
// A tile larger than a brick has this many light cells.
GPU_CONSTANT uint32_t VolumeTileCellsLog2 = 4u, VolumeTileCells = 4096u;
// A node entry is the offset of the node's brick entries, and a brick entry is a brick's number.
// Either entry can instead be a tile's number with this bit, or have no values.
GPU_CONSTANT uint32_t VolumeTileBit = 0x80000000u;
GPU_CONSTANT uint32_t VolumeEmpty = 0xFFFFFFFFu;
// No values here, but a filtered read can reach values up to one voxel above on each axis.
GPU_CONSTANT uint32_t VolumeBorder = 0xFFFFFFFEu;

// The slots of the buffers that hold every grid.
struct VolumeBuffers {
    uint32_t Index DEFAULT(InvalidSlot), Values DEFAULT(InvalidSlot), Lattices DEFAULT(InvalidSlot), Grids DEFAULT(InvalidSlot);
};
// A cube of 8, 128 or 4096 voxels per side with one value.
struct VolumeTile {
    VoxelCoord Origin DEFAULT();
    uint32_t Side DEFAULT();
    uint32_t Active DEFAULT();
#ifndef __METAL_VERSION__
    bool operator==(const VolumeTile &) const = default;
#endif
};
// Offsets are in words from the index buffer's start.
struct VolumeLattice {
    VoxelCoord FirstNode DEFAULT();
    uint32_t Nodes DEFAULT(); // Entries with X consecutive, then Y
    uvec3 NodeCount DEFAULT();
    uint32_t BrickCount DEFAULT();
    uint32_t Bricks DEFAULT(); // Three words per brick with its minimum voxel
    uint32_t Tiles DEFAULT(); // VolumeTiles, with those of one brick per side first
    uint32_t TileCount DEFAULT(), BrickTiles DEFAULT(); // The number of tiles, and of those with one brick per side
};
// Offsets are in words from the value buffer's start.
struct VolumeGrid {
    uint32_t Lattice DEFAULT();
    AttributeType Type DEFAULT();
    uint32_t Half DEFAULT();
    uint32_t Staggered DEFAULT(); // Each component of a vector lies at the lower face of its voxel along its axis
    uint32_t Bricks DEFAULT(); // Voxel (x, y, z) of a brick has index x << 6 | y << 3 | z
    uint32_t Tiles DEFAULT(); // One value per tile
    uint32_t Maxima DEFAULT(); // The largest magnitude that a filtered read starting in each brick can reach
    vec3 Background DEFAULT();
};
// How to read a grid at points of another space.
struct VolumeRead {
    uint32_t Grid DEFAULT(InvalidOffset);
    Affine GridFromPoint DEFAULT();
    VectorTransform Vectors DEFAULT(); // From the grid's values to object space
};
