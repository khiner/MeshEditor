#pragma once

#include "gpu/Transform.h"
#include "gpu/VolumeGrid.h"

// Offsets are in words from the start of the scratch buffer.

// Elements are triangles of three points or spheres of a center and a radius, in voxels from the minimum voxel of the first cell.
// Cells are the bricks of a box with x consecutive, then y.
struct VoxelizePushConstants {
    uint32_t Scratch DEFAULT(InvalidSlot);
    uint32_t Elements DEFAULT(), ElementCount DEFAULT();
    uint32_t Spheres DEFAULT();
    uvec3 Cells DEFAULT();
    float Inner DEFAULT(), Outer DEFAULT(); // The width of the band on each side of the surface, in voxels
    uint32_t Nearest DEFAULT(); // The fixed-point distance from each cell's center to its nearest element
    uint32_t Counts DEFAULT(); // The number of elements that each cell in the band lists, and then the place of the next one in List
    uint32_t Bricks DEFAULT(); // One VoxelizeBrick per cell in the band
    uint32_t List DEFAULT();
    uint32_t Windings DEFAULT(); // 64 per brick for its rows along x: the crossings in the row, and then the winding number where it starts
    uint32_t Values DEFAULT(); // 512 halves per brick
    uint32_t Active DEFAULT(); // 16 per brick
    uint32_t Overlaps DEFAULT(); // Set if a triangle mesh winds around a voxel more than once
    uint32_t LevelSet DEFAULT();
    float Band DEFAULT(), Offset DEFAULT(); // The largest distance of a level set, from a surface moved outward by Offset, in voxels
    float Scale DEFAULT(); // Of a level set's distances, or a fog's density
    float Falloff DEFAULT(); // The depth where fog reaches its density, in voxels
};
struct VoxelizeBrick {
    uvec3 Cell DEFAULT();
    uint32_t First DEFAULT(), Count DEFAULT();
};
GPU_CONSTANT float VoxelizeSteps = 256.f; // Fixed-point distances per voxel
GPU_CONSTANT float BrickReach = 6.0621778f; // From the center of a brick to the centers of its corner voxels

// A dual vertex lies in a cube of eight adjacent voxels, and a block holds the cubes whose minimum voxels are in one brick.
// Each cube has a word with its first vertex in the block, its case, the side of its first corner and its first quad in the block.
struct SurfacePushConstants {
    VolumeBuffers Store DEFAULT();
    uint32_t Scratch DEFAULT(InvalidSlot);
    uint32_t Grid DEFAULT();
    float Threshold DEFAULT();
    uint32_t Below DEFAULT(); // Values below the threshold are inside, as in a level set
    uint32_t Blocks DEFAULT(), BlockCount DEFAULT(); // Three words per block with its minimum voxel
    uint32_t Nodes DEFAULT(), Children DEFAULT(); // The child of each node, with the number of each brick's block
    uint32_t Cases DEFAULT();
    uint32_t Cubes DEFAULT(); // 512 per block
    uint32_t VertexCounts DEFAULT(), QuadCounts DEFAULT(); // One per block, and then offsets
    uint32_t Positions DEFAULT(), Corners DEFAULT();
    uint32_t Flip DEFAULT();
    Affine ObjectFromVoxel DEFAULT();
};
// Edge 4 * a + k of a cube is along axis a, at the offsets in the bits of k along the next two axes.
// A case has two bits per edge with the edge's vertex, then the number of vertices, then a face.
GPU_CONSTANT uint32_t SurfaceVertexCountShift = 24u, SurfaceFaceShift = 27u;
GPU_CONSTANT uint32_t SurfaceNoFace = 7u; // Otherwise the face whose four edges belong to one vertex, as 2 * axis + side

GPU_CONSTANT uint32_t ScatterBlockPoints = 512u;
// Place points at random in each voxel, or keep the points of a lattice that are inside a volume.
struct ScatterPushConstants {
    VolumeBuffers Store DEFAULT();
    uint32_t Scratch DEFAULT(InvalidSlot);
    uint32_t Grid DEFAULT();
    float Threshold DEFAULT();
    uint32_t Below DEFAULT();
    float PointsPerVoxel DEFAULT(); // Per unit of density
    uint32_t Seed DEFAULT();
    uint32_t Blocks DEFAULT(); // Three words per block of voxels with its minimum voxel
    uvec3 LatticeCount DEFAULT(); // Of a lattice, or zero for random points
    vec3 LatticeFirst DEFAULT();
    float Spacing DEFAULT();
    uint32_t Counts DEFAULT(); // One per block, and then offsets
    uint32_t Positions DEFAULT();
    Affine ObjectFromVoxel DEFAULT(), VoxelFromObject DEFAULT();
};
