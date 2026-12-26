#pragma once

#include "gpu/ElementWork.h"
#include "gpu/Transform.h"
#include "gpu/VolumeGrid.h"

// The first three need two level sets.
enum class VolumeCombine : uint32_t {
    Union,
    Intersection,
    Difference,
    Add,
    Subtract,
    Multiply,
    Minimum,
    Maximum,
};
inline float CombineValues(VolumeCombine operation, float a, float b) {
    switch (operation) {
        case VolumeCombine::Union:
        case VolumeCombine::Minimum: return a < b ? a : b;
        case VolumeCombine::Intersection:
        case VolumeCombine::Maximum: return a > b ? a : b;
        case VolumeCombine::Difference: return a > -b ? a : -b;
        case VolumeCombine::Add: return a + b;
        case VolumeCombine::Subtract: return a - b;
        case VolumeCombine::Multiply: return a * b;
    }
    return a;
}

enum class VolumeDerivative : uint32_t { Gradient,
                                         Divergence,
                                         Curl,
                                         Laplacian };

enum class VoxelEdit : uint32_t {
    Field, // Values that are in place already
    Constant,
    Sample,
    Smooth,
    Clip,
    Deactivate,
    Combine,
    Differentiate,
    Advect,
};
// Evaluate an edit at each voxel of some bricks and then at the minimum voxel of each of some tiles.
// Offsets are in words from the start of the scratch buffer.
struct VoxelEditPushConstants {
    VolumeBuffers Store DEFAULT();
    uint32_t Scratch DEFAULT(InvalidSlot);
    VoxelEdit Edit DEFAULT();
    VolumeRead Read DEFAULT(), Other DEFAULT(); // From a voxel of the new grid, or from a point in object space for Advect and for Sample with Positions
    Affine ObjectFromVoxel DEFAULT();
    AttributeType Type DEFAULT(); // Of the new grid
    uint32_t Half DEFAULT(), LevelSet DEFAULT();
    uint32_t Background DEFAULT(InvalidOffset); // Three words
    uint32_t Corners DEFAULT(); // Three words per brick and then per tile with its minimum voxel
    uint32_t BrickCount DEFAULT();
    uint32_t Bricks DEFAULT(), Active DEFAULT(), Tiles DEFAULT(); // Tiles have three words each
    uint32_t Every DEFAULT(); // Every voxel has a value. Otherwise those that aren't in Active get the background value.
    uint32_t ByValue DEFAULT(); // Make the voxels with another value than the background active, except inside a level set's band
    // Three words per voxel and then per tile for Sample, once for Constant, or per point that MovePoints moves through Other.
    uint32_t Positions DEFAULT(InvalidOffset);
    uvec3 Samples DEFAULT(1u); // Reads to average along each axis of a voxel
    uint32_t Axis DEFAULT(); // Of a Gaussian with a third of Radius as its deviation, in voxels
    float Radius DEFAULT();
    vec3 Min DEFAULT(), Max DEFAULT(); // The box of Clip in object space
    uint32_t Invert DEFAULT();
    float DistanceScale DEFAULT(); // From object space to a level set's distances
    float Tolerance DEFAULT();
    VolumeCombine Operation DEFAULT();
    VolumeDerivative Derivative DEFAULT();
    Affine VoxelFromObject DEFAULT(); // For derivatives
    uint32_t Faces DEFAULT(); // Combine the stored components of two staggered grids at their faces
    float Step DEFAULT(); // In seconds, against the velocity
    uint32_t Steps DEFAULT();
};

// Write a grid's value at each live element's position to an attribute.
struct SampleElementsJob {
    VolumeBuffers Store DEFAULT();
    VolumeRead Read DEFAULT();
    DomainBlocks Blocks DEFAULT();
    NamedAttributeRef Positions DEFAULT(), Output DEFAULT();
    AttributeType Type DEFAULT();
};
