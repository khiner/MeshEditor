#pragma once

#include "gpu/AABB.h"
#include "gpu/ObjectSelectQuery.h"
#include "gpu/Transform.h"
#include "gpu/VolumeGrid.h"

// A function constant outside the feature bits. Shaders that don't set it check the shutter at run time.
GPU_CONSTANT uint32_t VolumeMotionConstant = 65;
GPU_CONSTANT uint32_t VolumeSplatsConstant = 66;

// Slots of the volume buffers. Zero Count for a view without volumes.
struct VolumeSlots {
    uint32_t Count DEFAULT();
    uint32_t SliceAxis DEFAULT(InvalidOffset); // Show the plane of each volume across this axis of its object, at a part of its bounds
    float SlicePosition DEFAULT();
    uint32_t Draws DEFAULT(InvalidSlot), Views DEFAULT(InvalidSlot), Worlds DEFAULT(InvalidSlot), Terms DEFAULT(InvalidSlot), Cells DEFAULT(InvalidSlot), Gather DEFAULT(InvalidSlot), Sources DEFAULT(InvalidSlot), Dots DEFAULT(InvalidSlot);
    uint32_t Hits DEFAULT(InvalidSlot); // Present for ray tracing
    uint32_t Refractions DEFAULT(InvalidSlot); // For each entry of the fragment lists, if some surface refracts what is behind it
    uint32_t Shapes DEFAULT(InvalidSlot), FirstShape DEFAULT(), Boxes DEFAULT(InvalidSlot); // The acceleration structure of each draw that fills a mesh, and the bounds of each instance
    VolumeBuffers Store DEFAULT();
    uint32_t OpenModels DEFAULT(InvalidSlot), CloseModels DEFAULT(InvalidSlot); // Instance transforms when the shutter opens and closes, if one frame shows the whole shutter
};

// Coefficients per metre of world space where a grid is one. They scale with the grid's values.
struct VolumeTerm {
    uint32_t Grid DEFAULT(InvalidOffset); // A grid record, or one everywhere in the volume
    vec3 Extinction DEFAULT(), Scattering DEFAULT(), Emission DEFAULT();
    vec3 Phase DEFAULT(); // Scattering times the mean cosine of its angle
    Affine GridFromVoxel DEFAULT();
};

// What a listed fragment refracts. Without a weight it refracts nothing.
struct VolumeRefraction {
    uint32_t Pixel DEFAULT(), Instance DEFAULT();
    uint32_t Normal DEFAULT(); // Octahedral
    float Thickness DEFAULT();
    uvec2 WeightSlope DEFAULT(); // Halves. The part of the light behind that the color holds, and the GGX slope of the microfacets.
    uvec2 BackgroundIor DEFAULT(); // Halves. The light behind without volumes, and the index of refraction.
};

// What part of its bounds a volume fills.
enum class VolumeInterior : uint32_t {
    None, // All of them
    Even, // The inside of a closed mesh, with the same coefficients everywhere
    Varying, // The inside of a closed mesh
};

// One placement of a volume. The coefficients at a point are the sums of its terms.
// Voxel centers of the volume's lattice have integer coordinates.
struct VolumeDraw {
    uint32_t Instance DEFAULT(InvalidOffset);
    uint32_t FirstTerm DEFAULT(), TermCount DEFAULT();
    uint32_t DepthTerms DEFAULT(); // The number of terms with extinction, which come first
    Affine ObjectFromVoxel DEFAULT();
    AABB Bounds DEFAULT(); // The voxel coordinates where a filtered read can reach values
    // Inside a mesh the bounds start at zero, and VolumePrepare fits them to the box of the placement's pose in place of ObjectFromVoxel.
    VolumeInterior Interior DEFAULT(VolumeInterior::None);
    float Step DEFAULT(1); // Voxels between the samples of a ray
    // Light cells have 2^CellLog2 voxels per side.
    // They cover the voxels of CellGrid, or without a grid all of Bounds.
    // The mean extinction of CellCount cells comes first, and then the optical depth to each light.
    uint32_t CellGrid DEFAULT(InvalidOffset), CellLog2 DEFAULT(), FirstCell DEFAULT(), CellCount DEFAULT();
    // A grid that moves the voxels, with the largest magnitude of its values.
    uint32_t Velocity DEFAULT(InvalidOffset);
    Affine VelocityFromVoxel DEFAULT();
    mat3 VoxelFromVelocity DEFAULT(1);
    float Speed DEFAULT();
    // Gather cells hold sky light and scattered light. GatherCells cubes of GatherSide voxels per axis cover Bounds.
    uint32_t FirstGather DEFAULT();
    float GatherSide DEFAULT();
    uvec3 GatherCells DEFAULT();
};

// Computed per view and shutter pose. Empty pixel bounds for a placement that can't be drawn.
struct VolumeView {
    Affine VoxelFromWorld DEFAULT(), WorldFromVoxel DEFAULT(), ObjectFromVoxel DEFAULT();
    GpuArray<Affine, 2> VoxelFromWorldAt DEFAULT(); // When the shutter opens and closes, if one frame shows the whole shutter
    AABB Swept DEFAULT(); // The bounds with the reach of the velocity
    uvec4 Pixels DEFAULT(); // Minimum, then exclusive maximum
    uint32_t Valid DEFAULT();
};

// Light over all directions as its mean and its gradient along each axis.
struct VolumeLightField {
    vec3 Mean DEFAULT();
    GpuArray<vec3, 3> Gradient DEFAULT();
};
// Coefficients are means over the cell, with a shared exponent per color.
// Light that scatters forward counts as unscattered. The other scattering has the mean cosine Phase.
struct VolumeGather {
    uint32_t Draw DEFAULT();
    uint32_t Extinction DEFAULT(), Scattering DEFAULT(), Emission DEFAULT();
    float Phase DEFAULT();
    uint32_t Lit DEFAULT(); // The cell or one beside it scatters light
    VolumeLightField Field DEFAULT(); // Light from the sky, emission and scattering
    // Vectors of the solver
    VolumeLightField Residual DEFAULT(), Step DEFAULT(), StepImage DEFAULT(), Image DEFAULT();
};
// Light that a gather cell sends per metre, as its mean and its gradient along each axis.
struct VolumeSource {
    uint32_t Extinction DEFAULT();
    vec3 Mean DEFAULT();
    GpuArray<uint32_t, 3> Gradient DEFAULT(); // Ten bits per color, as a part of Scale
    float Scale DEFAULT();
};
// Products of the solver's vectors for each color, which are Image and StepImage, StepImage and itself, Image and itself, and Residual and Image.
// Each group of cells has an entry. The first entry has the parts of the last step and of the new one to take.
struct VolumeDots {
    GpuArray<vec3, 4> Products DEFAULT();
};
// The nearest surface along one of the VolumeGatherRays directions of a gather cell. VolumeFar without one.
struct VolumeGatherHit {
    float Distance DEFAULT();
    uint32_t Light DEFAULT(); // With a shared exponent
};
GPU_CONSTANT uint32_t VolumeGatherRays = 16u;
GPU_CONSTANT uint32_t VolumeGroup = 64u; // Threads of a group in passes over cells

// The tile buffer holds dispatch arguments and draw arguments, then the covered tiles, then one bit per draw for each tile.
GPU_CONSTANT uint32_t VolumeTileSize = 16u, VolumeTileDraw = 3u, VolumeTileHeader = 7u;
// Threadgroups of 8x8 pixels per tile
GPU_CONSTANT uint32_t VolumeTileGroups = 4u;

struct VolumeBricksPushConstants {
    Affine ObjectFromVoxel DEFAULT();
    VolumeBuffers Store DEFAULT();
    uint32_t Lattice DEFAULT(), Instance DEFAULT(), FirstGroup DEFAULT();
};

struct VolumePickPushConstants {
    ObjectSelectQuery Object DEFAULT();
    uvec2 Origin DEFAULT(), Extent DEFAULT();
    uint32_t OccludedByDepth DEFAULT();
};

struct VolumePushConstants {
    uint32_t Draw DEFAULT();
    uint32_t Frame DEFAULT(); // Number of the first ray for random values
    uint32_t Rays DEFAULT(1); // Per pixel, at different moments of the shutter
    uint32_t KeyLight DEFAULT(InvalidOffset); // Light with the workspace lights in place of the scene, of which this one casts shadows
    uint32_t OccludedByDepth DEFAULT();
    uint32_t Start DEFAULT(); // Begin the solver with the light that arrives from the scene's lights, emission and surfaces
    uint32_t DotGroups DEFAULT();
};
