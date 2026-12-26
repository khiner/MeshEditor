#pragma once

#include "gpu/VolumeEdit.h"
#include "volume/VolumeConvert.h"
#include "volume/VolumeStore.h"

// Edit the grids of volumes on the GPU.
// Each edit runs over several submissions of the chain and then passes its result on, or nothing if it needs too much memory.
// A result has the name, type and precision of the first grid unless noted.
// The results of staggered vectors lie at the centers of the voxels, except where an edit keeps the components at their faces.

// Average the values around each new voxel, or take the nearest value of integers and booleans. A size of zero picks one.
void RecordResample(state::Registry &, mtl::ComputeChain &, const VoxelGrid &, float voxel_size, TakeGrid);
// Average numbers with a Gaussian that ends at `radius` in metres.
void RecordSmooth(state::Registry &, mtl::ComputeChain &, const VoxelGrid &, float radius, TakeGrid);
// Give the voxels outside a box, or inside it, the background value.
void RecordClip(state::Registry &, mtl::ComputeChain &, const VoxelGrid &, vec3 min, vec3 max, bool invert, TakeGrid);
// Give the voxels within `tolerance` of the background value that value.
void RecordDeactivate(state::Registry &, mtl::ComputeChain &, const VoxelGrid &, float tolerance, TakeGrid);
// Make the voxels within `count` voxels of an active one along every axis active, with the values they have.
void RecordActivate(state::Registry &, mtl::ComputeChain &, const VoxelGrid &, uint32_t count, TakeGrid);
// Move the surface of a level set outward.
void RecordOffset(state::Registry &, mtl::ComputeChain &, const VoxelGrid &, float distance, TakeGrid);
// Combine the numbers of two grids at the voxels of the first. A union, intersection or difference needs level sets.
void RecordCombine(state::Registry &, mtl::ComputeChain &, VolumeCombine, const VoxelGrid &, const VoxelGrid &other, TakeGrid);
// Differentiate by central differences in object space. The derivative of a staggered component along its axis uses the faces of the voxel.
void RecordDerivative(state::Registry &, mtl::ComputeChain &, VolumeDerivative, const VoxelGrid &, std::string_view name, TakeGrid);
// Move the values, or the surface of a level set, along a velocity in metres per second.
void RecordAdvect(state::Registry &, mtl::ComputeChain &, const VoxelGrid &, const VoxelGrid &velocity, float seconds, uint32_t steps, TakeGrid);

// Write the grids as WriteGrids does, after averaging staggered vectors that turn at the centers of their voxels.
std::optional<std::vector<std::byte>> WriteVolume(state::Registry &, std::vector<VoxelGrid>);

// Write a grid's value at the position of each element of a mesh, given by a Vec3 attribute, to an attribute of the grid's type on the same domain.
void RecordSampleElements(state::Registry &, mtl::ComputeChain &, uint32_t mesh, const VoxelGrid &, uint32_t positions, uint32_t output);

// The voxels of a new grid.
struct EditVoxels {
    vdb::Topology Topology;
    numeric::Matrix4 Transform, Placed; // As in vdb::GridHeader and VoxelGrid
    bool Every{}; // The inactive voxels have values too
    bool ByValue{}; // The voxels with another value than the background are active, in place of those that Topology lists
};
// Return the voxels of the grids that share the first one's lattice, or nothing if there are too many.
// Give bricks in place of tiles if the new values vary in space, and no VoxelGrid transform if they are vectors in object space.
std::optional<EditVoxels> VoxelsOf(const VolumeStore &, std::span<const VoxelGrid *const>, bool varies, bool vectors);
// Return the voxels with centers in a box, with bricks in place of tiles if the new values vary in space, or nothing if there are too many.
std::optional<EditVoxels> BoxVoxels(vec3 min, vec3 max, float voxel_size, bool varies);
// Evaluate an edit at the voxels and store its values. The values of a level set stay within its band.
// The constants lack what the voxels and the new grid give, and the header lacks its transform.
void RecordEdit(state::Registry &, mtl::ComputeChain &, VoxelEditPushConstants, EditVoxels, vdb::GridHeader, TakeGrid);
