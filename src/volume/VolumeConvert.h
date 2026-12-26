#pragma once

#include "gpu/Transform.h"
#include "mesh/MeshData.h"
#include "volume/Vdb.h"
#include "volume/VoxelGrid.h"

#include <functional>
#include <optional>

struct Mesh;
struct PointView;
namespace mtl {
struct ComputeChain;
}
namespace state {
struct Registry;
}

// Convert between volumes and other geometry on the GPU.
// Each conversion runs over several submissions of the chain and then passes its result on, or nothing if it needs too much memory.

inline constexpr float AutoVoxelCount = 64.f; // Along the longest side, for a voxel size of zero
inline float VoxelSizeOf(float size, vec3 extent) { return size > 0.f ? size : std::max({extent.x, extent.y, extent.z}) / AutoVoxelCount; }
inline constexpr float LevelSetBand = 3.f; // Half the width in voxels, as OpenVDB's tools use

// Voxels per side of every new grid are at multiples of the voxel size, so that grids with equal voxel sizes line up.
numeric::Matrix4 VoxelTransform(float voxel_size);

struct VoxelizeOptions {
    bool LevelSet;
    float VoxelSize, Density, Falloff;
    float Band{LevelSetBand}, Offset{}; // Of a level set, in voxels, and the distance that its surface moves outward
    std::string Name{LevelSet ? "surface" : "density"};
};
using TakeGrid = std::function<void(std::optional<VoxelGrid>)>;
// Run `next` with the result of a conversion or an edit and `then`, or pass nothing on if there is none.
auto Continue(TakeGrid then, auto next) {
    return [then = std::move(then), next = std::move(next)](auto made, auto...) mutable {
        if (made) next(std::move(*made), std::move(then));
        else then({});
    };
}
// Fill a closed mesh. A voxel is inside if the surface winds around it.
void RecordMeshToVolume(state::Registry &, mtl::ComputeChain &, const Mesh &, VoxelizeOptions, TakeGrid);
// Fill a closed surface of quads that doesn't overlap itself.
void RecordSurfaceToVolume(state::Registry &, mtl::ComputeChain &, const MeshData &, VoxelizeOptions, TakeGrid);
// Fill the surface of a level set.
void RecordMeasure(state::Registry &, mtl::ComputeChain &, const VoxelGrid &, VoxelizeOptions, TakeGrid);
// Fill the union of the points' spheres.
void RecordPointsToVolume(state::Registry &, mtl::ComputeChain &, const Mesh &, PointView, VoxelizeOptions, TakeGrid);

// Values above the threshold are inside a volume, and values below zero inside a level set.
// Make one quad per pair of adjacent voxels on different sides. The surface is closed and manifold.
void RecordVolumeToMesh(state::Registry &, mtl::ComputeChain &, const VoxelGrid &, float threshold, std::function<void(std::optional<MeshData>)>);

struct ScatterOptions {
    float Density, Spacing; // Points per cubic unit and unit of the grid's value, or a lattice of points if the spacing is not zero
    float Threshold;
    uint32_t Seed;
};
void RecordVolumeToPoints(state::Registry &, mtl::ComputeChain &, const VoxelGrid &, ScatterOptions, std::function<void(std::optional<std::vector<vec3>>)>);
