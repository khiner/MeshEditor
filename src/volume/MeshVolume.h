#pragma once

#include "gpu/VolumeDraw.h"
#include "project/store/Hash.h"
#include "volume/VolumeSchema.h"

#include <map>
#include <optional>
#include <vector>

// What a volume shows with one material.
struct VolumeFill {
    store::Hash128 Inputs{};
    VolumeDraw Draw{}; // Without an instance, a first term or light cells
    std::vector<VolumeTerm> Terms{}; // Those with extinction come first
    // The inside of a mesh gets the lattice of its draws per placement. Until then the voxel space of the terms has the mesh's bounds from zero to one.
};
struct FillKey {
    uint32_t Material{}; // The material index of the instances
    float VoxelSize{}; // Of the object's FogVoxels
    auto operator<=>(const FillKey &) const = default;
};
// The volume of a mesh with grids, or the volume that materials put inside a closed mesh, on its mesh entity.
struct MeshVolume {
    std::map<FillKey, VolumeFill> Fills{};
    std::optional<AABB> Inside{}; // The bounds of a closed mesh around the fills
    VolumeFill Density{}; // The density alone with an extinction of one, for solid shading
    uint32_t Lattice{InvalidOffset}; // Of the grid whose boxes show in the viewport
    Affine ObjectFromVoxel{};

    bool Drawn() const { return !Density.Terms.empty(); }
};
