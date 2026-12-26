#pragma once

#include "numeric/Affine64.h"
#include "project/store/Hash.h"
#include "volume/Vdb.h"

#include <string>

// A mesh's named grid. VolumeStore holds its voxels.
struct VoxelGrid {
    std::string Name{};
    store::Hash128 Content{};
    numeric::Matrix4 Transform{numeric::Identity4}; // Applied after the stored grid's transform
    // The .vdb file that supplies the voxels. A Source node's file is in the project.
    std::string File{}, Grid{}; // An unnamed grid is selected by index among all grids in the file
    uint32_t Index{}; // Among grids with this name
    vdb::VectorType Vectors{}; // In place of the stored grid's if set
    bool operator==(const VoxelGrid &) const = default;
};
