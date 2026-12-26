#pragma once

#include "Field.h"
#include "volume/VolumeSchema.h"

// On objects. A material can fill a closed mesh with a volume that varies, which is evaluated per voxel.
struct FogVoxels {
    float Size{}; // In object space
    bool operator==(const FogVoxels &) const = default;
};
template<> inline constexpr field::SpecTable<FogVoxels> Specs<FogVoxels>{
    {&FogVoxels::Size, {.Min = 0, .Speed = .001f, .Unit = FieldUnit::Meters, .Widget = FieldWidget::Drag, .Label = "Fog voxel size", .Help = "Voxel size, in object space, of a material volume that varies inside the mesh. Zero puts 64 voxels along the longest side."}},
};
