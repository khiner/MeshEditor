#pragma once

#include "state/Slot.h"

struct VolumeStore;
struct FogVoxels;
struct MeshVolume;
struct VolumePasses;

using VolumeSchema = state::Schema<state::VolumeBase, state::VolumeCount, VolumeStore, FogVoxels, MeshVolume, VolumePasses>;
template<typename T>
    requires VolumeSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = VolumeSchema::Of<T>();
template<> inline constexpr bool state::Shown<FogVoxels> = true;
