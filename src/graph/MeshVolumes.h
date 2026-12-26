#pragma once

#include "mesh/MeshStore.h"
#include "volume/MeshVolume.h"

#include <span>
#include <vector>

namespace state {
struct Registry;
} // namespace state

namespace graph {
// Make the zero surfaces of level sets the elements of their volumes, for records with voxels in the volume store.
// A record that already has elements is replaced. Return whether each record changed.
std::vector<bool> DrawLevelSets(state::Registry &, std::span<uint32_t *const> records);
// What an instance shows of a volume, or of a mesh that one of its materials fills.
std::optional<FillKey> FillKeyOf(const state::Registry &, const MeshStore::Record &, uint32_t slot);
// Release the voxels used least recently when all exceed the budget, such as those of other frames and of undone edits.
void TrimVoxels(state::Registry &);
// Evaluate the volumes of changed materials at a timeline frame.
void SettleMaterialVolumes(state::Registry &, double frame);
// Update what the volume of each mesh shows with each material of its instances.
// Look for closed meshes that a material fills when materials or their bindings changed.
void SyncMeshVolumes(state::Registry &, double frame, bool bindings_changed);
} // namespace graph
