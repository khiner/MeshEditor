#pragma once
#include "gpu/MeshletOwnersJob.h"
#include "mesh/MeshStore.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl
namespace state {
struct Registry;
} // namespace state

// Publish finest clusters by topology as ranges of owner meshlet handles.
// Supply local element blocks within the owner range.
void PrepareMeshletOwners(state::Registry &, MeshStore::Record &owner, uint32_t topology, std::span<const Range> clusters, std::span<const uint32_t> blocks, std::vector<MeshletOwnersJob> &);
// Records the owner writes of every job in one dispatch, with one threadgroup per cluster.
void RecordMeshletOwners(state::Registry &, mtl::ComputeChain &, std::span<const MeshletOwnersJob>);

// Clear element-owner entries for these clusters and release empty owner ranges.
// Retired lists the handles of erased elements the clusters name, whose blocks may have left the record's table.
// The clusters' records and payloads stay allocated until retirement returns.
// Retire before publishing replacement owners.
void RetireMeshletOwners(state::Registry &, MeshStore::Record &owner, std::span<const uint32_t> clusters, std::span<const uint32_t> retired);
