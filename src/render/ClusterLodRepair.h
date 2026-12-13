#pragma once
#include "mesh/MeshStore.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl

// Returns the owner's seed groups and every group their proxies feed, transitively, in ascending order.
std::vector<uint32_t> ClusterGroupClosure(const RenderArenas &, const MeshStore::Record &owner, std::span<const uint32_t> seeds);
// Rewrites the member and proxy runs of every group of the owner a removed or added cluster names.
// Removed records still carry the group fields they were linked under.
void ReplaceGroupClusters(MeshStore &, MeshStore::Record &owner, std::span<const uint32_t> removed, std::span<const uint32_t> added);
struct ClusterGroupSeeds {
    state::Entity Entity;
    std::vector<uint32_t> Groups;
};
// Marks the closure of each entity's seed groups stale on its render owner until the next repair.
// Assign infinite error to stale groups to force refinement to current geometry.
// Return each entity's stale group members in ascending order for traversal leaf refits.
std::vector<std::vector<uint32_t>> InvalidateClusterGroups(state::Registry &, std::span<const ClusterGroupSeeds>);
// Rebuild each stale group and its dependents across owners in one batch.
// Repartition retained members per primitive by level as in a full build.
// Retire stale groups and their coarse clusters on the next chain submit after traversal refits.
void RepairDirtyClusterGroups(state::Registry &, mtl::ComputeChain &, std::span<const state::Entity>);
