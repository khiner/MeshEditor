#pragma once
#include "render/LodNodeRefit.h"

// Returns the owner's seed groups and every group their proxies feed, transitively, in ascending order.
std::vector<uint32_t> ClusterGroupClosure(const RenderArenas &, const MeshStore::Record &owner, std::span<const uint32_t> seeds);
struct ClusterGroupSeeds {
    state::Entity Entity;
    std::vector<uint32_t> Groups;
};
// Marks the closure of each entity's seed groups stale on its render owner until the next repair.
// Assign infinite error to stale groups to force refinement to current geometry.
// Return each entity's stale group members, whose traversal nodes the caller refits.
std::vector<LodNodeChange> InvalidateClusterGroups(state::Registry &, std::span<const ClusterGroupSeeds>);
// Rebuild each stale group and its dependents across owners in one batch.
// Repartition retained members per primitive by level as in a full build.
// Rebuilt clusters reuse the handles of the coarse clusters they replace.
void RepairDirtyClusterGroups(state::Registry &, mtl::ComputeChain &, std::span<const state::Entity>);
