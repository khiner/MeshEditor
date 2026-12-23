#pragma once
#include "mesh/MeshStore.h"

struct MeshletOwnersJob;

struct MeshletPatchInput {
    // The ascending finest clusters the edit retires.
    std::span<const uint32_t> Clusters{};
    ElementWork Removed{};
    // Store emitted triangle handles as ascending ranges and inherited clusters in matching order.
    // A source of InvalidOffset takes the face's material route.
    std::span<const Range> Added{};
    std::span<const uint32_t> Sources{};
};

// Return affected finest clusters in ascending order for unassigned changes in a single storage arena.
std::vector<uint32_t> ChangedClusters(state::Registry &, const MeshStore::Record &, const BufferArena<uint32_t> &storage, ElementWork changed, ElementWork removed, ElementWork replaced_corners, bool stable_keys);

struct MeshletPatchPartition {
    uint32_t Group{InvalidOffset}, Primitive{InvalidOffset};
    uint32_t Near{InvalidOffset}; // The lowest cluster the partition replaces
    std::vector<uint32_t> Elements;
};

// The LOD groups of the finest clusters a triangle edit retires, and the partitions that keep triangles.
// Partitions come in ascending group then primitive order.
struct MeshletPatch {
    std::vector<uint32_t> Groups;
    std::vector<MeshletPatchPartition> Partitions;
};

// Source owners and cluster/group records must remain live throughout.
MeshletPatch PlanMeshletPatch(state::Registry &, MeshStore::Record &, const BufferArena<uint32_t> &storage, const MeshletPatchInput &);

// Transfer primitive-bound finest meshlets and canonical blocks to one owner and empty the fragments.
// Appends the owner writes of the adopted clusters to `owner_jobs`, which RecordMeshletOwners records.
// Returns each partition's adopted clusters.
std::vector<Range> AdoptMeshletFragments(state::Registry &, MeshStore::Record &, uint32_t topology, std::span<MeshStore::Record> fragments, std::span<const MeshletPatchPartition>, std::span<const uint32_t> blocks, std::vector<MeshletOwnersJob> &owner_jobs);
// Replace the retired clusters in the member runs of the patch's groups with the clusters added for each partition.
void ReplaceGroupClusters(MeshStore &, MeshStore::Record &, const MeshletPatch &, std::span<const uint32_t> retired, std::span<const Range> added);
