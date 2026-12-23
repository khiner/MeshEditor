#pragma once

#include "mesh/MeshStore.h"

struct GpuBuffers;
namespace mtl {
struct ComputeChain;
} // namespace mtl

// Primitive membership, positions, topology and attributes are read from canonical GPU arenas.
// The destination names the store record, which an extras record reads as bone or joint faces.
// Publish all canonical sources together, with at most one per topology.
struct MeshletBuildSource {
    MeshStore::Record *Destination;
    uint32_t Topology, ElementCount; // Exact for supplied Elements, otherwise the canonical domain count before GPU filtering.
    ElementWork Elements{}; // Optional finished triangle, wire edge or isolated point membership.
    // A local fragment owns only its new meshlets, which join the owner's meshlet set, and their payloads.
    // Existing primitive/group records are borrowed until the caller adopts the fragment.
    MeshStore::Record *Owner{};
    uint32_t Primitive{InvalidOffset}, Group{InvalidOffset};
    uint32_t Near{InvalidOffset}; // Place the fragment's meshlets close to this one
};

void AppendRecordSources(std::vector<MeshletBuildSource> &, MeshStore &, uint32_t store_id);
// Membership and element work live in the chain's scratch, which each chunk of sources reserves once.
// Submit per chunk for meshlet counts within the scratch budget unless a single destination exceeds it.
// For ownerless builds also submit for gathered counts and publication of canonical element owners.
void BuildGpuMeshlets(state::Registry &, mtl::ComputeChain &, std::span<MeshletBuildSource>);
// Compute the count before seeding because it excludes elements of owned sources.
uint64_t MeshletBuildScratchWords(const MeshStore &, std::span<const MeshletBuildSource>);

MeshRecord BuildMeshRecord(const MeshStore &, uint32_t store_id);
void RefreshMeshBinding(state::Registry &, uint32_t store_id);
// Rebind meshes affected by restored records and record refreshes for the caller to submit.
// For sorted deferred meshes, defer position-only changes to the mesh refresh returned by DeferredRestore.
void ReconcileRestoredRecords(state::Registry &, mtl::ComputeChain &, std::span<const MeshStore::Change>, std::span<const state::Entity> deferred);
// Test whether refreshing mesh_entity covers restored positions in store_id.
bool RefreshesRestore(const state::Registry &, uint32_t store_id, state::Entity mesh_entity);
// Return changed vertex ranges and blocks for position-only restores or records retaining live render data.
MeshStore::Change DeferredRestore(const state::Registry &, const MeshStore::Change &, state::Entity mesh_entity);
// Returns a change to the positions alone of the record `mesh_entity` draws, for the caller to refresh.
MeshStore::Change ReconcileRestoredStore(state::Registry &, state::Entity mesh_entity);

// Create an empty primitive only when a local build first uses its source material.
// Existing routes and every untouched primitive stay in place.
uint32_t EnsureMeshletPrimitive(state::Registry &, MeshStore::Record &, uint32_t source_primitive, uint32_t topology);
