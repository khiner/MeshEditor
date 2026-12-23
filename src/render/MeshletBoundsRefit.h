#pragma once
#include "mesh/MeshStore.h"

template<typename T> struct BufferArena;
namespace mtl {
struct ComputeChain;
} // namespace mtl
namespace state {
struct Registry;
} // namespace state

struct MeshletBoundsRefitJob {
    const MeshStore::Record *Owner;
    const BufferArena<uint32_t> *Storage;
    ElementWork Meshlets;
};

// Records the refit of the finest meshlets affected by canonical vertex-position writes and the traversal nodes above them.
// The owners' spatial trees refit on the host once the chain submits.
void RefitCanonicalMeshletBounds(state::Registry &, mtl::ComputeChain &, std::span<const MeshletBoundsRefitJob>);
// Invalidate the coarse ancestors of moved finest clusters.
void StageDirtyPositionMeshlets(state::Registry &, mtl::ComputeChain &, std::span<const state::Entity>);
