#pragma once
#include "gpu/LodNodeRefitJob.h"
#include "mesh/MeshStore.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl

struct MeshPipelines;

// Add sorted ranges of leaf nodes per tree. Ancestors shared by adjacent ranges are dispatched once.
struct LodNodeRefits {
    std::vector<std::vector<LodNodeRefitJob>> Levels;
    std::vector<uint32_t> *Written{};
    void Add(LodNodeRefitJob tree, uint32_t first, uint32_t last);
    void Encode(mtl::ComputeChain &, const MeshPipelines &) const;
};

// Handles of a record's added and removed meshlets and those whose bounds or group changed.
struct LodNodeChange {
    uint32_t StoreId;
    std::vector<uint32_t> Meshlets;
};
// Refit every traversal node above the changed meshlets, or the whole tree of a record that outgrew it.
// The passes read which meshlets are live when they run, so retire meshlets before submitting.
void RefitLodNodes(state::Registry &, mtl::ComputeChain &, std::span<const LodNodeChange>);
