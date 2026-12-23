#pragma once
#include "mesh/MeshStore.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl

// Handles of a record's added and removed meshlets and those whose bounds or group changed.
struct LodNodeChange {
    uint32_t StoreId;
    std::vector<uint32_t> Meshlets;
};
// Refit every traversal node above the changed meshlets, or the whole tree of a record that outgrew it.
// The passes read which meshlets are live when they run, so retire meshlets before submitting.
void RefitLodNodes(state::Registry &, mtl::ComputeChain &, std::span<const LodNodeChange>);
