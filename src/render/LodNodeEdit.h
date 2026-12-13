#pragma once
#include "gpu/LodNodeRefitPushConstants.h"
#include "mesh/MeshStore.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl
namespace state {
struct Registry;
} // namespace state

// Clusters [First, First + Count) that join the owner under one primitive.
// A finest run also joins the primitive's pinned finest node.
struct LodClusterRun {
    uint32_t First{}, Count{}, Primitive{};
    bool Finest{};
};

struct LodNodeRefit {
    std::vector<std::pair<uint32_t, LodNodeRefitJob>> Nodes{};
};

// Update removed and added cluster memberships and return ancestor refits for RecordLodNodeRefits.
// Require added clusters to belong to the owner and specify destination leaves even with GPU records pending.
// Retain removed clusters and reverse links until this returns.
// Preserve touched memberships, coarse geometry and group errors.
[[nodiscard]] LodNodeRefit EditLodNodes(state::Registry &, MeshStore::Record &, std::span<const uint32_t> removed, std::span<const LodClusterRun> added, std::span<const uint32_t> touched);
// Refit deepest levels first in one dispatch per depth across owners.
void RecordLodNodeRefits(state::Registry &, mtl::ComputeChain &, std::span<const LodNodeRefit>);
