#pragma once

#include "gpu/MeshTopologyArenas.h"
#include "gpu/MeshTopologyJob.h"
#include "mesh/MeshStore.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl

// Use scanned counts at `job_word` and read output maps and allocation counts from chain scratch after submission.
// Reserve source handles through clone use and include complete replaced faces in the core.
// Use the same source clones for triangle starts and connectivity and match source_id to source handles.
enum class TopologyIdentityPolicy { Preserve,
                                    Fresh };

struct TopologyOutputHandles {
    TopologyOutputHandles(state::Registry &, mtl::ComputeChain &, uint32_t source_id, const MeshTopologyJob &, uint32_t job_word, MeshStore::TopologyCounts bounds, SlotOffset scratch, const MeshTopologyArenas &source, TopologyIdentityPolicy = TopologyIdentityPolicy::Preserve);
    void Finish(const mtl::ComputeChain &);
    // Write new vertex and face handles in compact ordinal order.
    void Assign(state::Registry &, mtl::ComputeChain &, std::array<ElementHandleRange, 2> inserted) const;

    Range Vertices, Faces; // Compact output ordinal -> handle, in the chain's scratch
    std::array<ElementWork, 2> New{}; // Compact output ordinals without a retained source identity
    std::array<uint32_t, 2> NewCounts{};
    std::array<ElementWork, 2> Retired{};
    std::array<uint32_t, 2> RetiredCounts{};
    std::array<ElementWork, 2> Replaced{}; // All source corners and their derived triangles
};
