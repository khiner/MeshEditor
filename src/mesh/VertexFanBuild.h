#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace mtl {
struct ComputeChain;
} // namespace mtl

struct MeshConnectivityJob;
namespace state {
struct Registry;
} // namespace state

// Require canonical corner and face ownership, finished sorted work and complete incidence for all writable vertices.
// Supply each job's record in `store_ids` and its sorted writable blocks in `vertex_blocks` for capture.
// Fresh jobs use dense vertices and corners without prior runs.
// Preserve other vertices and release replaced runs and unused capacity at submission, zeroing old runs for current-step records.
void EncodeVertexFans(state::Registry &, mtl::ComputeChain &, std::span<const MeshConnectivityJob>, std::span<const uint32_t> store_ids, std::span<const std::vector<uint32_t>> vertex_blocks, bool fresh = false);
