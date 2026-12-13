#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

struct MeshStore;
struct MeshPipelines;
namespace mtl {
struct ComputeChain;
}

// Return loops in face winding order starting at and sorted by their lowest halfedge, excluding isolated faces.
// Pair vertices with outgoing boundary halfedges and call `then` after submission.
// Empty `edges` includes every boundary edge and a positive `max_sides` limits loop length.
void RecordBoundaryLoops(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, std::span<const uint32_t> edges, uint32_t max_sides, std::function<void(std::vector<std::vector<std::array<uint32_t, 2>>>)> then);
