#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace mtl {
struct ComputeChain;
}
namespace state {
struct Registry;
}

// Return outward triangles, one planar polygon oriented by its first three seeds or no faces for degenerate or abandoned sets.
// Pack scratch positions in first_point order followed by one lifted apex per set.
// Each round submits once.
std::vector<std::vector<std::vector<uint32_t>>> ConvexHulls(state::Registry &, mtl::ComputeChain &, uint32_t positions, std::span<const uint32_t> first_point);
