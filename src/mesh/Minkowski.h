#pragma once
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace state {
struct Registry;
}
enum class MinkowskiOperation : uint8_t { Sum,
                                          Difference };
struct MinkowskiTask {
    uint32_t First, Second;
    MinkowskiOperation Operation;
};
// Return a new record per pair of closed surfaces or parallel planar regions in the first operand's space.
// The second region's plane must contain the origin.
std::vector<std::optional<uint32_t>> MinkowskiRecords(state::Registry &, std::span<const MinkowskiTask>);
