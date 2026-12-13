#pragma once
#include "numeric/vec4.h"
#include <array>
#include <vector>

using numeric::vec4;

// Set the fourth division count to zero for triangles.
// List corners, side interiors from each starting corner and then interior points with weights in sorted corner order.
struct PartitionTable {
    std::array<uint32_t, 4> Divisions;
    std::vector<vec4> Weights;
    std::vector<std::array<uint32_t, 3>> Triangles;
    uint32_t InteriorOffset() const { return Divisions[0] + Divisions[1] + Divisions[2] + Divisions[3]; }
};
// Sort triangle divisions descending and rotate quads to the shortest side, breaking ties by the following side.
PartitionTable Partition(std::array<uint32_t, 4> sorted);
