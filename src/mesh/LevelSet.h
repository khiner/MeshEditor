#pragma once
#include "mesh/MeshTopology.h"

#include <array>
#include <optional>
#include <vector>

struct MeshStore;

// List grid points before body centers offset half a step below them, with z varying fastest and x slowest.
struct Lattice {
    vec3 Origin, Spacing;
    std::array<int32_t, 3> Size;
    uint32_t Count() const;
    std::vector<vec3> Points() const;
};
// Require finite positive extents and edge length and a supported number of grid points on every axis.
std::optional<Lattice> LatticeOver(vec3 min, vec3 max, float edge_length);
// Extract the positive-inside Float field at the specified level into a new mesh.
// Require every lattice vertex in Points() order.
MeshTopologyTask LevelSetTask(const MeshStore &, uint32_t id, const Lattice &, uint32_t attribute, float level);
