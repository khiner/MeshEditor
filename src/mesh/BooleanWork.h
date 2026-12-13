#pragma once

#include "gpu/SlotOffset.h"

#include <span>
#include <vector>

struct MeshClosure;
struct MeshTopologyTask;
namespace mtl {
struct ComputeChain;
} // namespace mtl
namespace state {
struct Registry;
} // namespace state

// Boolean work in chain scratch, retained through topology counting and emission.
struct BooleanWork {
    SlotOffset Job;
    uint32_t Vertices, Intersections, Triangles; // The count entries of each kind, in that order
    uint32_t OutputVertices, OutputTriangles;
};
struct BooleanSources {
    const MeshTopologyTask &Task;
    const MeshClosure &First, &Second;
};
// Budget four words per job entry across 18 pass tables, two tables per collider and three tables per scan.
// Add a three-word record for each of the three scans.
constexpr uint32_t BooleanTableWords{4u * 18u + 2u * 2u * 4u + 3u * (3u + 3u * 4u)};
std::vector<BooleanWork> RecordBooleanWork(state::Registry &, mtl::ComputeChain &, std::span<const BooleanSources>);
