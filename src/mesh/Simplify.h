#pragma once
#include "mesh/MeshTopology.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl
namespace state {
struct Registry;
} // namespace state

// Simplify below squared tolerance before increasing cost to reach `ratio` and, when nonzero, `triangles`.
// Return false for empty work and report changes to `done`.
// Call `next` from `decimate` once the record contains the result.
bool RecordSimplify(state::Registry &, mtl::ComputeChain &, uint32_t id, const GeometrySelection &, float tolerance, float ratio, uint32_t triangles, std::function<void(const MeshTopologyTask &, std::function<void()> next)> decimate, std::function<void(bool changed)> done);
// Execute each Decimate task through `run` and return whether any round changed the record.
bool SimplifyGeometry(state::Registry &, uint32_t id, const GeometrySelection &, float tolerance, float ratio, const std::function<void(const MeshTopologyTask &)> &run);
