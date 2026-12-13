#pragma once
#include "mesh/MeshTopology.h"

#include <functional>

struct Mesh;
namespace state {
struct Registry;
}
namespace mtl {
struct ComputeChain;
}
// Return one alternating reduction of the selected vertices or none if unchanged.
std::optional<MeshTopologyTask> UnsubdivideTask(state::Registry &, const Mesh &, const GeometrySelection &);
void RecordUnsubdivideTask(state::Registry &, mtl::ComputeChain &, const Mesh &, const GeometrySelection &, std::function<void(std::optional<MeshTopologyTask>)> then);
