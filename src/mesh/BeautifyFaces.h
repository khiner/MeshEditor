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
// Rotates the selected triangles' shared edges until each quad they form passes the Delaunay empty-circle test.
std::optional<MeshTopologyTask> BeautifyFaceTask(state::Registry &, const Mesh &, const GeometrySelection &);
// Pass the completed task to `then` after convergence or one round per edge.
void RecordBeautifyFaceTask(state::Registry &, mtl::ComputeChain &, const Mesh &, const GeometrySelection &, std::function<void(std::optional<MeshTopologyTask>)> then);
