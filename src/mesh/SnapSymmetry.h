#pragma once
#include "mesh/GeometrySelection.h"

#include <functional>

struct MeshStore;
struct SymmetrySnapVertex {
    uint32_t Vertex, Partner;
};
struct MeshPipelines;
namespace mtl {
struct ComputeChain;
}
// Pass `then` the nearest disjoint mirror pairs within threshold in handle order, including unselected partners.
void RecordPlanSymmetrySnap(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, const GeometrySelection &, uint32_t axis, float threshold, bool center, std::function<void(std::vector<SymmetrySnapVertex>)> then);
