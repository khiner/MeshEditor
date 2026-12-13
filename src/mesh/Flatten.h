#pragma once
#include "mesh/GeometrySelection.h"

#include "Range.h"

#include <functional>

struct Mesh;
struct MeshStore;
struct MeshPipelines;
namespace mtl {
struct ComputeChain;
}

// Pack vertex and face counts, vertex ranks and face offsets in Words.
// Each face stores its canonical handle, corner count and vertex ranks.
// Batch independent groups in dependency order.
struct FlattenPlan {
    std::vector<uint32_t> Vertices, Words, Groups;
    std::vector<Range> Batches;
};
// Plan a plane per edge-connected face group and vertex-connected group of remaining selected edges.
// Call `then` after dependent reads complete.
void RecordPlanFlatten(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, const GeometrySelection &, std::function<void(FlattenPlan)> then);
