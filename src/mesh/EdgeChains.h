#pragma once
#include "mesh/GeometrySelection.h"

#include "Range.h"
#include "gpu/VertexPositionEditPushConstants.h"

#include <functional>

struct Mesh;
class LocalMesh;
struct MeshStore;
struct MeshPipelines;
namespace mtl {
struct ComputeChain;
}

// Outputs are unique canonical handles and Inputs index Outputs.
struct EdgeChainPlan {
    std::vector<uint32_t> Inputs, Outputs, Phases;
    std::vector<EdgeChain> Chains;
    std::vector<Range> Batches; // Ordered nonconflicting paths
};
// Pass selected chains of at least three vertices to `then` after submission.
void RecordPlanSelectedEdgeChains(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, const GeometrySelection &, bool relax, std::function<void(EdgeChainPlan)> then);

// Read the neighborhood of every vertex and pack knot and point counts, indices and point surface membership in Phases.
EdgeChainPlan PlanCurveBetweenSelected(const LocalMesh &, const GeometrySelection &, const GeometrySelection &excluded, bool extend);

// Pass selected surface boundaries followed by isolated wire chains to `then` after submission.
void RecordPlanCircularize(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, const GeometrySelection &, const GeometrySelection &excluded, std::function<void(EdgeChainPlan)> then);
