#pragma once
#include "gpu/SelectedChainsJob.h"

#include <array>
#include <functional>
#include <optional>
#include <span>
#include <vector>

struct MeshStore;
struct MeshPipelines;
namespace mtl {
struct ComputeChain;
}

// A loop of vertices, each paired with the halfedge supplying the corner before it, or InvalidOffset for a new edge.
using CornerLoop = std::vector<std::array<uint32_t, 2>>;
std::vector<uint32_t> VerticesOf(const CornerLoop &);

struct SelectedChain {
    CornerLoop Pairs;
    bool Closed;
};
// Match Blender order by listing open chains from the lowest endpoint before closed chains from the lowest vertex toward its lower neighbor.
// Treat returns to a junction of more than two edges as open and omit the repeated vertex.
struct SelectedChains {
    std::vector<SelectedChain> Chains;
    std::vector<EdgeFacts> Edges;
    bool Junction{};
};
// With `boundary_only`, include only edges with at most one face side.
// Call `then` with the chains after submission.
void RecordSelectedEdgeChains(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, std::span<const uint32_t> edges, bool boundary_only, std::function<void(SelectedChains)> then);
// The facts of the sorted edges, counting only the listed faces.
std::vector<EdgeFacts> SelectedEdgeFacts(const MeshStore &, const MeshPipelines &, uint32_t id, std::span<const uint32_t> edges, std::span<const uint32_t> faces);
void RecordSelectedEdgeFacts(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, std::span<const uint32_t> edges, std::span<const uint32_t> faces, std::function<void(std::vector<EdgeFacts>)> then);
std::vector<ChainSummary> SummarizeLoops(const MeshStore &, const MeshPipelines &, uint32_t id, std::span<const CornerLoop> loops);
void RecordSummarizeLoops(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, std::span<const CornerLoop> loops, std::function<void(std::vector<ChainSummary>)> then);
// Pass the nearest vertex index to `then`, breaking ties by lowest index.
void RecordNearestInLoop(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, const CornerLoop &loop, vec3 point, std::function<void(uint32_t)> then);
// Return angles about the centroid in the plane of the farthest and opposite points or none for coincident or collinear points.
std::optional<std::vector<float>> PointCloudAngles(const MeshStore &, const MeshPipelines &, uint32_t id, std::span<const uint32_t> vertices);
