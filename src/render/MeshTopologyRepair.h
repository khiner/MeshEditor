#pragma once
#include "mesh/PageFootprint.h"
#include "state/Entity.h"
#include <span>
#include <vector>
struct MeshTopologyEdit;
struct FaceTriangles;
struct MeshletBuildSource;
namespace mtl {
struct ComputeChain;
} // namespace mtl

// Publish finest payloads, simplification dependencies and traversal bounds before retiring source identities.
// Submit the shared build once for host counts and records and leave remaining submissions to the chain owner.
// Include fresh builds for joint publication of element owners.
void RepairTopologyRender(state::Registry &, mtl::ComputeChain &, std::span<const std::pair<state::Entity, const MeshTopologyEdit *>>, std::span<MeshletBuildSource> fresh = {});
// Test whether changed triangles cover every finest cluster before the edit finishes.
bool RetiresEveryCluster(state::Registry &, const MeshTopologyEdit &);
// Accumulate successive in-place triangle edits pending render repair.
struct AccumulatedTriangleEdits {
    IndexMarks Clusters;
    uint32_t ClusterCount{};
    // Store eight mask words per block for removed and emitted triangle handles.
    std::vector<uint32_t> Removed, Emitted;
    // Per emitted triangle, inherit the owner from this cluster or use the face material for InvalidOffset.
    std::vector<uint32_t> Sources;
};
// Add changes before edit completion while original triangles retain render owners.
void AccumulateTriangleEdits(state::Registry &, AccumulatedTriangleEdits &, const MeshTopologyEdit &);
// Include finished work on live triangles with changed shading or tessellation.
void AccumulateChangedTriangles(state::Registry &, AccumulatedTriangleEdits &, uint32_t store_id, const BufferArena<uint32_t> &storage, ElementWork triangles);
// Repair the final state of each record in one shared build.
void RepairTopologyRender(state::Registry &, mtl::ComputeChain &, std::span<const std::pair<state::Entity, const AccumulatedTriangleEdits *>>);
// Batches finest-render repairs for changed shading or tessellation into one build and submission.
void RepairFaceRender(state::Registry &, mtl::ComputeChain &, std::span<const std::pair<state::Entity, FaceTriangles>>);
// A point or line record's affected vertices or edges, at their arena addresses before the edit erased any of them.
struct ElementMeshletRepair {
    uint32_t StoreId;
    uint32_t Topology;
    std::vector<uint32_t> Added, Removed; // Ascending handles of unowned elements that start drawing and of owned elements that stop drawing
};
// Reassign affected point vertices or line edges across clusters to cover all live elements.
void RepairElementMeshlets(state::Registry &, mtl::ComputeChain &, std::span<const ElementMeshletRepair>);
