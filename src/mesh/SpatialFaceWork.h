#pragma once

#include "gpu/SpatialFaceQueryJob.h"

struct MeshTopologyTask;
namespace mtl {
struct ComputeChain;
} // namespace mtl
namespace state {
struct Registry;
} // namespace state

// Evaluate exact face predicates on canonical GPU data independently of render caches.
struct SpatialFaceWork {
    SpatialFaceWork(state::Registry &, mtl::ComputeChain &, const MeshTopologyTask &);
    // Sort affected faces after exact testing and batch matching passes across lanes.
    void RecordFaces(state::Registry &, mtl::ComputeChain &);

    ElementWork Faces;
    uint32_t Count{};
    uint32_t CandidateCount{}, CandidateBlocks{}, VisitedNodes{};

private:
    SpatialFaceQueryJob Job{};
};
