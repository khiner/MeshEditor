#pragma once

#include "mesh/PositionOperations.h"

struct MeshRetessellation {
    uint32_t StoreId;
    // Null selects every face.
    const BufferArena<uint32_t> *Work;
    ElementWork Faces;
    ElementWork ChangedVertices;
};

// Return changed triangles per input in chain.Scratch or no work for inputs without polygons to retessellate.
// Read counts after the next submission.
std::vector<ElementWork> EncodeRetessellation(state::Registry &, mtl::ComputeChain &, std::span<const MeshRetessellation>);
// List large faces with first-corner scratch offsets and triangle scratch requirements.
struct NewTriangles {
    uint32_t StoreId;
    std::vector<uvec2> Polygons{};
    uint32_t Corners{};
    uint64_t Words{};
};
// Require consecutive live handles from zero and initialized face loops.
NewTriangles PlanNewTriangles(const MeshStore &, uint32_t id);
void EncodeNewTriangles(state::Registry &, mtl::ComputeChain &, std::span<const NewTriangles>);
// Refresh tessellation, normals and bounds for all vertices and return changes as in EncodeRetessellation.
std::vector<ElementWork> EncodeRecordRefresh(state::Registry &, mtl::ComputeChain &, std::span<const uint32_t> ids);
struct PositionRefresh {
    uint32_t StoreId;
    const PositionOperationChange *Change;
};
// Batch tessellation, normal and bounds updates around moved vertices with host-marked neighborhoods.
// Return changes as in EncodeRetessellation.
std::vector<ElementWork> EncodePositionRefresh(state::Registry &, mtl::ComputeChain &, std::span<const PositionRefresh>);
std::optional<PositionOperationChange> ExecuteGeometryPositions(state::Registry &, const PositionOperationTarget &, PositionEditOp, float factor, uint32_t repeat = 1u, const PositionOperationOptions & = {});
