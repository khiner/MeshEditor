#pragma once
#include "mesh/GeometrySelection.h"
#include "mesh/MeshClosure.h"
#include <functional>

enum class EditSharpnessOperation {
    SetAllFaces,
    SmoothAll,
    SmoothByAngle,
    SetSelectedFaces,
    SetSelectedEdges,
    SetVertexEdges,
};
struct SharpnessOperationTarget {
    uint32_t StoreId;
    SelectionSource Selection;
};
struct SharpnessOperationChange {
    FaceTriangles Triangles;
};
// Read selection masks on the host for selected edits and include every face for whole-mesh edits.
// Return triangle work in chain.Scratch for render publication after classification and normal updates.
std::optional<SharpnessOperationChange> ExecuteGeometrySharpness(state::Registry &, mtl::ComputeChain &, const SharpnessOperationTarget &, EditSharpnessOperation, bool value = false, float angle = 0.f);
// Pass changes to `then` after edit completion.
void RecordSharpness(state::Registry &, mtl::ComputeChain &, const SharpnessOperationTarget &, EditSharpnessOperation, bool value, float angle, std::function<void(std::optional<SharpnessOperationChange>)> then);
