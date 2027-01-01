#pragma once

#include "mesh/CornerClassBatch.h"
#include "mesh/MeshStore.h"

// Weld merges vertices matching in every vertex channel.
// Corner and Face channels follow Data's face loop order and use absent values on wires.
struct MeshSource {
    MeshData Data;
    MeshAttributes Attrs{};
    MeshPrimitives Primitives{};
    std::optional<ArmatureDeformData> Deform{};
    std::optional<MorphTargetData> Morph{};
    std::vector<VoxelGrid> Grids{};
    bool Weld{false};
    bool KeepLooseVertices{true}; // Retain unreferenced vertices during welding
    bool FlatShaded{false};
};

// Store tangent deltas outside the arena in target-major order after welding.
// Index authored normals by polygon corner and existing custom normals by halfedge.
struct CreatedMesh {
    uint32_t StoreId;
    std::vector<vec3> MorphTangentDeltas{};
    std::vector<vec3> AuthoredCornerNormals{};
    std::vector<vec2> HeldCornerNormals{};
};

// Move the values that a record stores on corners there. CreateMeshes also does it, on the calling thread.
void PlaceOnCorners(MeshSource &);
// Create records in source order and preserve explicit sharpness or derive sharpness and custom offsets from authored normals.
std::vector<CreatedMesh> CreateMeshes(state::Registry &, std::span<MeshSource>);
CreatedMesh CreateMesh(state::Registry &, MeshSource);

// Reuse dense source records only when the ordered face loops match.
struct SourceRefresh {
    bool Moved, RenderChanged, BoundsOnly{}, PointsOnly{};
};
std::optional<SourceRefresh> RefreshMeshSource(state::Registry &, uint32_t id, MeshSource &);

struct NewMeshShading {
    std::vector<uint32_t> Ids;
    CornerClassBatch Classes;
};
std::optional<NewMeshShading> EncodeNewMeshShading(state::Registry &, mtl::ComputeChain &);
// Submit classification counts first and read selection summaries after the next submission.
void DeriveNewMeshShading(state::Registry &, mtl::ComputeChain &, NewMeshShading &);
void ShadeNewMeshes(state::Registry &);
uint32_t CreateShadedMesh(state::Registry &, MeshSource);

// Use explicit offsets when available or encode deviations from derived base normals.
void ApplyCornerNormals(MeshStore &, const Mesh &, std::span<const vec3> authored, std::span<const vec2> held);

// Require derived base normals and preserve shading for normal deltas or full-weight poses that change corner normals.
void UpdateMorphShadingAuthored(MeshStore &, const Mesh &, std::span<const CornerNormalSources> poses);
