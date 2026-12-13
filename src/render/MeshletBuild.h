#pragma once

#include "mesh/MeshStore.h"
#include "render/ClusterLod.h"

static_assert(MaxWeldUvSets == MeshStore::MaxUvSets);

// Borrows stable arena spans until the batch commits.
struct MeshletBuildInputs {
    TriangleVertexView Indices;
    std::span<const Vertex> Vertices;
    std::span<const uint32_t> VertexTable;
    Range DenseVertices{};
    CornerNormalView Normals;
    // The corner attributes the render-vertex weld keys on, shared with the cluster LOD build.
    CornerWeldSource Weld;
    bool FaceTopology{};
};

MeshletBuildInputs CaptureMeshletInputs(const Mesh &, const MeshStore &, TriangleCorners);
// A face-less mesh, and one whose clusters fit a single partition, returns an empty build.
ClusterLodBuild BuildMeshletClusterLod(const MeshStore &, const MeshStore::Record &, const MeshletBuildInputs &, std::span<const uint32_t> primitive_triangle_counts = {});
// Places each owner's finished DAG, retaining finest identities and allocating only new coarse records.
void CommitClusterLods(state::Registry &, std::span<MeshStore::Record *const>, std::span<const ClusterLodBuild>);

// Publish coarse clusters and groups with member and proxy ranges and proxy IDs directly in unified memory.
// Callers fill member IDs in their established order and retain the returned coarse cluster run.
RenderRun PublishClusterLodStorage(MeshStore &, MeshStore::Record &owner, const ClusterLodBuild &, std::span<const uint32_t> primitive_ids, RenderRun &groups);
