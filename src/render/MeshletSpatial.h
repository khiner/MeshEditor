#pragma once
#include "mesh/MeshStore.h"

struct Mesh;
namespace state {
struct Registry;
} // namespace state

// Build each owner's tree concurrently in one mesh traversal.
// Restrict replacement and small refits to changed finest meshlets and their ancestors and rebuild for larger refits.
void BuildMeshletSpatial(state::Registry &, std::span<MeshStore::Record *const>);
void ReplaceMeshletSpatial(state::Registry &, const MeshStore::Record &, std::span<const uint32_t> removed, std::span<const uint32_t> added);
void RefitMeshletSpatial(state::Registry &, const MeshStore::Record &, std::span<const uint32_t> changed);

struct SpatialSurfacePoint {
    std::array<uint32_t, 3> Vertices{};
    vec3 Weights{0};
};
SpatialSurfacePoint ClosestMeshletPoint(const RenderArenas &, const MeshStore::Record &, HandleValues<Vertex>, TriangleVertexView, vec3 point);
std::optional<double> MeshletEnclosedVolume(const RenderArenas &, const MeshStore::Record &, const Mesh &);
