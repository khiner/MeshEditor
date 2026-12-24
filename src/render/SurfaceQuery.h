#pragma once
#include "mesh/MeshStore.h"

// Whether the record draws triangles, which ClosestSurfacePoint requires.
inline bool HasDrawnSurface(const MeshStore::Record &r) { return r.TriangleData.Count && (r.RenderTopologies & 1u) && !r.ExtrasFaces.Count; }

struct SurfacePoint {
    std::array<uint32_t, 3> Vertices{};
    vec3 Weights{0};
};
// The surface point nearest to `point`, on the lowest triangle handle among equal distances.
// Visits LOD traversal nodes and finest clusters nearest first.
SurfacePoint ClosestSurfacePoint(const MeshStore &, const MeshStore::Record &, vec3 point);
