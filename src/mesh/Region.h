#pragma once
#include "gpu/Region.h"
#include "mesh/MeshData.h"
#include "numeric/VectorMath.h"
#include <functional>
#include <optional>

namespace mtl {
struct ComputeChain;
}
namespace state {
struct Registry;
}
struct Mesh;

// A plane with the right-handed basis of its coordinates.
struct RegionPlane {
    vec3 Point, Normal, U, V;
    vec3 Lift(vec2 p) const { return Point + U * p.x + V * p.y; }
};
// Require a nonzero plane normal.
RegionPlane PlaneAt(vec3 point, vec3 normal);
std::optional<RegionPlane> FacePlane(state::Registry &, const Mesh &);

// Use face loop edges or, for Silhouette, edges facing the plane normal whose opposites face away.
struct RegionOperand {
    uint32_t Record;
    mat3 Rotation{1.f};
    vec3 Translation{};
    bool Silhouette{};
};
struct RegionTask {
    RegionPlane Plane;
    std::vector<RegionOperand> Operands;
    RegionFill Fill;
};
// Return loops in plane coordinates with filled area to the left or none for off-plane face edges.
std::vector<std::optional<std::vector<std::vector<vec2>>>> RegionLoops(state::Registry &, std::span<const RegionTask>);
// Batch pending projections in RegionLoops and call `then` with the new record or none for an empty projection.
void RecordProjection(state::Registry &, mtl::ComputeChain &, uint32_t record, const RegionPlane &, std::function<void(std::optional<uint32_t>)> then);
// Drop consecutive points within tie tolerance and omit loops with fewer than three remaining points.
MeshData RegionData(const RegionPlane &, std::span<const std::vector<vec2>> loops);
