#pragma once

#include "PhysicsTypes.h"
#include "gpu/Shared.h"

#include <span>

namespace rbp {
struct World;
} // namespace rbp

namespace physics {
// Bake scale into geometry before placement in the owner's rigid frame.
// Index mesh positions by vertex ordinal and triangles by ordinal triples.
rbp::Index BuildRbpShape(rbp::World &, const PhysicsShape &, std::span<const vec3> positions, std::span<const uint32_t> triangles, vec3 scale, rbp::Pose local);
} // namespace physics
