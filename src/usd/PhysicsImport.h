#pragma once

#include "state/Entity.h"

#include <span>
#include <vector>

namespace usd {
struct Scene;

// Return frame objects created under each joint's bodies.
// Supply mesh entities in scene order.
std::vector<state::Entity> ImportPhysics(state::Registry &, const Scene &, std::span<const state::Entity> objects, std::span<const state::Entity> meshes, std::vector<state::Entity> &filters);
} // namespace usd
