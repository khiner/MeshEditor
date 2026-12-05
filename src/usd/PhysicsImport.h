#pragma once

#include "state/Entity.h"

#include <span>
#include <vector>

namespace usd {
struct Scene;

// Adds the scene's physics components to the objects of its nodes, with a frame object of each joint below each of its bodies' objects, and returns the frame objects it adds.
// `meshes` holds the mesh entity of each of the scene's meshes.
std::vector<state::Entity> ImportPhysics(state::Registry &, const Scene &, std::span<const state::Entity> objects, std::span<const state::Entity> meshes);
} // namespace usd
