#pragma once

#include "gpu/Types.h"
#include "state/Entity.h"

#include <optional>

namespace state {
struct Registry;
}

// Read a sparse vertex handle in local space after the current morph and armature poses have settled.
std::optional<vec3> PosedVertex(const state::Registry &, state::Entity object, uint32_t vertex);
