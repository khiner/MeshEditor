#pragma once

#include "render/RenderSchema.h"
#include "state/Entity.h"

struct ObjectGeometry {
    state::Entity Entity;
};

// Presence denotes hidden objects.
// Set the hidden bit before draw, pick and overlay passes skip hidden instances.
struct Hidden {};
constexpr uint8_t InstanceStateHidden{1u << 2};

// Hidden follows this flag and the flags of every ancestor.
struct Visibility {
    uint32_t Visible{1};

    bool operator==(const Visibility &) const = default;
};
