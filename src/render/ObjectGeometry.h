#pragma once

#include "render/RenderSchema.h"
#include "state/Registry.h"

struct ObjectGeometry {
    state::Entity Entity;
};

// Derived from local authored visibility and the parent hierarchy. Workspace filters apply later.
struct Hidden {};
constexpr uint8_t InstanceStateHidden{1u << 2};

// Local animated value. Absent objects inherit visibility.
struct Visibility {
    uint32_t Visible{1};

    bool operator==(const Visibility &) const = default;
};

inline bool LocallyVisible(const state::Registry &r, state::Entity e) {
    const auto *value = r.try_get<const Visibility>(e);
    return !value || value->Visible;
}
