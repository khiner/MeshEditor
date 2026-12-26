#pragma once

#include "gpu/Types.h"

// Separate fixed-function visibility from materials that can discard fragments.
enum class MeshletRoute : uint32_t {
    OpaqueCullBack = 0,
    Blend = 1,
    Transmission = 2,
    OpaqueCullFront = 3,
    OpaqueDoubleSided = 4,
    Coverage = 5,
    EditOverlay = 6,
    Wire = 7,
    Overlay = 8,
    Splat = 9,
    Count = 10,
};
constexpr uint32_t AllMeshletRoutes() { return (1u << uint32_t(MeshletRoute::Count)) - 1u; }
