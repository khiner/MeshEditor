#pragma once

#include "gpu/SurfaceInputs.h"
#include "materialx/Library.h"

namespace mx {
// Indexed by SurfaceModel in both the build tool and the inspector.
inline constexpr std::array<std::string_view, 3> SurfaceShaders{"gltf_pbr", "open_pbr_surface", "UsdPreviewSurface"};

struct SurfaceSocket {
    std::string_view Id;
    mx::Type Type;
    std::array<std::string_view, SurfaceShaders.size()> Names;
};
inline constexpr Type SurfaceTypeFloat = Type::Float, SurfaceTypeNormal3 = Type::Vector3, SurfaceTypeColor3 = Type::Color3;
inline constexpr SurfaceSocket SurfaceInputs[]{
#define SURFACE_INPUT(id, shape, gltf, open, usd, ...) {#id, SurfaceType##shape, {gltf, open, usd}},
    SURFACE_INPUTS(SURFACE_INPUT)
#undef SURFACE_INPUT
};
} // namespace mx
