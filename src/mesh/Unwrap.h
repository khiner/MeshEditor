#pragma once
#include "mesh/MeshAttributes.h"
#include <cstdint>
#include <functional>
#include <vector>

namespace mtl {
struct ComputeChain;
}
struct MeshStore;
struct MeshPipelines;

// `angle` is the widest angle in radians between a face normal and its chart's, and `padding` the texels between charts in a texture 1024 texels per side.
// Call `then` with texture coordinates by halfedge handle, in which no two faces overlap.
void RecordUnwrap(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, float angle, uint32_t padding, std::function<void(std::vector<vec2>)> then);
