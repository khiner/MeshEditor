#pragma once
#include "mesh/GeometrySelection.h"

#include <functional>
struct MeshStore;
struct MeshPipelines;
namespace mtl {
struct ComputeChain;
} // namespace mtl

// Pass `then` the selected faces to reverse for positive signed volume in each closed manifold component.
void RecordFaceFlips(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, const GeometrySelection &, std::function<void(std::vector<uint32_t>)> then);
