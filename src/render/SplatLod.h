#pragma once

#include "render/MeshletBuild.h"

// Coarser levels over a Gaussian cloud's finest clusters, which are in spatial order.
// A coarse splat is an original one, scaled up to stand for others.
ClusterLodBuild BuildSplatLod(const MeshStore &, const MeshStore::Record &, std::span<const LodPrimitive>);
