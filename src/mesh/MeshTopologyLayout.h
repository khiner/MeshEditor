#pragma once

#include "gpu/MeshTopologyJob.h"
#include "mesh/MeshStore.h"
#include "mesh/MeshTopology.h"

// Share allocation-free bounds with limit checks that may exceed available memory.
MeshStore::TopologyCounts TopologyOutputBounds(const MeshTopologyTask &, MeshStore::TopologyCounts source);
uint32_t LayoutTopologyScratch(MeshTopologyJob &, MeshStore::TopologyCounts source, MeshStore::TopologyCounts bounds, uint32_t base);
// Budget table words for distance-merge cells or joined output lines.
uint32_t TopologyTableWords(MeshTopologyOp, MeshStore::TopologyCounts source);
