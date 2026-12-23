#pragma once

#include "gpu/RenderTableRuns.h"

enum class LodCut : uint32_t {
    Error, // Draw the coarsest meshlets within the error threshold.
    Finest,
    FinestPosed, // Deformation moves the meshlets out of their nodes' bounds.
};

// Pair a work instance with a node of its mesh's traversal tree.
struct LodFrontierEntry {
    uint32_t Instance DEFAULT();
    uint32_t Node DEFAULT();
    uint32_t Nodes DEFAULT(), FirstMeshlet DEFAULT(); // The tree's first node and the position of meshlet zero in it
    LodCut Cut DEFAULT();
    RenderTableRuns Tables DEFAULT();
};
