#pragma once

#include "gpu/RenderTableRuns.h"

// Pair a work instance and its table ranges with a span-tree node at its arena address.
struct LodFrontierEntry {
    uint32_t Instance DEFAULT();
    uint32_t NodeAddress DEFAULT();
    uint32_t NodeTable DEFAULT();
    RenderTableRuns Tables DEFAULT();
};
