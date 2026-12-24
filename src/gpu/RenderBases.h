#pragma once
#include "gpu/Types.h"

// Add a record-relative handle to its domain's base to index the domain's records.
struct RenderBases {
    uint32_t Meshlets DEFAULT(), Primitives DEFAULT(), Groups DEFAULT();
};
