#pragma once

#include "gpu/Types.h"

// Groups is InvalidOffset for a record without groups.
struct RenderTableRuns {
    uint32_t Meshlets DEFAULT(), Primitives DEFAULT(), Groups DEFAULT();
};
