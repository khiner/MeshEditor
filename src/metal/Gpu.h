#pragma once

#include "metal/MetalSchema.h"
#include "state/Resources.h"

namespace mtl {
// Share device resources across registries for one process-wide queue and one compilation per pipeline on first use.
struct Gpu : state::Resources {};
} // namespace mtl
