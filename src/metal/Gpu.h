#pragma once

#include "metal/MetalSchema.h"
#include "state/Resources.h"

namespace mtl {
// The process's device-lifetime resources: the context and its queue, the shader libraries, and the pipelines and programs compiled from them.
// Each is created on first use by any registry, and every registry of the process borrows it, so they share a queue and each pipeline compiles once.
struct Gpu : state::Resources {};
} // namespace mtl
