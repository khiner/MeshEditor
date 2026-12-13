#pragma once

#include "state/Entity.h"

#include <span>

namespace graph {
struct MaterialImport;
} // namespace graph

namespace usd {
struct Scene;

// Add audio components with document asset references for sound files.
void ImportAudio(state::Registry &, const Scene &, std::span<const state::Entity> objects, graph::MaterialImport &);
} // namespace usd
