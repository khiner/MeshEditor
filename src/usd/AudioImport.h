#pragma once

#include "state/Entity.h"

#include <span>

namespace graph {
struct MaterialImport;
} // namespace graph

namespace usd {
struct Scene;

// Adds the scene's audio components to the objects of its nodes, with each sound file a document asset.
void ImportAudio(state::Registry &, const Scene &, std::span<const state::Entity> objects, graph::MaterialImport &);
} // namespace usd
