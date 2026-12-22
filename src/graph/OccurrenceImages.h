#pragma once

#include "graph/Graph.h"
#include "metal/Mipmaps.h"

namespace graph {
// Store mipmapped texels from the top row, with a zero-filled channel view and an opaque display view.
struct ImageViews {
    mtl::Texture Texture, Sampled, Shown;
    mtl::MipChain Levels;
};
// Programs use Sampled and drawing views share texture ownership.
// A text filter sets Text and leaves Views empty.
struct OccurrenceImage {
    std::shared_ptr<ImageViews> Views;
    uint32_t Components{};
    std::optional<std::string> Text;
};
// Cache Bake and filter images by mesh and occurrence at the cook frame until the next epoch.
// Missing views indicate a completed evaluation without an image.
struct OccurrenceImages {
    std::map<std::pair<state::Entity, NodePath>, OccurrenceImage> Images;
    uint64_t Epoch{};
};
OccurrenceImages &CurrentImages(state::Registry &);
} // namespace graph
