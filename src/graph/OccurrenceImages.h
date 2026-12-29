#pragma once

#include "graph/OpNodes.h"
#include "metal/Mipmaps.h"
#include "project/store/Hash.h"

namespace graph {
// Store mipmapped texels from the top row, with a zero-filled channel view and an opaque display view.
struct ImageViews {
    mtl::Texture Texture, Sampled, Shown;
    mtl::MipChain Levels;
};
// Programs use Sampled and drawing views share texture ownership.
// A text output sets Text, and an op that passes its input image through sets Passed, without Views.
struct OccurrenceImage {
    std::shared_ptr<ImageViews> Views;
    uint32_t Components{};
    float FieldOfView{}; // ImageValue's
    std::optional<std::string> Text;
    ImageValue Passed{NoImage};
};
// One image per output socket. No outputs indicate a completed evaluation without an image.
struct OccurrenceOutputs {
    std::vector<OccurrenceImage> Images;
    std::optional<store::Hash128> Inputs; // A model op's outputs stay current while its inputs hash the same.
};
// Cache Bake and filter images by graph and occurrence at the cook frame.
// A mesh's last until the next epoch, and a material's until their inputs change: its shading reads them after a restore.
struct OccurrenceImages {
    std::map<std::pair<state::Entity, NodePath>, OccurrenceOutputs> Images;
    uint64_t Epoch{};
    // MaterialsRevision and frame at the last cook of the materials' images
    uint64_t Revision{~uint64_t{0}};
    double Frame{};
};
OccurrenceImages &CurrentImages(state::Registry &);
ImageValue ValueOf(const OccurrenceImage &);
// Null before the node's cook
const OccurrenceOutputs *HeldOutputs(const state::Registry &, state::Entity graph, const NodePath &);
const OccurrenceImage *HeldOutput(const state::Registry &, state::Entity graph, const NodePath &, uint32_t output);
// Cut `count` texels to `stride` floats each, or pad them with zeros.
template<typename Float> std::vector<Float> Restrided(std::vector<Float> texels, size_t count, size_t stride) {
    const size_t given = texels.size() / count;
    if (given == stride) return texels;
    std::vector<Float> made(count * stride);
    for (size_t t = 0u; t < count; ++t) std::copy_n(&texels[given * t], std::min(given, stride), &made[stride * t]);
    return made;
}
} // namespace graph
