#pragma once

#include "metal/Command.h"
#include "render/RenderTargets.h"

struct Viewport;
namespace mtl {
struct PassChain;
} // namespace mtl

// What a frame reads from the splat layers beside their colors.
struct SplatLayerUse {
    bool Distances{}; // For fog, overlays and motion vectors
    bool Split{}; // Transparent surfaces lie between a front and a back layer.
    bool Transmission{}; // Some of them transmit
    bool Ids{}; // For motion vectors
    bool Holdouts{};
    bool Occluded{true}; // Opaque surfaces hide the splats behind them.
};

// Project the splats of the scene cull and sort them from near to far.
void ListSplats(state::Registry &, mtl::PassChain &, const Viewport &, std::span<const uint8_t> instance_states, uint32_t view_offset, uint32_t pyramid);
// Blend the listed splats into layers.
void DrawSplats(state::Registry &, mtl::PassChain &, Viewport &, uint32_t view_offset, SplatLayerUse);
// Convert linear colors, and add the front layer to its mean with this weight if it has one.
void ResolveSplats(state::Registry &, mtl::PassChain &, RenderTargets::SplatResourcesT &, std::optional<float> weight);
// Weigh the scene color of one of several averaged frames by the part that this layer leaves visible.
void WeighScene(state::Registry &, mtl::PassChain &, const Viewport &, uint32_t view_offset, const mtl::Texture &layer, bool tone_map);
// Remove the weights from the average.
void UnweighScene(state::Registry &, mtl::PassChain &, const Viewport &);
// Blend a layer over the scene color of an open pass, whose colors lack this exposure.
void BlendSplats(state::Registry &, mtl::RenderEncoder, const RenderTargets::SplatResourcesT &, const mtl::Texture &layer, float exposure, bool tone_map);
// Write the depth of opaque enough splats to visibility depth, and their visibility IDs for motion vectors.
void CoverSplats(state::Registry &, mtl::PassChain &, const Viewport &, uint32_t view_offset, bool ids);
// Draw the depth and object ID of selected splats into the open silhouette pass.
void OutlineSplats(state::Registry &, mtl::RenderEncoder);
