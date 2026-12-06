#pragma once

#include "gpu/TextureInfo.h"
#include "ops/Compile.h"

#include <numbers>
#include <tuple>

namespace ops {
inline constexpr float DegreesPerRadian = 180.f / std::numbers::pi_v<float>;
struct UvTransform {
    vec2 Offset, Scale;
    float Rotation;
    bool operator==(const UvTransform &) const = default;
};
// The transform of texture coordinate rows (c sx, -s sy, s sy + ox, s sx, c sy, 1 - c sy - oy) for a rotation's cosine c and sine s, or none for a shear or a zero scale.
std::optional<UvTransform> UvTransformOf(const std::array<float, 6> &rows);

// The MaterialX address mode of a wrap.
std::string_view AddressMode(TextureWrap);
// The magnification, minification and mip filters that MaterialX's image reads with for its filtertype: nearest within and across mip levels for closest, and linear otherwise.
std::tuple<TextureFilter, TextureFilter, MipFilter> FiltertypeFilters(std::string_view filtertype);
// The name of each filter in an image's filter extension inputs, by TextureFilter and by MipFilter.
inline constexpr std::array<std::string_view, 2> TextureFilterNames{"nearest", "linear"};
inline constexpr std::array<std::string_view, 3> MipFilterNames{"none", "nearest", "linear"};
// A graph whose one output is the sample a material record takes of the image in slot 0 of the image table, with the address modes of the texture's wraps.
// It samples at the texture's coordinate set under its texture transform, and outputs the image as `type`, or the channel `channel` of its texels as a float.
// The transform samples its offset, scale and rotation literals at the nodes returned in transform_nodes.
// The map's nodes are left out for an identity transform unless `keyed` holds, which a transform whose values vary over time takes.
Graph TextureGraph(const mx::Library &, const TextureInfo &, mx::Type type, std::optional<uint32_t> channel, bool keyed, std::array<uint32_t, 3> *transform_nodes = nullptr);
} // namespace ops
