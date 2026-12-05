#pragma once

#include "gpu/TextureInfo.h"
#include "ops/Compile.h"

namespace ops {
// The MaterialX address mode of a wrap.
std::string_view AddressMode(TextureWrap);
// A graph whose one output is the sample a material record takes of the image in slot 0 of the image table, with the address modes of the texture's wraps.
// It samples at the texture's coordinate set under its texture transform, and outputs the image as `type`, or the channel `channel` of its texels as a float.
// MaterialX coordinates have V up and a material's have V down, so one affine map takes the coordinate set's values to the image's.
Graph TextureGraph(const mx::Library &, const TextureInfo &, mx::Type type, std::optional<uint32_t> channel);
} // namespace ops
