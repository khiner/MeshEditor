#pragma once

#include "gpu/TextureInfo.h"

struct Clearcoat {
    float Factor DEFAULT(0);
    float RoughnessFactor DEFAULT(0);
    vec2 NormalScale DEFAULT(1);
    TextureChannel Texture DEFAULT();
    TextureChannel RoughnessTexture DEFAULT(.Channel = ColorChannel::Green);
    TextureInfo NormalTexture DEFAULT();
};
#ifndef __METAL_VERSION__
template<> inline constexpr field::SpecTable<Clearcoat> Specs<Clearcoat>{
    {&Clearcoat::Factor, {.Min = 0, .Max = 1, .Help = "Clearcoat layer intensity, multiplied by the texture"}},
    {&Clearcoat::RoughnessFactor, {.Min = 0, .Max = 1, .Label = "Roughness", .Help = "Clearcoat layer roughness, multiplied by the roughness texture"}},
    {&Clearcoat::NormalScale, {.Min = -2, .Max = 2, .Help = "Multipliers on the sampled clearcoat normal's X and Y"}},
    {&Clearcoat::Texture, {.Help = "Clearcoat layer intensity"}},
    {&Clearcoat::RoughnessTexture, {.Help = "Clearcoat layer roughness"}},
    {&Clearcoat::NormalTexture, {.Help = "Tangent-space normal map of the clearcoat layer"}},
};
#endif
