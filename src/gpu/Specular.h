#pragma once

#include "gpu/TextureInfo.h"

struct Specular {
    float Factor DEFAULT(1);
    vec3 ColorFactor DEFAULT(1);
    TextureChannel Texture DEFAULT(.Channel = ColorChannel::Alpha);
    TextureInfo ColorTexture DEFAULT(.Sampling = DefaultColorSampling);
};
#ifndef __METAL_VERSION__
template<> inline constexpr field::SpecTable<Specular> Specs<Specular>{
    {&Specular::Factor, {.Help = "Specular reflection strength, multiplied by the texture"}},
    {&Specular::ColorFactor, {.Help = "Tint of specular reflection at normal incidence, multiplied by the color texture"}},
    {&Specular::Texture, {.Help = "Specular strength"}},
    {&Specular::ColorTexture, {.Help = "sRGB specular color"}},
};
#endif
