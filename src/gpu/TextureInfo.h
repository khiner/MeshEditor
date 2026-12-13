#pragma once

#include "gpu/Types.h"

// Pack S/T wrap in bits 0–1/2–3, linear magnification/minification in bits 4/5, mip filtering in bits 6–7 and sRGB decoding in bit 8.
// Use the low eight bits as a sampler index below SamplerStates.
GPU_CONSTANT uint32_t SamplerStates = 192;
GPU_CONSTANT uint32_t SamplingSrgb = 1u << 8;
// Repeat along both axes, filtered linearly within and across mip levels, without sRGB decoding.
GPU_CONSTANT uint16_t DefaultSampling = 191;
// Decode color slots from sRGB by default.
GPU_CONSTANT uint16_t DefaultColorSampling = DefaultSampling | SamplingSrgb;

struct TextureInfo {
    uint32_t Slot DEFAULT(InvalidSlot);
    uint16_t TexCoord DEFAULT();
    uint16_t Sampling DEFAULT(DefaultSampling);
    vec2 UvOffset DEFAULT(0);
    vec2 UvScale DEFAULT(1);
    float UvRotation DEFAULT(0);
#ifndef __METAL_VERSION__
    bool operator==(const TextureInfo &) const = default;
#endif
};
enum class ColorChannel : uint32_t {
    Red,
    Green,
    Blue,
    Alpha,
};
struct TextureChannel {
    TextureInfo Texture DEFAULT();
    ColorChannel Channel DEFAULT(ColorChannel::Red);
};
#ifndef __METAL_VERSION__
#include "Field.h"

enum class TextureWrap : uint8_t {
    ClampToEdge,
    ClampToBlack, // Transparent black.
    MirroredRepeat,
    Repeat,
};
enum class TextureFilter : uint8_t {
    Nearest,
    Linear,
};
enum class MipFilter : uint8_t {
    None,
    Nearest,
    Linear,
};
struct TextureSampling {
    TextureWrap WrapS{TextureWrap::Repeat}, WrapT{TextureWrap::Repeat};
    TextureFilter MagFilter{TextureFilter::Linear}, MinFilter{TextureFilter::Linear};
    MipFilter Mip{MipFilter::Linear};
    bool Srgb{};
    bool operator==(const TextureSampling &) const = default;
};
constexpr uint16_t PackSampling(TextureSampling s) {
    return uint16_t(uint32_t(s.WrapS) | uint32_t(s.WrapT) << 2u | uint32_t(s.MagFilter) << 4u | uint32_t(s.MinFilter) << 5u | uint32_t(s.Mip) << 6u | (s.Srgb ? SamplingSrgb : 0u));
}
constexpr TextureSampling UnpackSampling(uint16_t bits) {
    return {
        .WrapS = TextureWrap(bits & 3u),
        .WrapT = TextureWrap(bits >> 2u & 3u),
        .MagFilter = TextureFilter(bits >> 4u & 1u),
        .MinFilter = TextureFilter(bits >> 5u & 1u),
        .Mip = MipFilter(bits >> 6u & 3u),
        .Srgb = (bits & SamplingSrgb) != 0u,
    };
}
static_assert(PackSampling({}) == DefaultSampling && PackSampling({.Srgb = true}) == DefaultColorSampling);

template<> inline constexpr field::SpecTable<TextureSampling> Specs<TextureSampling>{
    {&TextureSampling::WrapS, {.Label = "Wrap S", .Help = "How the read samples coordinates outside [0, 1] along U"}},
    {&TextureSampling::WrapT, {.Label = "Wrap T", .Help = "How the read samples coordinates outside [0, 1] along V"}},
    {&TextureSampling::MagFilter, {.Label = "Magnification", .Help = "Filter where a texel covers more than a pixel"}},
    {&TextureSampling::MinFilter, {.Label = "Minification", .Help = "Filter where a pixel covers more than a texel"}},
    {&TextureSampling::Mip, {.Label = "Mip filter", .Help = "Filter across the image's mip levels when a pixel covers several texels"}},
    {&TextureSampling::Srgb, {.Label = "sRGB", .Help = "Decode the image's values from sRGB to linear"}},
};
template<> inline constexpr field::SpecTable<TextureInfo> Specs<TextureInfo>{
    {&TextureInfo::Slot, {.Label = "Image", .Help = "Image for this property. None uses the factor alone."}},
    {&TextureInfo::TexCoord, {.Min = 0, .Max = 3, .Label = "UV set", .Help = "Texture coordinate set"}},
    {&TextureInfo::Sampling, {.Help = "Wrap modes, filters and decoding of the image"}},
    {&TextureInfo::UvOffset, {.Speed = 0.01f, .Label = "UV offset", .Help = "Translation of the texture coordinates, applied after rotation and scale"}},
    {&TextureInfo::UvScale, {.Speed = 0.01f, .Label = "UV scale", .Help = "Scale of the texture coordinates"}},
    {&TextureInfo::UvRotation, {.Speed = 0.01f, .Unit = FieldUnit::Radians, .Label = "UV rotation", .Help = "Counterclockwise rotation of the texture coordinates"}},
};
template<> inline constexpr field::SpecTable<TextureChannel> Specs<TextureChannel>{
    {&TextureChannel::Channel, {.Help = "Channel of the texture that holds the value"}},
};
#endif
