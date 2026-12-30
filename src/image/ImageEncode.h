#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <ostream>
#include <span>
#include <string>
#include <vector>

inline float SrgbToLinear(float encoded) { return encoded <= .04045f ? encoded / 12.92f : std::pow((encoded + .055f) / 1.055f, 2.4f); }
inline float LinearToSrgb(float linear) { return linear <= .0031308f ? 12.92f * linear : 1.055f * std::pow(linear, 1.f / 2.4f) - .055f; }
inline uint8_t ChannelByte(float value, bool srgb) {
    const float v = std::clamp(value, 0.f, 1.f);
    return uint8_t(std::lround((srgb ? LinearToSrgb(v) : v) * 255.f));
}
inline const std::array<float, 256> &SrgbByteLinear() {
    static const auto table = [] {
        std::array<float, 256> linear;
        for (uint32_t i = 0u; i < 256u; ++i) linear[i] = SrgbToLinear(float(i) / 255.f);
        return linear;
    }();
    return table;
}
// Convert sRGB-encoded RGBA8 texels to linear floats, with alpha only normalized.
inline std::vector<float> LinearFloats(std::span<const std::byte> rgba) {
    const auto &linear = SrgbByteLinear();
    std::vector<float> texels(rgba.size());
    for (size_t i = 0u; i < texels.size(); ++i) texels[i] = i % 4u == 3u ? float(rgba[i]) / 255.f : linear[uint8_t(rgba[i])];
    return texels;
}

// Supply tightly packed RGBA8 pixels for lossless PNG or WebP, or JPEG at quality 1–100.
std::expected<std::vector<std::byte>, std::string> EncodeImagePngRgba8(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, std::string_view name, float pixel_aspect = 1);
std::expected<std::vector<std::byte>, std::string> EncodeImageJpegRgba8(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, int quality, std::string_view name);
std::expected<std::vector<std::byte>, std::string> EncodeImageWebpRgba8(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, std::string_view name);
// Supply one scalar or four padded RGB floats per pixel, top row first. The file holds floats of the given width.
std::expected<std::vector<std::byte>, std::string> EncodeImageExr(std::span<const float>, uint32_t width, uint32_t height);
std::expected<std::vector<std::byte>, std::string> EncodeImageExr(std::span<const _Float16>, uint32_t width, uint32_t height);

// One interleaved record per pixel. List the channels in EXR name order.
// Stride and offsets are in bytes. HalfToFloat widens the source while packing scanlines.
enum class ExrType { UInt,
                     Half,
                     Float,
                     HalfToFloat,
                     OneHalf,
                     OneFloat };
struct ExrChannel {
    std::string Name;
    ExrType Type;
    uint64_t Offset;
};
struct ExrImage {
    uint32_t Width, Height;
    std::array<int32_t, 2> Display, Origin; // Full dimensions and top-left data origin
    float Aspect;
    std::span<const ExrChannel> Channels;
    uint64_t Stride;
};
std::expected<void, std::string> WriteExr(std::ostream &, const ExrImage &, std::span<const std::byte>, uint32_t row = 0, uint32_t rows = 0);
