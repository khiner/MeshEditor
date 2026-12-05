#pragma once

#include <expected>
#include <span>
#include <vector>

// The file extensions of the image formats that decode, separated by semicolons.
inline constexpr const char *ImageFileExtensions{"png;jpg;jpeg;webp;ktx2;exr;avif;hdr"};

// Decoded images hold rows of RGBA pixels from the top.
struct DecodedImage {
    std::vector<std::byte> Pixels;
    uint32_t Width{0}, Height{0};
};
struct DecodedImageF16 {
    std::vector<_Float16> Pixels;
    uint32_t Width{0}, Height{0};
};
struct DecodedImageF32 {
    std::vector<float> Pixels;
    uint32_t Width{0}, Height{0};
};

std::expected<DecodedImage, std::string> DecodeImageRgba8(std::span<const std::byte> encoded, std::string_view image_name);
// Keeps values outside [0, 1] of a floating-point image.
std::expected<DecodedImageF16, std::string> DecodeImageRgba16f(std::span<const std::byte> encoded, std::string_view image_name);
std::expected<DecodedImageF32, std::string> DecodeImageRgba32f(std::span<const std::byte> encoded, std::string_view image_name);
