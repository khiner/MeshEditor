#pragma once

#include <expected>
#include <filesystem>
#include <optional>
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

// An image's pixel extent, and whether it holds an alpha channel, which a KTX2 header leaves set.
struct ImageHeader {
    uint32_t Width{0}, Height{0};
    bool Alpha{true};
};
std::expected<ImageHeader, std::string> ReadImageHeader(std::span<const std::byte> encoded, std::string_view image_name);
// Reads the image file's header without reading the rest of the file.
std::expected<ImageHeader, std::string> ReadImageFileHeader(const std::filesystem::path &, std::string_view image_name);

std::expected<DecodedImage, std::string> DecodeImageRgba8(std::span<const std::byte> encoded, std::string_view image_name);
// Keeps values outside [0, 1] of a floating-point image.
std::expected<DecodedImageF16, std::string> DecodeImageRgba16f(std::span<const std::byte> encoded, std::string_view image_name);
// The mip level an OpenEXR file stores, decoded as `DecodeImageRgba16f` decodes the whole image, or none where the file stores no such level of channels AppleEXR reads as RGBA or gray.
std::optional<DecodedImageF16> DecodeExrLevelRgba16f(std::span<const std::byte> encoded, uint32_t level);
enum class FloatImageSamples { Automatic,
                               Stored };
std::expected<DecodedImageF32, std::string> DecodeImageRgba32f(std::span<const std::byte> encoded, std::string_view image_name, FloatImageSamples = FloatImageSamples::Automatic);
