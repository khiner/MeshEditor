#pragma once

#include <cmath>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

inline constexpr const char *ImageFileExtensions{"png;jpg;jpeg;webp;ktx2;exr;avif;hdr;heic;heif;hif"};

// RGBA rows start at the top.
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

// Assume KTX2 images have alpha.
struct ImageHeader {
    uint32_t Width{0}, Height{0};
    bool Alpha{true};
    float FieldOfView{}; // Vertical, in radians, of the photo its metadata describes, or zero
    uint32_t Orientation{1}; // Exif's, from 1 to 8, of the stored rows
};
// The vertical field of view in radians of a photo of width over height `aspect`. `focal_length` is its 35 mm equivalent in millimetres, for the same angle across the diagonal of 36 by 24 mm film.
inline float FilmFieldOfView(float focal_length, float aspect) { return 2.f * std::atan(.5f * std::hypot(36.f, 24.f) / (std::hypot(aspect, 1.f) * focal_length)); }
// Read an `upright` image as its orientation states, and any other as its rows are stored.
std::expected<ImageHeader, std::string> ReadImageHeader(std::span<const std::byte> encoded, std::string_view image_name, bool upright = false);
// Read only the header.
std::expected<ImageHeader, std::string> ReadImageFileHeader(const std::filesystem::path &, std::string_view image_name, bool upright = false);

std::expected<DecodedImage, std::string> DecodeImageRgba8(std::span<const std::byte> encoded, std::string_view image_name, bool upright = false);
// Preserve floating-point samples outside [0, 1].
std::expected<DecodedImageF16, std::string> DecodeImageRgba16f(std::span<const std::byte> encoded, std::string_view image_name);
// Decode the requested OpenEXR level as in DecodeImageRgba16f, or return nullopt if AppleEXR lacks RGBA or gray data for it.
std::optional<DecodedImageF16> DecodeExrLevelRgba16f(std::span<const std::byte> encoded, uint32_t level, const char *layer = nullptr);
enum class FloatImageSamples { Automatic,
                               Stored };
std::expected<DecodedImageF32, std::string> DecodeImageRgba32f(std::span<const std::byte> encoded, std::string_view image_name, FloatImageSamples = FloatImageSamples::Automatic, bool upright = false);
