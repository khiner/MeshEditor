#pragma once

#include <expected>
#include <span>
#include <vector>

// Supply tightly packed RGBA8 pixels for lossless PNG or WebP, or JPEG at quality 1–100.
std::expected<std::vector<std::byte>, std::string> EncodeImagePngRgba8(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, std::string_view name, float pixel_aspect = 1);
std::expected<std::vector<std::byte>, std::string> EncodeImageJpegRgba8(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, int quality, std::string_view name);
std::expected<std::vector<std::byte>, std::string> EncodeImageWebpRgba8(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, std::string_view name);
// Supply one scalar or four padded RGB floats per pixel, top row first.
std::expected<std::vector<std::byte>, std::string> EncodeImageExr(std::span<const float>, uint32_t width, uint32_t height);
