#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <string_view>

enum class MimeType : uint8_t {
    None,
    JPEG,
    PNG,
    KTX2,
    DDS,
    WEBP,
    EXR,
    AVIF,
    HDR,
    HEIF,
};

struct ImageFormat {
    std::string_view Mime, Extension, Name;
};
constexpr const ImageFormat &FormatOf(MimeType m) {
    static constexpr std::array<ImageFormat, size_t(MimeType::HEIF) + 1u> Formats{{
        {"", ".png", ""},
        {"image/jpeg", ".jpg", "JPEG"},
        {"image/png", ".png", "PNG"},
        {"image/ktx2", ".ktx2", "KTX2"},
        {"image/vnd-ms.dds", ".dds", "DDS"},
        {"image/webp", ".webp", "WebP"},
        {"image/x-exr", ".exr", "OpenEXR"},
        {"image/avif", ".avif", "AVIF"},
        {"image/vnd.radiance", ".hdr", "Radiance HDR"},
        {"image/heif", ".heic", "HEIF"},
    }};
    return Formats[size_t(m)];
}

inline MimeType SniffMimeType(std::span<const std::byte> bytes) {
    const auto *u8 = reinterpret_cast<const uint8_t *>(bytes.data());
    const auto at = [&](size_t offset, std::string_view magic) { return bytes.size() >= offset + magic.size() && std::memcmp(bytes.data() + offset, magic.data(), magic.size()) == 0; };
    if (bytes.size() >= 4 && u8[0] == 0x89 && u8[1] == 0x50 && u8[2] == 0x4E && u8[3] == 0x47) return MimeType::PNG;
    if (bytes.size() >= 3 && u8[0] == 0xFF && u8[1] == 0xD8 && u8[2] == 0xFF) return MimeType::JPEG;
    if (at(0, "RIFF") && at(8, "WEBP")) return MimeType::WEBP;
    if (at(0, "\xABKTX 20\xBB\r\n\x1A\n")) return MimeType::KTX2;
    if (at(0, "DDS ")) return MimeType::DDS;
    if (at(0, "v/1\x01")) return MimeType::EXR;
    if (at(0, "#?RADIANCE") || at(0, "#?RGBE")) return MimeType::HDR;
    // Check both major and compatible brands. AVIF images and sequences are HEIF files as well.
    if (at(4, "ftyp")) {
        const size_t box_end = std::min(bytes.size(), size_t(u8[0]) << 24 | size_t(u8[1]) << 16 | size_t(u8[2]) << 8 | size_t(u8[3]));
        const auto has = [&](std::initializer_list<std::string_view> brands) {
            for (size_t brand = 8; brand + 4 <= box_end; brand += brand == 8 ? 8 : 4) {
                if (std::ranges::any_of(brands, [&](std::string_view name) { return at(brand, name); })) return true;
            }
            return false;
        };
        if (has({"avif", "avis"})) return MimeType::AVIF;
        if (has({"heic", "heix", "heim", "heis", "hevc", "hevx", "mif1", "msf1"})) return MimeType::HEIF;
    }
    return MimeType::None;
}
