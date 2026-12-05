#pragma once

#include <algorithm>
#include <cstdint>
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
};

// The media type string, empty for None.
constexpr std::string_view MimeTypeString(MimeType m) {
    switch (m) {
        case MimeType::None: return "";
        case MimeType::JPEG: return "image/jpeg";
        case MimeType::PNG: return "image/png";
        case MimeType::KTX2: return "image/ktx2";
        case MimeType::DDS: return "image/vnd-ms.dds";
        case MimeType::WEBP: return "image/webp";
        case MimeType::EXR: return "image/x-exr";
        case MimeType::AVIF: return "image/avif";
        case MimeType::HDR: return "image/vnd.radiance";
    }
    return "";
}

// Identifies an encoded image from its magic bytes.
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
    // An ISO base media file whose major or compatible brands hold an AVIF image or image sequence.
    if (at(4, "ftyp")) {
        const size_t box_end = std::min(bytes.size(), size_t(u8[0]) << 24 | size_t(u8[1]) << 16 | size_t(u8[2]) << 8 | size_t(u8[3]));
        for (size_t brand = 8; brand + 4 <= box_end; brand += brand == 8 ? 8 : 4) {
            if (at(brand, "avif") || at(brand, "avis")) return MimeType::AVIF;
        }
    }
    return MimeType::None;
}
