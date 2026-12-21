#include "image/ImageEncode.h"
#include <AppleEXR.h>

#include <cmath>
#include <format>

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <plutovg-stb-image-write.h>

#include <webp/encode.h>

namespace {
void Append(std::vector<std::byte> &out, const void *data, size_t size) {
    const auto offset = out.size();
    out.resize(offset + size);
    std::memcpy(out.data() + offset, data, size);
}
void AppendToVector(void *ctx, void *data, int size) {
    if (size > 0) Append(*static_cast<std::vector<std::byte> *>(ctx), data, size_t(size));
}
int WebPAppendToVector(const uint8_t *data, size_t size, const WebPPicture *picture) {
    Append(*static_cast<std::vector<std::byte> *>(picture->custom_ptr), data, size);
    return 1;
}

std::expected<void, std::string> ValidateInput(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, std::string_view name) {
    if (width == 0 || height == 0) {
        return std::unexpected{std::format("Image '{}' has zero dimension {}x{}.", name, width, height)};
    }
    if (const size_t expected = width * height * 4; rgba8.size() != expected) {
        return std::unexpected{std::format("Image '{}' RGBA8 buffer size {} doesn't match {}x{}x4 = {}.", name, rgba8.size(), width, height, expected)};
    }
    return {};
}
} // namespace

std::expected<std::vector<std::byte>, std::string>
EncodeImagePngRgba8(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, std::string_view name, float pixel_aspect) {
    if (auto valid = ValidateInput(rgba8, width, height, name); !valid) return std::unexpected{std::move(valid.error())};

    std::vector<std::byte> out;
    out.reserve(width * height);
    if (!stbi_write_png_to_func(&AppendToVector, &out, width, height, 4, rgba8.data(), width * 4)) {
        return std::unexpected{std::format("Failed to PNG-encode image '{}'.", name)};
    }
    // PNG pHYs with unknown units stores inverse pixel dimensions immediately after IHDR.
    if (std::abs(pixel_aspect - 1) > 1.e-6f) {
        unsigned char chunk[21]{0, 0, 0, 9, 'p', 'H', 'Y', 's'};
        const double scale = 1.e9 / std::max(1.f, pixel_aspect);
        const auto put = [&](int at, uint32_t v) {for(int i=0;i<4;++i) chunk[at+i]=uint8_t(v>>(24-i*8)); };
        put(8, uint32_t(std::round(scale)));
        put(12, uint32_t(std::round(scale * pixel_aspect)));
        put(17, stbiw__crc32(chunk + 4, 13));
        const auto *data = reinterpret_cast<const std::byte *>(chunk);
        out.insert(out.begin() + 33, data, data + sizeof(chunk));
    }
    return out;
}

std::expected<std::vector<std::byte>, std::string>
EncodeImageWebpRgba8(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, std::string_view name) {
    if (auto valid = ValidateInput(rgba8, width, height, name); !valid) return std::unexpected{std::move(valid.error())};

    WebPConfig config;
    WebPPicture picture;
    if (!WebPConfigInit(&config) || !WebPPictureInit(&picture)) {
        return std::unexpected{std::format("Failed to initialize WebP encoder for image '{}'.", name)};
    }
    config.exact = 1; // Preserve RGB values in fully-transparent pixels.
    // Favor encoding speed over file size in lossless mode.
    config.lossless = 1;
    config.method = 0;

    picture.use_argb = 1;
    picture.width = int(width);
    picture.height = int(height);
    std::vector<std::byte> out;
    picture.writer = WebPAppendToVector;
    picture.custom_ptr = &out;

    const bool ok = WebPPictureImportRGBA(&picture, reinterpret_cast<const uint8_t *>(rgba8.data()), int(width) * 4) && WebPEncode(&config, &picture);
    const auto error_code = picture.error_code;
    WebPPictureFree(&picture);
    if (!ok) return std::unexpected{std::format("Failed to WebP-encode image '{}' (error {}).", name, int(error_code))};

    return out;
}

std::expected<std::vector<std::byte>, std::string>
EncodeImageJpegRgba8(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, int quality, std::string_view name) {
    if (auto valid = ValidateInput(rgba8, width, height, name); !valid) return std::unexpected{std::move(valid.error())};

    std::vector<std::byte> out;
    out.reserve(width * height / 4);
    if (!stbi_write_jpg_to_func(&AppendToVector, &out, width, height, 4, rgba8.data(), std::clamp(quality, 1, 100))) {
        return std::unexpected{std::format("Failed to JPEG-encode image '{}'.", name)};
    }
    return out;
}

// AppleEXR reads interleaved scanlines directly from the completed Metal output.
// A single linear representation preserves signed normals, height and HDR values across all tiles.
std::expected<std::vector<std::byte>, std::string> EncodeImageExr(std::span<const float> texels, uint32_t width, uint32_t height) {
    const auto pixels = size_t(width) * height;
    if (!pixels || (texels.size() != pixels && texels.size() != 4 * pixels)) return std::unexpected{"Invalid EXR texture size"};
    const auto stride = texels.size() / pixels;
    const axr_channel_type_t channels[]{axr_channel_type_red, axr_channel_type_green, axr_channel_type_blue, axr_channel_type_alpha}, gray[]{axr_channel_type_y};
    const axr_box2i_t bounds{0, int32_t(width - 1), 0, int32_t(height - 1)};
    auto encoder = axr_encoder_create(axr_flags_default);
    auto part = axr_encoder_append_part(encoder, "", nullptr, axr_compression_zip, bounds, bounds, axr_line_order_increasing_y, 1, 0, 0, 1);
    std::pair source{std::as_bytes(texels), stride};
    const auto read = [](void *data, size_t bytes, unsigned long, axr_size_t, uintptr_t context) -> long {
        auto &[in, channels] = *reinterpret_cast<decltype(source) *>(context);
        if (bytes > in.size()) return -1;
        std::memcpy(data, in.data(), bytes);
        if (channels == 4u) {
            auto *rgba = static_cast<float *>(data);
            for (size_t i = 3; i < bytes / sizeof(float); i += 4) rgba[i] = 1.f;
        }
        in = in.subspan(bytes);
        return long(bytes);
    };
    struct Buffer {
        std::vector<std::byte> Data;
        size_t Position{};
    } output;
    const auto seek = [](void *context, unsigned long at) -> long {
        auto &b = *static_cast<Buffer *>(context);
        b.Position = at == axr_encoder_seek_end ? b.Data.size() : at;
        return 0;
    };
    const auto write = [](void *context, const uint8_t *data, size_t bytes) -> long {
        auto &b = *static_cast<Buffer *>(context);
        if (b.Position + bytes > b.Data.size()) b.Data.resize(b.Position + bytes);
        std::memcpy(b.Data.data() + b.Position, data, bytes);
        b.Position += bytes;
        return long(bytes);
    };
    if (part) axr_part_append_channels(part, nullptr, axr_type_float, 1, 1, false, stride == 1 ? gray : channels, nullptr, stride, read, nullptr, uintptr_t(&source));
    const bool ok = part && axr_encoder_compress(encoder, &output, write, seek, nullptr, axr_flags_default) == axr_error_success;
    os_release(encoder);
    if (!ok) return std::unexpected{"Failed to encode a baked OpenEXR texture"};
    return std::move(output.Data);
}
