#include "image/ImageEncode.h"

#include "Parallel.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <zlib.h>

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
    if (const size_t expected = size_t(width) * height * 4u; rgba8.size() != expected) {
        return std::unexpected{std::format("Image '{}' RGBA8 buffer size {} doesn't match {}x{}x4 = {}.", name, rgba8.size(), width, height, expected)};
    }
    return {};
}
} // namespace

std::expected<std::vector<std::byte>, std::string>
EncodeImagePngRgba8(std::span<const std::byte> rgba8, uint32_t width, uint32_t height, std::string_view name, float pixel_aspect) {
    if (auto valid = ValidateInput(rgba8, width, height, name); !valid) return std::unexpected{std::move(valid.error())};

    // Filter and deflate rows in parallel bands. Every band but the last ends with a full flush, so they join into one zlib stream.
    const size_t stride = size_t(width) * 4u, line = stride + 1u;
    const uint32_t bands = std::clamp(uint32_t(size_t(height) * line >> 18u), 1u, std::min(height, 64u));
    struct Band {
        std::vector<Bytef> Deflated;
        uLong Check{};
        size_t Size{};
    };
    std::vector<Band> made(bands);
    auto *pixels = reinterpret_cast<uint8_t *>(const_cast<std::byte *>(rgba8.data()));
    ParallelFor(bands, [&](uint32_t band) {
        const auto first = uint32_t(uint64_t(height) * band / bands), last = uint32_t(uint64_t(height) * (band + 1u) / bands);
        auto &[deflated, check, size] = made[band];
        size = size_t(last - first) * line;
        std::vector<Bytef> filtered(size);
        std::vector<int8_t> tried(stride);
        for (uint32_t y = first; y < last; ++y) {
            Bytef *out = &filtered[size_t(y - first) * line];
            const uint32_t above = std::min(y, 1u); // Rows above that a filter reads
            // The filter with the least sum of absolute differences
            uint64_t least = UINT64_MAX;
            for (uint8_t filter = 0u; filter < 5u; ++filter) {
                stbiw__encode_png_line(pixels + (y - above) * stride, int(stride), int(width), 1, int(above), 4, filter, tried.data());
                uint64_t sum = 0u;
                for (const auto difference : tried) sum += uint64_t(std::abs(difference));
                if (sum < least) least = sum, out[0] = filter, std::memcpy(out + 1u, tried.data(), stride);
            }
        }
        z_stream stream{.next_in = filtered.data(), .avail_in = uInt(size)};
        // Raw deflate, without a header or checksum
        if (deflateInit2(&stream, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) return;
        deflated.resize(deflateBound(&stream, uLong(size)) + 16u);
        stream.next_out = deflated.data(), stream.avail_out = uInt(deflated.size());
        const bool final = band + 1u == bands;
        const bool done = deflate(&stream, final ? Z_FINISH : Z_FULL_FLUSH) == (final ? Z_STREAM_END : Z_OK) && stream.avail_in == 0u;
        deflated.resize(done ? stream.total_out : 0u);
        deflateEnd(&stream);
        check = adler32(1u, filtered.data(), uInt(size));
    });
    if (std::ranges::any_of(made, [](const Band &band) { return band.Deflated.empty(); })) return std::unexpected{std::format("Failed to PNG-encode image '{}'.", name)};

    std::vector<std::byte> out;
    const auto put = [&](uint32_t value) { Append(out, &(value = std::byteswap(value)), sizeof value); };
    const auto chunk = [&](const char *type, auto &&write) {
        const size_t start = out.size();
        put(0u);
        Append(out, type, 4u);
        write();
        const auto length = uint32_t(out.size() - start - 8u), stored = std::byteswap(length);
        std::memcpy(&out[start], &stored, sizeof stored);
        put(uint32_t(crc32(0u, reinterpret_cast<const Bytef *>(out.data()) + start + 4u, uInt(length + 4u))));
    };
    Append(out, "\x89PNG\r\n\x1a\n", 8u);
    chunk("IHDR", [&] {
        put(width), put(height);
        // 8 bits a channel, RGBA, deflate, adaptive filters, not interlaced
        Append(out, "\x08\x06\x00\x00\x00", 5u);
    });
    // pHYs with unknown units stores inverse pixel dimensions.
    if (std::abs(pixel_aspect - 1) > 1.e-6f) {
        chunk("pHYs", [&] {
            const double scale = 1.e9 / std::max(1.f, pixel_aspect);
            put(uint32_t(std::round(scale))), put(uint32_t(std::round(scale * pixel_aspect)));
            out.push_back(std::byte{0});
        });
    }
    chunk("IDAT", [&] {
        Append(out, "\x78\x9c", 2u);
        uLong check = 1u;
        for (const auto &band : made) {
            Append(out, band.Deflated.data(), band.Deflated.size());
            check = adler32_combine(check, band.Check, z_off_t(band.Size));
        }
        put(uint32_t(check));
    });
    chunk("IEND", [] {});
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

namespace {
// Floats in zip blocks: one gray channel, or RGBA with an alpha of one.
// A single linear representation preserves signed normals, height and HDR values across all tiles.
template<typename Float> std::expected<std::vector<std::byte>, std::string> EncodeExr(std::span<const Float> texels, uint32_t width, uint32_t height) {
    const auto pixels = size_t(width) * height;
    if (!pixels || (texels.size() != pixels && texels.size() != 4 * pixels)) return std::unexpected{"Invalid EXR texture size"};
    const auto stride = uint32_t(texels.size() / pixels);
    constexpr uint32_t BlockLines{16};
    const uint32_t blocks = (height + BlockLines - 1u) / BlockLines;
    std::vector<std::vector<Bytef>> made(blocks);
    ParallelFor(blocks, [&](uint32_t block) {
        const uint32_t first = block * BlockLines, lines = std::min(BlockLines, height - first);
        // A line holds its channels one after another in the order of their names: A, B, G, R.
        std::vector<Float> planar(size_t(lines) * width * stride);
        auto *value = planar.data();
        for (uint32_t y = first; y < first + lines; ++y) {
            const Float *line = texels.data() + size_t(y) * width * stride;
            if (stride == 4u) value = std::fill_n(value, width, Float(1));
            for (uint32_t c = std::min(stride, 3u); c-- > 0u;)
                for (uint32_t x = 0; x < width; ++x) *value++ = line[size_t(x) * stride + c];
        }
        // A zip block holds the even bytes and then the odd bytes, each as its difference from the byte before.
        const auto *plain = reinterpret_cast<const Bytef *>(planar.data());
        const size_t size = planar.size() * sizeof(Float);
        std::vector<Bytef> ordered(size);
        for (size_t i = 0; i < size; ++i) ordered[(i & 1u) * (size / 2u) + i / 2u] = plain[i];
        for (size_t i = size - 1u; i > 0u; --i) ordered[i] = Bytef(ordered[i] - ordered[i - 1u] + 128u);
        auto &deflated = made[block];
        uLongf length = compressBound(uLong(size));
        deflated.resize(length);
        deflated.resize(compress2(deflated.data(), &length, ordered.data(), uLong(size), 5) == Z_OK ? length : 0u);
        // A block that deflate does not shrink holds the lines themselves.
        if (deflated.size() >= size) deflated.assign(plain, plain + size);
    });
    if (std::ranges::any_of(made, [](const auto &block) { return block.empty(); })) return std::unexpected{"Failed to encode a baked OpenEXR texture"};

    std::vector<std::byte> out;
    const auto put = [&](const auto &value) { Append(out, &value, sizeof value); };
    const auto attribute = [&](const char *name, const char *type, std::span<const std::byte> value) {
        Append(out, name, std::strlen(name) + 1u), Append(out, type, std::strlen(type) + 1u);
        put(int32_t(value.size()));
        Append(out, value.data(), value.size());
    };
    const auto bytes = [](const auto &value) { return std::as_bytes(std::span{&value, 1u}); };
    std::vector<std::byte> channels;
    for (const char name : std::string_view{stride == 1u ? "Y" : "ABGR"}) {
        // The type (1 for 16-bit floats, 2 for 32-bit), whether it is perceptually linear, and the sampling across and down
        const int32_t channel[]{sizeof(Float) == 2u ? 1 : 2, 0, 1, 1};
        channels.insert(channels.end(), {std::byte(name), std::byte{0}});
        Append(channels, channel, sizeof channel);
    }
    channels.push_back(std::byte{0});
    const int32_t window[]{0, 0, int32_t(width - 1u), int32_t(height - 1u)};
    const float center[]{0.f, 0.f};
    // The magic number and the version. Compression 3 is zip, and line order 0 is top first.
    put(uint32_t{20000630u}), put(uint32_t{2u});
    attribute("channels", "chlist", channels);
    attribute("compression", "compression", bytes(uint8_t{3u}));
    attribute("dataWindow", "box2i", bytes(window));
    attribute("displayWindow", "box2i", bytes(window));
    attribute("lineOrder", "lineOrder", bytes(uint8_t{0u}));
    attribute("pixelAspectRatio", "float", bytes(1.f));
    attribute("screenWindowCenter", "v2f", bytes(center));
    attribute("screenWindowWidth", "float", bytes(1.f));
    attribute("xDensity", "float", bytes(72.f));
    out.push_back(std::byte{0});
    // The offset of each block, then the blocks, each after its first line and its size
    uint64_t offset = out.size() + sizeof(uint64_t) * blocks;
    for (const auto &block : made) put(offset), offset += 2u * sizeof(int32_t) + block.size();
    out.reserve(offset);
    for (uint32_t block = 0; block < blocks; ++block) {
        put(int32_t(block * BlockLines)), put(int32_t(made[block].size()));
        Append(out, made[block].data(), made[block].size());
    }
    return out;
}
} // namespace

std::expected<std::vector<std::byte>, std::string> EncodeImageExr(std::span<const float> texels, uint32_t width, uint32_t height) { return EncodeExr(texels, width, height); }
std::expected<std::vector<std::byte>, std::string> EncodeImageExr(std::span<const _Float16> texels, uint32_t width, uint32_t height) { return EncodeExr(texels, width, height); }
