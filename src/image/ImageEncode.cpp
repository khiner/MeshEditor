#include "image/ImageEncode.h"

#include "Parallel.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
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
// Stream bounded batches of ZIP blocks. Both bake images and camera products use this layout.
template<typename Write>
std::expected<void, std::string> EncodeScanlines(const ExrImage &image, std::span<const std::byte> source, Write write, uint32_t row = 0, uint32_t rows = 0, uint64_t end = 0) {
    const auto width = image.Width, height = image.Height;
    constexpr uint32_t BlockLines = 16;
    if (!rows) rows = height;
    if (row >= height || rows > height - row || row % BlockLines || (rows % BlockLines && row + rows != height))
        return std::unexpected{"Invalid EXR scanline range"};
    const uint64_t pixels = uint64_t(width) * rows;
    if (!pixels || width > INT_MAX || height > INT_MAX || image.Display[0] <= 0 || image.Display[1] <= 0 || !std::isfinite(image.Aspect) || image.Aspect <= 0 || image.Channels.empty())
        return std::unexpected{"Invalid EXR image dimensions or channels"};
    const uint32_t blocks = (rows + BlockLines - 1) / BlockLines;
    if (!image.Stride || pixels > source.size() / image.Stride) return std::unexpected{"Invalid EXR source layout"};
    std::vector<std::byte> out;
    const auto put = [&](const auto &value) { Append(out, &value, sizeof value); };
    const auto attribute = [&](const char *name, const char *type, std::span<const std::byte> value) {
        Append(out, name, std::strlen(name) + 1u), Append(out, type, std::strlen(type) + 1u);
        put(int32_t(value.size()));
        Append(out, value.data(), value.size());
    };
    const auto bytes = [](const auto &value) { return std::as_bytes(std::span{&value, 1u}); };
    std::vector<std::byte> channels;
    bool long_names = false;
    uint64_t row_bytes = 0;
    std::string_view previous;
    for (const auto &ch : image.Channels) {
        if (ch.Name <= previous) return std::unexpected{"EXR channel names must be unique and sorted"};
        previous = ch.Name;
        if (ch.Name.empty() || ch.Name.size() > 255 || ch.Name.contains('\0')) return std::unexpected{"Invalid EXR channel name"};
        long_names |= ch.Name.size() > 31;
        const bool half = ch.Type == ExrType::Half || ch.Type == ExrType::OneHalf;
        const uint32_t input = half || ch.Type == ExrType::HalfToFloat ? 2u : 4u;
        if (input > image.Stride || ch.Offset > image.Stride - input) return std::unexpected{"Invalid EXR channel offset"};
        row_bytes += uint64_t(width) * (half ? 2u : 4u);
        const int32_t type = ch.Type == ExrType::UInt ? 0 : (half ? 1 : 2);
        const int32_t channel[]{type, 0, 1, 1};
        Append(channels, ch.Name.c_str(), ch.Name.size() + 1);
        Append(channels, channel, sizeof channel);
    }
    if (row_bytes > INT_MAX / BlockLines) return std::unexpected{"EXR scanline block too large"};
    channels.push_back(std::byte{0});
    const auto [x, y] = image.Origin;
    if (int64_t(x) + width - 1 > INT_MAX || int64_t(y) + height - 1 > INT_MAX) return std::unexpected{"EXR data window overflow"};
    const int32_t window[]{x, y, x + int32_t(width - 1), y + int32_t(height - 1)};
    const int32_t display[]{0, 0, image.Display[0] - 1, image.Display[1] - 1};
    const float center[]{0.f, 0.f};
    // The magic number and the version. Compression 3 is zip, and line order 0 is top first.
    put(uint32_t{20000630u}), put(uint32_t{long_names ? 0x402u : 2u});
    attribute("channels", "chlist", channels);
    attribute("compression", "compression", bytes(uint8_t{3u}));
    attribute("dataWindow", "box2i", bytes(window));
    attribute("displayWindow", "box2i", bytes(display));
    attribute("lineOrder", "lineOrder", bytes(uint8_t{0u}));
    attribute("pixelAspectRatio", "float", bytes(image.Aspect));
    attribute("screenWindowCenter", "v2f", bytes(center));
    attribute("screenWindowWidth", "float", bytes(1.f));
    attribute("xDensity", "float", bytes(72.f));
    out.push_back(std::byte{0});
    if (!row && !write(0, out.data(), out.size())) return std::unexpected{"EXR header write failed"};
    std::vector<uint64_t> offsets(blocks);
    uint64_t offset = row ? end : out.size() + ((height + BlockLines - 1) / BlockLines) * sizeof(uint64_t);
    const uint32_t batch = uint32_t(std::clamp<uint64_t>((32u << 20) / (row_bytes * BlockLines), 1, 16));
    for (uint32_t first = 0; first < blocks; first += batch) {
        const auto count = std::min(batch, blocks - first);
        std::vector<std::vector<Bytef>> made(count);
        ParallelFor(count, [&](uint32_t index) {
            const uint32_t begin = (first + index) * BlockLines, lines = std::min(BlockLines, rows - begin);
            const size_t size = lines * row_bytes;
            auto scratch = std::make_unique_for_overwrite<Bytef[]>(2 * size);
            auto *plain = scratch.get(), *ordered = plain + size;
            auto *value = plain;
            for (uint32_t line = begin; line < begin + lines; ++line)
                for (const auto &ch : image.Channels) {
                    const auto copy = [&](auto v, auto convert) {
                        const auto *start = source.data() + ch.Offset + size_t(line) * width * image.Stride;
                        for (uint32_t col = 0; col < width; ++col) {
                            std::memcpy(&v, start + col * image.Stride, sizeof v);
                            const auto sample = convert(v);
                            std::memcpy(value, &sample, sizeof sample);
                            value += sizeof sample;
                        }
                    };
                    switch (ch.Type) {
                        case ExrType::OneFloat: copy(1.f, [](float) { return 1.f; }); break;
                        case ExrType::OneHalf: copy(_Float16(1), [](_Float16) { return _Float16(1); }); break;
                        case ExrType::HalfToFloat: copy(_Float16{}, [](auto h) { return float(h); }); break;
                        case ExrType::Half: copy(uint16_t{}, std::identity{}); break;
                        default: copy(uint32_t{}, std::identity{}); break;
                    }
                }
            // A zip block holds the even bytes and then the odd bytes, each as its difference from the byte before.
            for (size_t i = 0; i < size / 2; ++i) {
                ordered[i] = plain[2 * i];
                ordered[size / 2 + i] = plain[2 * i + 1];
            }
            for (size_t i = size - 1u; i > 0u; --i) ordered[i] = Bytef(ordered[i] - ordered[i - 1u] + 128u);
            auto &deflated = made[index];
            uLongf length = compressBound(uLong(size));
            deflated.resize(length);
            deflated.resize(compress2(deflated.data(), &length, ordered, uLong(size), 5) == Z_OK ? length : 0u);
            // A block that deflate does not shrink holds the lines themselves.
            if (deflated.size() >= size) deflated.assign(plain, plain + size);
        });
        for (uint32_t i = 0; i < count; ++i) {
            const auto &block = made[i];
            if (block.empty()) return std::unexpected{"Failed to compress EXR scanlines"};
            offsets[first + i] = offset;
            const int32_t info[]{y + int32_t(row + (first + i) * BlockLines), int32_t(block.size())};
            if (!write(offset, info, sizeof info) || !write(offset + sizeof info, block.data(), block.size())) return std::unexpected{"EXR block write failed"};
            offset += sizeof info + block.size();
        }
    }
    if (!write(out.size() + row / BlockLines * sizeof(uint64_t), offsets.data(), offsets.size() * sizeof(uint64_t))) return std::unexpected{"EXR offset write failed"};
    return {};
}

template<typename Float> std::expected<std::vector<std::byte>, std::string> EncodeExr(std::span<const Float> texels, uint32_t width, uint32_t height) {
    const size_t pixels = size_t(width) * height;
    if (!pixels || (texels.size() != pixels && texels.size() != 4 * pixels)) return std::unexpected{"Invalid EXR texture size"};
    const auto stride = texels.size() / pixels;
    constexpr auto type = sizeof(Float) == 2 ? ExrType::Half : ExrType::Float;
    std::array<ExrChannel, 4> channels;
    if (stride == 1) channels[0] = {"Y", type, 0};
    else {
        channels[0] = {"A", sizeof(Float) == 2 ? ExrType::OneHalf : ExrType::OneFloat, 0};
        for (unsigned i = 0; i < 3; ++i) channels[3 - i] = {std::string(1, "RGB"[i]), type, i * sizeof(Float)};
    }
    std::vector<std::byte> result;
    const ExrImage image{width, height, {int32_t(width), int32_t(height)}, {}, 1, std::span{channels}.first(stride), stride * sizeof(Float)};
    auto status = EncodeScanlines(image, std::as_bytes(texels), [&](uint64_t offset, const void *data, size_t size) {
        if (result.size() < offset + size) result.resize(offset + size);
        std::memcpy(result.data() + offset, data, size);
        return true;
    });
    if (!status) return std::unexpected{status.error()};
    return result;
}
} // namespace

std::expected<void, std::string> WriteExr(std::ostream &file, const ExrImage &image, std::span<const std::byte> source, uint32_t row, uint32_t rows) {
    const uint64_t end = row ? uint64_t(file.tellp()) : 0;
    uint64_t pos = end;
    auto result = EncodeScanlines(image, source, [&](uint64_t offset, const void *data, size_t size) {
        if (pos != offset) file.seekp(std::streamoff(offset));
        pos = offset + size;
        return bool(file.write(static_cast<const char *>(data), std::streamsize(size))); }, row, rows, end);
    if (!result) return result;
    if (rows && row + rows < image.Height && !file.seekp(0, std::ios::end)) return std::unexpected{"EXR seek failed"};
    return {};
}

std::expected<std::vector<std::byte>, std::string> EncodeImageExr(std::span<const float> texels, uint32_t width, uint32_t height) { return EncodeExr(texels, width, height); }
std::expected<std::vector<std::byte>, std::string> EncodeImageExr(std::span<const _Float16> texels, uint32_t width, uint32_t height) { return EncodeExr(texels, width, height); }
