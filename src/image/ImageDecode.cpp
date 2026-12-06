#include "image/ImageDecode.h"
#include "image/MimeType.h"

#include <Accelerate/Accelerate.h>
#include <AppleEXR.h>
#include <ImageIO/ImageIO.h>
#include <array>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <plutovg-stb-image.h>

#include <basisu_transcoder.h>
#include <webp/decode.h>

namespace {
std::expected<DecodedImage, std::string> DecodeWebpRgba8(std::span<const std::byte> encoded, std::string_view image_name) {
    int width{0}, height{0};
    uint8_t *pixels = WebPDecodeRGBA(reinterpret_cast<const uint8_t *>(encoded.data()), encoded.size(), &width, &height);
    if (!pixels) return std::unexpected{std::format("Failed to decode WebP image '{}'.", image_name)};

    DecodedImage decoded{.Pixels = std::vector<std::byte>(size_t(width) * size_t(height) * 4u), .Width = uint32_t(width), .Height = uint32_t(height)};
    std::memcpy(decoded.Pixels.data(), pixels, decoded.Pixels.size());
    WebPFree(pixels);
    return decoded;
}

// The first level of a KTX2 image, transcoded to RGBA.
std::expected<DecodedImage, std::string> DecodeKtx2Rgba8(std::span<const std::byte> encoded, std::string_view image_name) {
    // The transcoder's global tables initialize once, before any thread transcodes.
    [[maybe_unused]] static const bool transcoder_ready = (basist::basisu_transcoder_init(), true);
    basist::ktx2_transcoder transcoder;
    if (!transcoder.init(encoded.data(), uint32_t(encoded.size())) || !transcoder.start_transcoding()) return std::unexpected{std::format("Failed to parse KTX2 image '{}'.", image_name)};
    DecodedImage decoded{.Pixels = std::vector<std::byte>(size_t(transcoder.get_width()) * transcoder.get_height() * 4u), .Width = transcoder.get_width(), .Height = transcoder.get_height()};
    if (!transcoder.transcode_image_level(0, 0, 0, decoded.Pixels.data(), decoded.Width * decoded.Height, basist::transcoder_texture_format::cTFRGBA32)) {
        return std::unexpected{std::format("Failed to transcode KTX2 image '{}'.", image_name)};
    }
    return decoded;
}

std::string StbiFailureReasonOrUnknown() {
    const char *reason = stbi_failure_reason();
    return reason ? reason : "unknown stb_image error";
}

std::expected<void, std::string> ValidateDimensions(int width, int height, std::string_view image_name) {
    if (width <= 0 || height <= 0) {
        return std::unexpected{std::format("Image '{}' decoded to invalid dimensions {}x{}.", image_name, width, height)};
    }
    return {};
}

struct CFReleaser {
    void operator()(CFTypeRef ref) const { CFRelease(ref); }
};
template<typename T> using CFOwned = std::unique_ptr<std::remove_pointer_t<T>, CFReleaser>;

// Converts an image into RGBA rows of Pixel components with unassociated alpha.
// Color values stay in the image's own RGB color space.
// An image of another color model converts to sRGB, or to extended linear sRGB for float components.
template<typename Result, typename Pixel>
std::expected<Result, std::string> ConvertImage(const CFOwned<CGImageRef> &image, std::string_view image_name) {
    constexpr bool float_components = !std::same_as<Pixel, std::byte>;
    const auto own_space = CGImageGetColorSpace(image.get());
    const CFOwned<CGColorSpaceRef> space{own_space && CGColorSpaceGetModel(own_space) == kCGColorSpaceModelRGB ? CGColorSpaceRetain(own_space) : CGColorSpaceCreateWithName(float_components ? kCGColorSpaceExtendedLinearSRGB : kCGColorSpaceSRGB)};
    const CGBitmapInfo byte_order = sizeof(Pixel) == 4 ? kCGBitmapByteOrder32Little : sizeof(Pixel) == 2 ? kCGBitmapByteOrder16Little :
                                                                                                           kCGBitmapByteOrderDefault;
    vImage_CGImageFormat format{
        .bitsPerComponent = uint32_t(sizeof(Pixel) * 8),
        .bitsPerPixel = uint32_t(sizeof(Pixel) * 32),
        .colorSpace = space.get(),
        .bitmapInfo = CGBitmapInfo(kCGImageAlphaLast) | byte_order | (float_components ? kCGBitmapFloatComponents : 0),
    };
    const auto width = uint32_t(CGImageGetWidth(image.get())), height = uint32_t(CGImageGetHeight(image.get()));
    if (auto valid = ValidateDimensions(int(width), int(height), image_name); !valid) return std::unexpected{std::move(valid.error())};
    Result decoded{.Pixels = std::vector<Pixel>(size_t(width) * height * 4u), .Width = width, .Height = height};
    vImage_Buffer buffer{.data = decoded.Pixels.data(), .height = height, .width = width, .rowBytes = size_t(width) * 4u * sizeof(Pixel)};
    if (const auto error = vImageBuffer_InitWithCGImage(&buffer, &format, nullptr, image.get(), kvImageNoAllocate); error != kvImageNoError) {
        return std::unexpected{std::format("Failed to convert image '{}' to RGBA (vImage error {}).", image_name, error)};
    }
    return decoded;
}

// Decodes the first image straight into RGBA rows of Pixel components, as `ConvertImage` converts it.
template<typename Result, typename Pixel>
std::expected<Result, std::string> DecodeImageIO(std::span<const std::byte> encoded, std::string_view image_name) {
    const CFOwned<CFDataRef> data{CFDataCreateWithBytesNoCopy(nullptr, reinterpret_cast<const UInt8 *>(encoded.data()), CFIndex(encoded.size()), kCFAllocatorNull)};
    const void *keys[]{kCGImageSourceShouldAllowFloat, kCGImageSourceShouldCache};
    const void *values[]{kCFBooleanTrue, kCFBooleanFalse};
    const CFOwned<CFDictionaryRef> options{CFDictionaryCreate(nullptr, keys, values, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)};
    const CFOwned<CGImageSourceRef> source{CGImageSourceCreateWithData(data.get(), options.get())};
    const CFOwned<CGImageRef> image{source ? CGImageSourceCreateImageAtIndex(source.get(), 0, options.get()) : nullptr};
    if (!image) return std::unexpected{std::format("Failed to decode image '{}'.", image_name)};
    return ConvertImage<Result, Pixel>(image, image_name);
}

struct OsReleaser {
    void operator()(void *object) const { os_release(object); }
};
template<typename T> using OsOwned = std::unique_ptr<std::remove_pointer_t<T>, OsReleaser>;

template<typename Result, typename Pixel, typename Convert = std::identity>
std::expected<Result, std::string> DecodeStb(std::span<const std::byte> encoded, std::string_view image_name, Pixel *(*load)(const stbi_uc *, int, int *, int *, int *, int), Convert convert = {}) {
    int width{0}, height{0}, channels{0};
    const auto *data = reinterpret_cast<const stbi_uc *>(encoded.data());
    const std::unique_ptr<Pixel, decltype(&stbi_image_free)> pixels{load(data, encoded.size(), &width, &height, &channels, 4), stbi_image_free};
    if (!pixels) return std::unexpected{std::format("Failed to decode image '{}': {}", image_name, StbiFailureReasonOrUnknown())};
    if (auto valid = ValidateDimensions(width, height, image_name); !valid) return std::unexpected{std::move(valid.error())};

    Result decoded{.Pixels = decltype(Result::Pixels)(size_t(width) * size_t(height) * 4u), .Width = uint32_t(width), .Height = uint32_t(height)};
    if constexpr (std::same_as<Convert, std::identity>) std::memcpy(decoded.Pixels.data(), pixels.get(), decoded.Pixels.size() * sizeof(Pixel));
    else std::transform(pixels.get(), pixels.get() + decoded.Pixels.size(), decoded.Pixels.begin(), convert);
    return decoded;
}
// The extent of an OpenEXR header's data window, and whether a channel's name past its layer prefix is alpha.
// The header's attributes each hold a name, a type name, a byte size and a value, and a channel list holds each channel's name and its fixed-size fields.
std::optional<ImageHeader> ExrHeader(std::span<const std::byte> header) {
    if (SniffMimeType(header) != MimeType::EXR) return {};
    const auto text = [&](size_t at) { return std::string_view{reinterpret_cast<const char *>(header.data()) + at, std::min(header.size() - at, size_t(256))}; };
    std::optional<ImageHeader> found;
    bool alpha = false;
    for (size_t at = 8; at < header.size() && header[at] != std::byte{0};) {
        const auto name = text(at).substr(0, text(at).find('\0'));
        const size_t type_at = at + name.size() + 1u;
        if (type_at >= header.size()) return {};
        const auto type = text(type_at).substr(0, text(type_at).find('\0'));
        const size_t value_at = type_at + type.size() + 1u + sizeof(int32_t);
        if (value_at > header.size()) return {};
        int32_t size{0};
        std::memcpy(&size, header.data() + value_at - sizeof(int32_t), sizeof size);
        if (size < 0 || value_at + size_t(size) > header.size()) return {};
        if (name == "dataWindow" && type == "box2i" && size == 16) {
            std::array<int32_t, 4> box{};
            std::memcpy(box.data(), header.data() + value_at, sizeof box);
            if (box[2] < box[0] || box[3] < box[1]) return {};
            found = ImageHeader{uint32_t(box[2] - box[0]) + 1u, uint32_t(box[3] - box[1]) + 1u};
        } else if (name == "channels" && type == "chlist") {
            // Each channel's name is followed by its sample type, linearity, reserved bytes and sampling rates.
            constexpr size_t ChannelFields = 16;
            for (size_t channel = value_at; channel < value_at + size_t(size) && header[channel] != std::byte{0};) {
                const auto channel_name = text(channel).substr(0, text(channel).find('\0'));
                const auto last = channel_name.substr(channel_name.rfind('.') + 1u);
                alpha |= last == "A" || last == "a";
                channel += channel_name.size() + 1u + ChannelFields;
            }
        }
        at = value_at + size_t(size);
    }
    if (found) found->Alpha = alpha;
    return found;
}

// The extent of a KTX2 header, whose pixel width and height follow its identifier, format and type size.
std::optional<ImageHeader> Ktx2Header(std::span<const std::byte> header) {
    if (header.size() < 28 || SniffMimeType(header) != MimeType::KTX2) return {};
    ImageHeader read;
    std::memcpy(&read.Width, header.data() + 20, sizeof(uint32_t));
    std::memcpy(&read.Height, header.data() + 24, sizeof(uint32_t));
    return read;
}

std::expected<ImageHeader, std::string> SourceHeader(CGImageSourceRef source, std::string_view image_name) {
    const CFOwned<CFDictionaryRef> properties{source ? CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr) : nullptr};
    const auto number = [&](CFStringRef key) {
        int32_t value{0};
        if (const auto *ref = properties ? static_cast<CFNumberRef>(CFDictionaryGetValue(properties.get(), key)) : nullptr) CFNumberGetValue(ref, kCFNumberSInt32Type, &value);
        return value;
    };
    const auto width = number(kCGImagePropertyPixelWidth), height = number(kCGImagePropertyPixelHeight);
    if (width <= 0 || height <= 0) return std::unexpected{std::format("Failed to read the extent of image '{}'.", image_name)};
    const auto *alpha = properties ? static_cast<CFBooleanRef>(CFDictionaryGetValue(properties.get(), kCGImagePropertyHasAlpha)) : nullptr;
    return ImageHeader{uint32_t(width), uint32_t(height), alpha && CFBooleanGetValue(alpha)};
}
} // namespace

std::expected<ImageHeader, std::string> ReadImageHeader(std::span<const std::byte> encoded, std::string_view image_name) {
    if (const auto header = Ktx2Header(encoded)) return *header;
    if (const auto header = ExrHeader(encoded)) return *header;
    const CFOwned<CFDataRef> data{CFDataCreateWithBytesNoCopy(nullptr, reinterpret_cast<const UInt8 *>(encoded.data()), CFIndex(encoded.size()), kCFAllocatorNull)};
    const CFOwned<CGImageSourceRef> source{CGImageSourceCreateWithData(data.get(), nullptr)};
    return SourceHeader(source.get(), image_name);
}

std::expected<ImageHeader, std::string> ReadImageFileHeader(const std::filesystem::path &path, std::string_view image_name) {
    // A header past its first pages reads through ImageIO.
    std::vector<std::byte> header(64u << 10);
    std::ifstream file{path, std::ios::binary};
    file.read(reinterpret_cast<char *>(header.data()), std::streamsize(header.size()));
    header.resize(size_t(file.gcount()));
    if (const auto read = Ktx2Header(header)) return *read;
    if (const auto read = ExrHeader(header)) return *read;
    const auto &text = path.native();
    const CFOwned<CFURLRef> url{CFURLCreateFromFileSystemRepresentation(nullptr, reinterpret_cast<const UInt8 *>(text.data()), CFIndex(text.size()), false)};
    const CFOwned<CGImageSourceRef> source{CGImageSourceCreateWithURL(url.get(), nullptr)};
    return SourceHeader(source.get(), image_name);
}

std::expected<DecodedImage, std::string> DecodeImageRgba8(std::span<const std::byte> encoded, std::string_view image_name) {
    if (encoded.empty()) return std::unexpected{std::format("Image '{}' has no encoded bytes.", image_name)};
    const auto mime = SniffMimeType(encoded);
    if (mime == MimeType::WEBP) return DecodeWebpRgba8(encoded, image_name);
    if (mime == MimeType::KTX2) return DecodeKtx2Rgba8(encoded, image_name);
    // OpenEXR and AVIF decode through ImageIO.
    if (mime == MimeType::EXR || mime == MimeType::AVIF) return DecodeImageIO<DecodedImage, std::byte>(encoded, image_name);
    return DecodeStb<DecodedImage>(encoded, image_name, stbi_load_from_memory);
}

std::expected<DecodedImageF16, std::string> DecodeImageRgba16f(std::span<const std::byte> encoded, std::string_view image_name) {
    if (encoded.empty()) return std::unexpected{std::format("Image '{}' has no encoded bytes.", image_name)};
    return DecodeImageIO<DecodedImageF16, _Float16>(encoded, image_name);
}

std::optional<DecodedImageF16> DecodeExrLevelRgba16f(std::span<const std::byte> encoded, uint32_t level) {
    if (SniffMimeType(encoded) != MimeType::EXR) return {};
    axr_error_t error{};
    const OsOwned<axr_data_t> data{axr_data_create(encoded.data(), encoded.size(), &error, axr_flags_default, nullptr)};
    if (!data || level >= axr_data_get_level_count(data.get(), 0)) return {};
    const auto size = axr_data_get_level_size(data.get(), 0, level);
    // RGB, luminance and chroma channels read as RGBA, and a lone channel reads as gray, as ImageIO reads them.
    OsOwned<axr_decoder_t> decoder{axr_decoder_create_rgba(data.get(), nullptr, 0, level, axr_flags_default)};
    const uint32_t channels = decoder ? 4u : 1u;
    if (!decoder) {
        if (axr_data_get_channel_count(data.get(), 0) != 1u) return {};
        decoder.reset(axr_decoder_create(data.get(), 0, level, axr_flags_default));
        if (axr_decoder_clear_channel_list(decoder.get()) != axr_error_success || axr_decoder_append_channel(decoder.get(), 0, axr_flags_default) != axr_error_success) return {};
    }
    // Half and float samples convert as ImageIO converts them.
    const auto type = axr_decoder_get_channel_info(decoder.get(), 0).sampleType;
    if (type != axr_type_half && type != axr_type_float) return {};
    const size_t sample_bytes = axr_type_get_size(type), row_bytes = size_t(size.width) * channels * sample_bytes;
    std::vector<std::byte> pixels(row_bytes * size.height);
    const auto read = channels == 4u ? axr_decoder_read_rgba_pixels(decoder.get(), pixels.data(), row_bytes, 1.0, axr_flags_default) : axr_decoder_read_pixels(decoder.get(), pixels.data(), row_bytes, axr_flags_default);
    if (read != axr_error_success) return {};
    const CFOwned<CGColorSpaceRef> space{static_cast<CGColorSpaceRef>(channels == 4u ? axr_decoder_create_rgba_colorspace(decoder.get(), axr_flags_default, nullptr) : axr_decoder_create_colorspace(decoder.get(), axr_flags_default, nullptr))};
    if (!space) return {};
    const CFOwned<CGDataProviderRef> provider{CGDataProviderCreateWithData(nullptr, pixels.data(), pixels.size(), nullptr)};
    const CGBitmapInfo info = CGBitmapInfo(channels == 4u ? kCGImageAlphaLast : kCGImageAlphaNone) | (sample_bytes == 2u ? kCGBitmapByteOrder16Little : kCGBitmapByteOrder32Little) | kCGBitmapFloatComponents;
    const CFOwned<CGImageRef> image{CGImageCreate(size.width, size.height, 8u * sample_bytes, 8u * sample_bytes * channels, row_bytes, space.get(), info, provider.get(), nullptr, false, kCGRenderingIntentDefault)};
    if (!image) return {};
    auto converted = ConvertImage<DecodedImageF16, _Float16>(image, {});
    return converted ? std::optional{std::move(*converted)} : std::nullopt;
}

std::expected<DecodedImageF32, std::string> DecodeImageRgba32f(std::span<const std::byte> encoded, std::string_view image_name, FloatImageSamples samples) {
    if (encoded.empty()) return std::unexpected{std::format("Image '{}' has no encoded bytes.", image_name)};
    const auto mime = SniffMimeType(encoded);
    if (mime == MimeType::EXR || mime == MimeType::AVIF) return DecodeImageIO<DecodedImageF32, float>(encoded, image_name);
    const auto *data = reinterpret_cast<const stbi_uc *>(encoded.data());
    if (samples == FloatImageSamples::Automatic || mime == MimeType::HDR) {
        return DecodeStb<DecodedImageF32>(encoded, image_name, stbi_loadf_from_memory);
    }
    // stb's float loader applies a gamma to integer images.
    // An explicit source color space needs the stored samples before any transfer function.
    if (mime == MimeType::PNG && stbi_is_16_bit_from_memory(data, encoded.size())) {
        return DecodeStb<DecodedImageF32>(encoded, image_name, stbi_load_16_from_memory, [](stbi_us sample) { return float(sample) / 65535.f; });
    }
    if (mime != MimeType::WEBP && mime != MimeType::KTX2) {
        return DecodeStb<DecodedImageF32>(encoded, image_name, stbi_load_from_memory, [](stbi_uc sample) { return float(sample) / 255.f; });
    }
    const auto decoded = mime == MimeType::WEBP ? DecodeWebpRgba8(encoded, image_name) : DecodeKtx2Rgba8(encoded, image_name);
    if (!decoded) return std::unexpected{decoded.error()};
    DecodedImageF32 result{.Pixels = std::vector<float>(decoded->Pixels.size()), .Width = decoded->Width, .Height = decoded->Height};
    std::ranges::transform(decoded->Pixels, result.Pixels.begin(), [](std::byte sample) { return float(std::to_integer<uint8_t>(sample)) / 255.f; });
    return result;
}
