#include "image/ImageDecode.h"
#include "CFOwned.h"
#include "image/ImageEncode.h"
#include "image/MimeType.h"

#include <Accelerate/Accelerate.h>
#include <AppleEXR.h>
#include <format>
#include <fstream>
#include <ranges>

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

// Transcode only the first KTX2 level to RGBA.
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

template<typename Decoded> vImage_Buffer BufferOf(Decoded &image) { return {.data = image.Pixels.data(), .height = image.Height, .width = image.Width, .rowBytes = image.Width * 4u * sizeof(image.Pixels[0])}; }

// Return straight-alpha RGBA rows in the source RGB space.
// Convert other color models to sRGB or, for float components, extended linear sRGB.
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
    auto buffer = BufferOf(decoded);
    if (const auto error = vImageBuffer_InitWithCGImage(&buffer, &format, nullptr, image.get(), kvImageNoAllocate); error != kvImageNoError) {
        return std::unexpected{std::format("Failed to convert image '{}' to RGBA (vImage error {}).", image_name, error)};
    }
    return decoded;
}

// Hold the decoded pixels, or return null if they do not decode, as an image source only finds that out when it draws them, in black.
CFOwned<CGImageRef> Decoded(CGImageRef image) {
    const CFOwned<CFDataRef> pixels{CGDataProviderCopyData(CGImageGetDataProvider(image))};
    if (!pixels) return nullptr;
    const CFOwned<CGDataProviderRef> provider{CGDataProviderCreateWithCFData(pixels.get())};
    return CFOwned<CGImageRef>{CGImageCreate(CGImageGetWidth(image), CGImageGetHeight(image), CGImageGetBitsPerComponent(image), CGImageGetBitsPerPixel(image), CGImageGetBytesPerRow(image), CGImageGetColorSpace(image), CGImageGetBitmapInfo(image), provider.get(), CGImageGetDecode(image), false, CGImageGetRenderingIntent(image))};
}
CFOwned<CGImageRef> Drawn(CGImageRef image, CGColorSpaceRef space, size_t component_bits, CGBitmapInfo components) {
    const auto width = CGImageGetWidth(image), height = CGImageGetHeight(image);
    const CFOwned<CGContextRef> context{CGBitmapContextCreate(nullptr, width, height, component_bits, 0, space, CGBitmapInfo(kCGImageAlphaPremultipliedLast) | components)};
    if (!context) return nullptr;
    CGContextSetBlendMode(context.get(), kCGBlendModeCopy);
    CGContextDrawImage(context.get(), CGRectMake(0, 0, width, height), image);
    return CFOwned<CGImageRef>{CGBitmapContextCreateImage(context.get())};
}

enum class PhotoRange { Stored,
                        Standard, // Map the HLG or PQ range of an HDR photo to the standard range
                        Linear };
template<typename Result, typename Pixel>
std::expected<Result, std::string> DecodeImageIO(std::span<const std::byte> encoded, std::string_view image_name, PhotoRange range = PhotoRange::Stored) {
    const CFOwned<CFDataRef> data{CFDataCreateWithBytesNoCopy(nullptr, reinterpret_cast<const UInt8 *>(encoded.data()), CFIndex(encoded.size()), kCFAllocatorNull)};
    const void *keys[]{kCGImageSourceShouldAllowFloat, kCGImageSourceShouldCache, kCGImageSourceDecodeRequest};
    const void *values[]{kCFBooleanTrue, kCFBooleanFalse, kCGImageSourceDecodeToSDR};
    const CFOwned<CFDictionaryRef> options{CFDictionaryCreate(nullptr, keys, values, range == PhotoRange::Standard ? 3 : 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)};
    const CFOwned<CGImageSourceRef> source{CGImageSourceCreateWithData(data.get(), options.get())};
    CFOwned<CGImageRef> image{source ? CGImageSourceCreateImageAtIndex(source.get(), CGImageSourceGetPrimaryImageIndex(source.get()), options.get()) : nullptr};
    if (image) image = Decoded(image.get());
    // vImage converts neither HLG and PQ colors nor the packed 10-bit pixels of deep photos.
    if (image && range == PhotoRange::Linear) {
        image = Drawn(image.get(), CFOwned<CGColorSpaceRef>{CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB)}.get(), 32, CGBitmapInfo(kCGBitmapFloatComponents) | kCGBitmapByteOrder32Little);
    } else if (image && CGImageGetPixelFormatInfo(image.get()) != kCGImagePixelFormatPacked) {
        image = Drawn(image.get(), CGImageGetColorSpace(image.get()), 16, kCGBitmapByteOrder16Little);
    }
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
// Read the data window and detect alpha after stripping layer prefixes.
// Each OpenEXR attribute contains a name, type, byte count and value.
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

std::optional<ImageHeader> Ktx2Header(std::span<const std::byte> header) {
    if (header.size() < 28 || SniffMimeType(header) != MimeType::KTX2) return {};
    ImageHeader read;
    std::memcpy(&read.Width, header.data() + 20, sizeof(uint32_t));
    std::memcpy(&read.Height, header.data() + 24, sizeof(uint32_t));
    return read;
}

// The dictionary's value if it is of the type, or null
template<typename T> T ValueOf(CFDictionaryRef dictionary, CFStringRef key, CFTypeID type) {
    const auto *value = dictionary ? CFDictionaryGetValue(dictionary, key) : nullptr;
    return value && CFGetTypeID(value) == type ? static_cast<T>(value) : nullptr;
}
int32_t NumberOf(CFDictionaryRef dictionary, CFStringRef key) {
    int32_t value{0};
    if (const auto *number = ValueOf<CFNumberRef>(dictionary, key, CFNumberGetTypeID())) CFNumberGetValue(number, kCFNumberSInt32Type, &value);
    return value;
}

// Use only the 35 mm equivalent focal length. The metadata's sensor resolution describes the camera's pixels, and programs that resize a photo leave it as it was.
// The focal length describes the camera's whole frame, so exclude crops and panoramas: a shape that differs from the one the metadata states, or from every frame between 5:4 and 16:9.
float PhotoFieldOfView(CFDictionaryRef properties, int32_t width, int32_t height) {
    const auto *exif = ValueOf<CFDictionaryRef>(properties, kCGImagePropertyExifDictionary, CFDictionaryGetTypeID());
    const auto focal_length = NumberOf(exif, kCGImagePropertyExifFocalLenIn35mmFilm);
    const auto stated_width = NumberOf(exif, kCGImagePropertyExifPixelXDimension), stated_height = NumberOf(exif, kCGImagePropertyExifPixelYDimension);
    const auto shape = [](int32_t w, int32_t h) { return float(std::max(w, h)) / float(std::min(w, h)); };
    constexpr float Tolerance{.01f};
    const float held = shape(width, height), stated = stated_width > 0 && stated_height > 0 ? shape(stated_width, stated_height) : held;
    const bool whole = std::abs(stated / held - 1.f) < Tolerance && held > 5.f / 4.f - Tolerance && held < 16.f / 9.f + Tolerance;
    return focal_length > 0 && whole ? FilmFieldOfView(float(focal_length), float(width) / float(height)) : 0.f;
}

constexpr bool ExchangesAxes(uint32_t orientation) { return orientation >= 5u; }

std::expected<ImageHeader, std::string> SourceHeader(CGImageSourceRef source, std::string_view image_name, bool upright) {
    const CFOwned<CFDictionaryRef> properties{source ? CGImageSourceCopyPropertiesAtIndex(source, CGImageSourceGetPrimaryImageIndex(source), nullptr) : nullptr};
    auto width = NumberOf(properties.get(), kCGImagePropertyPixelWidth), height = NumberOf(properties.get(), kCGImagePropertyPixelHeight);
    if (width <= 0 || height <= 0) return std::unexpected{std::format("Failed to read the extent of image '{}'.", image_name)};
    const auto *alpha = ValueOf<CFBooleanRef>(properties.get(), kCGImagePropertyHasAlpha, CFBooleanGetTypeID());
    const auto stated = NumberOf(properties.get(), kCGImagePropertyOrientation);
    const uint32_t orientation = stated >= 1 && stated <= 8 ? uint32_t(stated) : 1u;
    if (upright && ExchangesAxes(orientation)) std::swap(width, height);
    return ImageHeader{uint32_t(width), uint32_t(height), alpha && CFBooleanGetValue(alpha), PhotoFieldOfView(properties.get(), width, height), orientation};
}

// An orientation is quarter turns counterclockwise, and then a mirror image for 2, 4, 5 and 7.
template<typename Decoded> void Turn(Decoded &image, uint32_t orientation) {
    if (orientation == 1u) return;
    using Pixel = std::array<typename decltype(image.Pixels)::value_type, 4>;
    constexpr std::array<uint8_t, 9> QuarterTurns{0, 0, 0, 2, 2, 3, 3, 1, 1};
    const bool exchanged = ExchangesAxes(orientation);
    Decoded upright{.Pixels = decltype(image.Pixels)(image.Pixels.size()), .Width = exchanged ? image.Height : image.Width, .Height = exchanged ? image.Width : image.Height};
    const auto stored = BufferOf(image), turned = BufferOf(upright);
    const auto rotate = [&] {
        if constexpr (std::same_as<Decoded, DecodedImage>) return vImageRotate90_ARGB8888(&stored, &turned, QuarterTurns[orientation], Pixel_8888{}, kvImageNoFlags);
        else return vImageRotate90_ARGBFFFF(&stored, &turned, QuarterTurns[orientation], Pixel_FFFF{}, kvImageNoFlags);
    };
    if (rotate() != kvImageNoError) throw std::bad_alloc{};
    if (orientation == 2u || orientation == 4u || orientation == 5u || orientation == 7u) {
        for (uint32_t y = 0; y < upright.Height; ++y) std::ranges::reverse(std::span{reinterpret_cast<Pixel *>(upright.Pixels.data()) + size_t(y) * upright.Width, upright.Width});
    }
    image = std::move(upright);
}
template<typename Decoded> std::expected<Decoded, std::string> Upright(std::expected<Decoded, std::string> decoded, std::span<const std::byte> encoded, std::string_view image_name) {
    if (decoded) {
        if (const auto header = ReadImageHeader(encoded, image_name)) Turn(*decoded, header->Orientation);
    }
    return decoded;
}
} // namespace

std::expected<ImageHeader, std::string> ReadImageHeader(std::span<const std::byte> encoded, std::string_view image_name, bool upright) {
    if (const auto header = Ktx2Header(encoded)) return *header;
    if (const auto header = ExrHeader(encoded)) return *header;
    const CFOwned<CFDataRef> data{CFDataCreateWithBytesNoCopy(nullptr, reinterpret_cast<const UInt8 *>(encoded.data()), CFIndex(encoded.size()), kCFAllocatorNull)};
    const CFOwned<CGImageSourceRef> source{CGImageSourceCreateWithData(data.get(), nullptr)};
    return SourceHeader(source.get(), image_name, upright);
}

std::expected<ImageHeader, std::string> ReadImageFileHeader(const std::filesystem::path &path, std::string_view image_name, bool upright) {
    // Use ImageIO for headers larger than the initial read.
    std::vector<std::byte> header(64u << 10);
    std::ifstream file{path, std::ios::binary};
    file.read(reinterpret_cast<char *>(header.data()), std::streamsize(header.size()));
    header.resize(size_t(file.gcount()));
    if (const auto read = Ktx2Header(header)) return *read;
    if (const auto read = ExrHeader(header)) return *read;
    const auto &text = path.native();
    const CFOwned<CFURLRef> url{CFURLCreateFromFileSystemRepresentation(nullptr, reinterpret_cast<const UInt8 *>(text.data()), CFIndex(text.size()), false)};
    const CFOwned<CGImageSourceRef> source{CGImageSourceCreateWithURL(url.get(), nullptr)};
    return SourceHeader(source.get(), image_name, upright);
}

std::expected<DecodedImage, std::string> DecodeImageRgba8(std::span<const std::byte> encoded, std::string_view image_name, bool upright) {
    if (upright) return Upright(DecodeImageRgba8(encoded, image_name), encoded, image_name);
    if (encoded.empty()) return std::unexpected{std::format("Image '{}' has no encoded bytes.", image_name)};
    const auto mime = SniffMimeType(encoded);
    if (mime == MimeType::WEBP) return DecodeWebpRgba8(encoded, image_name);
    if (mime == MimeType::KTX2) return DecodeKtx2Rgba8(encoded, image_name);
    if (mime == MimeType::EXR) return DecodeImageIO<DecodedImage, std::byte>(encoded, image_name);
    if (mime == MimeType::AVIF || mime == MimeType::HEIF) return DecodeImageIO<DecodedImage, std::byte>(encoded, image_name, PhotoRange::Standard);
    return DecodeStb<DecodedImage>(encoded, image_name, stbi_load_from_memory);
}

std::expected<DecodedImageF16, std::string> DecodeImageRgba16f(std::span<const std::byte> encoded, std::string_view image_name) {
    if (encoded.empty()) return std::unexpected{std::format("Image '{}' has no encoded bytes.", image_name)};
    return DecodeImageIO<DecodedImageF16, _Float16>(encoded, image_name);
}

std::optional<DecodedImageF16> DecodeExrLevelRgba16f(std::span<const std::byte> encoded, uint32_t level, const char *layer) {
    if (SniffMimeType(encoded) != MimeType::EXR) return {};
    axr_error_t error{};
    const OsOwned<axr_data_t> data{axr_data_create(encoded.data(), encoded.size(), &error, axr_flags_default, nullptr)};
    if (!data || level >= axr_data_get_level_count(data.get(), 0)) return {};
    const auto size = axr_data_get_level_size(data.get(), 0, level);
    // Match ImageIO by mapping RGB and luminance/chroma to RGBA and single channels to gray.
    OsOwned<axr_decoder_t> decoder{axr_decoder_create_rgba(data.get(), layer, 0, level, axr_flags_default)};
    if (!decoder) {
        if (layer || axr_data_get_channel_count(data.get(), 0) != 1u) return {};
        decoder.reset(axr_decoder_create(data.get(), 0, level, axr_flags_default));
        if (axr_decoder_clear_channel_list(decoder.get()) != axr_error_success || axr_decoder_append_channel(decoder.get(), 0, axr_flags_default) != axr_error_success) return {};
    }
    // Read gray, with or without alpha, as it is stored: AppleEXR's RGBA read of it fails or returns other values (macOS 27.2).
    const uint32_t stored = axr_decoder_get_channel_count(decoder.get()), channels = stored > 2u ? 4u : stored;
    const auto type = axr_decoder_get_channel_info(decoder.get(), 0).sampleType;
    if (type != axr_type_half && type != axr_type_float) return {};
    if (channels == 2u && (axr_decoder_get_channel_info(decoder.get(), 1).sampleType != type || axr_decoder_get_channel_info(decoder.get(), 1).channelType != axr_channel_type_alpha)) return {};
    const size_t sample_bytes = axr_type_get_size(type), row_bytes = size_t(size.width) * channels * sample_bytes;
    std::vector<std::byte> pixels(row_bytes * size.height);
    const auto read = channels == 4u ? axr_decoder_read_rgba_pixels(decoder.get(), pixels.data(), row_bytes, 1.0, axr_flags_default) : axr_decoder_read_pixels(decoder.get(), pixels.data(), row_bytes, axr_flags_default);
    if (read != axr_error_success) return {};
    const CFOwned<CGColorSpaceRef> space{static_cast<CGColorSpaceRef>(channels == 4u ? axr_decoder_create_rgba_colorspace(decoder.get(), axr_flags_default, nullptr) : axr_decoder_create_colorspace(decoder.get(), axr_flags_default, nullptr))};
    if (!space) return {};
    const CFOwned<CGDataProviderRef> provider{CGDataProviderCreateWithData(nullptr, pixels.data(), pixels.size(), nullptr)};
    const CGBitmapInfo info = CGBitmapInfo(channels == 1u ? kCGImageAlphaNone : kCGImageAlphaLast) | (sample_bytes == 2u ? kCGBitmapByteOrder16Little : kCGBitmapByteOrder32Little) | kCGBitmapFloatComponents;
    const CFOwned<CGImageRef> image{CGImageCreate(size.width, size.height, 8u * sample_bytes, 8u * sample_bytes * channels, row_bytes, space.get(), info, provider.get(), nullptr, false, kCGRenderingIntentDefault)};
    if (!image) return {};
    auto converted = ConvertImage<DecodedImageF16, _Float16>(image, {});
    return converted ? std::optional{std::move(*converted)} : std::nullopt;
}

std::expected<DecodedImageF32, std::string> DecodeImageRgba32f(std::span<const std::byte> encoded, std::string_view image_name, FloatImageSamples samples, bool upright) {
    if (upright) return Upright(DecodeImageRgba32f(encoded, image_name, samples), encoded, image_name);
    if (encoded.empty()) return std::unexpected{std::format("Image '{}' has no encoded bytes.", image_name)};
    const auto mime = SniffMimeType(encoded);
    if (mime == MimeType::EXR) return DecodeImageIO<DecodedImageF32, float>(encoded, image_name);
    if (mime == MimeType::AVIF || mime == MimeType::HEIF) return DecodeImageIO<DecodedImageF32, float>(encoded, image_name, samples == FloatImageSamples::Automatic ? PhotoRange::Linear : PhotoRange::Stored);
    // stb reads neither format.
    if (mime == MimeType::WEBP || mime == MimeType::KTX2) {
        return DecodeImageRgba8(encoded, image_name).transform([&](const DecodedImage &decoded) {
            const auto stored = decoded.Pixels | std::views::transform([](std::byte sample) { return float(std::to_integer<uint8_t>(sample)) / 255.f; });
            return DecodedImageF32{samples == FloatImageSamples::Automatic ? LinearFloats(decoded.Pixels) : std::vector<float>{std::from_range, stored}, decoded.Width, decoded.Height};
        });
    }
    const auto *data = reinterpret_cast<const stbi_uc *>(encoded.data());
    if (samples == FloatImageSamples::Automatic || mime == MimeType::HDR) {
        return DecodeStb<DecodedImageF32>(encoded, image_name, stbi_loadf_from_memory);
    }
    // Read stored samples before applying an explicit color transfer because stb's float loader applies gamma to integer images.
    if (mime == MimeType::PNG && stbi_is_16_bit_from_memory(data, encoded.size())) {
        return DecodeStb<DecodedImageF32>(encoded, image_name, stbi_load_16_from_memory, [](stbi_us sample) { return float(sample) / 65535.f; });
    }
    return DecodeStb<DecodedImageF32>(encoded, image_name, stbi_load_from_memory, [](stbi_uc sample) { return float(sample) / 255.f; });
}
