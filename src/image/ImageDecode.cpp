#include "image/ImageDecode.h"
#include "image/MimeType.h"

#include <Accelerate/Accelerate.h>
#include <ImageIO/ImageIO.h>
#include <format>
#include <memory>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <plutovg-stb-image.h>

#include <webp/decode.h>

namespace {
bool IsWebp(std::span<const std::byte> bytes) {
    return bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 && std::memcmp(bytes.data() + 8, "WEBP", 4) == 0;
}

std::expected<DecodedImage, std::string> DecodeWebpRgba8(std::span<const std::byte> encoded, std::string_view image_name) {
    int width{0}, height{0};
    uint8_t *pixels = WebPDecodeRGBA(reinterpret_cast<const uint8_t *>(encoded.data()), encoded.size(), &width, &height);
    if (!pixels) return std::unexpected{std::format("Failed to decode WebP image '{}'.", image_name)};

    DecodedImage decoded{.Pixels = std::vector<std::byte>(size_t(width) * size_t(height) * 4u), .Width = uint32_t(width), .Height = uint32_t(height)};
    std::memcpy(decoded.Pixels.data(), pixels, decoded.Pixels.size());
    WebPFree(pixels);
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

// OpenEXR and AVIF decode through ImageIO.
bool DecodesThroughImageIO(std::span<const std::byte> encoded) {
    const auto mime = SniffMimeType(encoded);
    return mime == MimeType::EXR || mime == MimeType::AVIF;
}

struct CFReleaser {
    void operator()(CFTypeRef ref) const { CFRelease(ref); }
};
template<typename T> using CFOwned = std::unique_ptr<std::remove_pointer_t<T>, CFReleaser>;

// Decodes the first image straight into RGBA rows of Pixel components with unassociated alpha.
// Color values stay in the image's own RGB color space.
// An image of another color model converts to sRGB, or to extended linear sRGB for float components.
template<typename Result, typename Pixel>
std::expected<Result, std::string> DecodeImageIO(std::span<const std::byte> encoded, std::string_view image_name) {
    const CFOwned<CFDataRef> data{CFDataCreateWithBytesNoCopy(nullptr, reinterpret_cast<const UInt8 *>(encoded.data()), CFIndex(encoded.size()), kCFAllocatorNull)};
    const void *keys[]{kCGImageSourceShouldAllowFloat, kCGImageSourceShouldCache};
    const void *values[]{kCFBooleanTrue, kCFBooleanFalse};
    const CFOwned<CFDictionaryRef> options{CFDictionaryCreate(nullptr, keys, values, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)};
    const CFOwned<CGImageSourceRef> source{CGImageSourceCreateWithData(data.get(), options.get())};
    const CFOwned<CGImageRef> image{source ? CGImageSourceCreateImageAtIndex(source.get(), 0, options.get()) : nullptr};
    if (!image) return std::unexpected{std::format("Failed to decode image '{}'.", image_name)};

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

template<typename Result, typename Pixel>
std::expected<Result, std::string> DecodeImage(std::string_view image_name, auto &&load) {
    int width{0}, height{0}, channels{0};
    void *pixels = load(&width, &height, &channels);
    if (!pixels) return std::unexpected{std::format("Failed to decode image '{}': {}", image_name, StbiFailureReasonOrUnknown())};

    if (auto valid = ValidateDimensions(width, height, image_name); !valid) {
        stbi_image_free(pixels);
        return std::unexpected{std::move(valid.error())};
    }

    Result decoded{.Pixels = std::vector<Pixel>(size_t(width) * size_t(height) * 4u), .Width = uint32_t(width), .Height = uint32_t(height)};
    std::memcpy(decoded.Pixels.data(), pixels, decoded.Pixels.size() * sizeof(Pixel));
    stbi_image_free(pixels);
    return decoded;
}
} // namespace

std::expected<DecodedImage, std::string> DecodeImageRgba8(std::span<const std::byte> encoded, std::string_view image_name) {
    if (encoded.empty()) return std::unexpected{std::format("Image '{}' has no encoded bytes.", image_name)};
    if (IsWebp(encoded)) return DecodeWebpRgba8(encoded, image_name);
    if (DecodesThroughImageIO(encoded)) return DecodeImageIO<DecodedImage, std::byte>(encoded, image_name);
    return DecodeImage<DecodedImage, std::byte>(image_name, [&](int *w, int *h, int *c) -> void * {
        return stbi_load_from_memory(reinterpret_cast<const stbi_uc *>(encoded.data()), encoded.size(), w, h, c, 4);
    });
}

std::expected<DecodedImageF16, std::string> DecodeImageRgba16f(std::span<const std::byte> encoded, std::string_view image_name) {
    if (encoded.empty()) return std::unexpected{std::format("Image '{}' has no encoded bytes.", image_name)};
    return DecodeImageIO<DecodedImageF16, _Float16>(encoded, image_name);
}

std::expected<DecodedImageF32, std::string> DecodeImageRgba32f(std::span<const std::byte> encoded, std::string_view image_name) {
    if (encoded.empty()) return std::unexpected{std::format("Image '{}' has no encoded bytes.", image_name)};
    if (DecodesThroughImageIO(encoded)) return DecodeImageIO<DecodedImageF32, float>(encoded, image_name);
    return DecodeImage<DecodedImageF32, float>(image_name, [&](int *w, int *h, int *c) -> void * {
        return stbi_loadf_from_memory(reinterpret_cast<const stbi_uc *>(encoded.data()), encoded.size(), w, h, c, 4);
    });
}
