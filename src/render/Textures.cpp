#include "render/Textures.h"
#include "metal/AutoreleaseScope.h"

#include "File.h"
#include "Parallel.h"
#include "Variant.h"
#include "gpu/Bc6hEncodePushConstants.h"
#include "gpu/CubeFacePushConstants.h"
#include "gpu/PrefilterPushConstants.h"
#include "image/ImageDecode.h"
#include "materialx/Library.h"
#include "metal/Command.h"
#include "metal/MetalCpp.h"
#include "metal/Mipmaps.h"
#include "metal/PassChain.h"
#include "numeric/VectorMath.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/HdriRefs.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "render/MaterialTextureSchema.h"
#include "render/Pipelines.h"

#include "project/Assets.h"
#include "state/Registry.h"
#include <array>
#include <basisu_transcoder.h>
#include <bit>
#include <cmath>
#include <format>
#include <mutex>
#include <ranges>
#include <variant>

namespace {
NS::SharedPtr<MTL::SamplerState> MakeLinearSampler(const mtl::Context &ctx, MTL::SamplerAddressMode address_mode) {
    return mtl::CreateSampler(ctx, MTL::SamplerMinMagFilterLinear, MTL::SamplerMipFilterLinear, address_mode);
}

MTL::SamplerAddressMode ToAddressMode(TextureWrap wrap) {
    switch (wrap) {
        case TextureWrap::ClampToEdge: return MTL::SamplerAddressModeClampToEdge;
        case TextureWrap::ClampToBlack: return MTL::SamplerAddressModeClampToZero;
        case TextureWrap::MirroredRepeat: return MTL::SamplerAddressModeMirrorRepeat;
        case TextureWrap::Repeat: return MTL::SamplerAddressModeRepeat;
    }
    std::unreachable();
}
MTL::SamplerMinMagFilter ToMinMagFilter(TextureFilter filter) { return filter == TextureFilter::Nearest ? MTL::SamplerMinMagFilterNearest : MTL::SamplerMinMagFilterLinear; }
MTL::SamplerMipFilter ToMipFilter(MipFilter filter) {
    switch (filter) {
        case MipFilter::None: return MTL::SamplerMipFilterNotMipmapped;
        case MipFilter::Nearest: return MTL::SamplerMipFilterNearest;
        case MipFilter::Linear: return MTL::SamplerMipFilterLinear;
    }
    std::unreachable();
}

// The pixel format of the other encoding of a format that has an sRGB form.
std::optional<MTL::PixelFormat> OtherEncoding(MTL::PixelFormat format) {
    switch (format) {
        case MTL::PixelFormatRGBA8Unorm: return MTL::PixelFormatRGBA8Unorm_sRGB;
        case MTL::PixelFormatRGBA8Unorm_sRGB: return MTL::PixelFormatRGBA8Unorm;
        case MTL::PixelFormatBC7_RGBAUnorm: return MTL::PixelFormatBC7_RGBAUnorm_sRGB;
        case MTL::PixelFormatBC7_RGBAUnorm_sRGB: return MTL::PixelFormatBC7_RGBAUnorm;
        default: return {};
    }
}

vec3 CubemapFaceDirection(uint32_t face, float u, float v) {
    switch (face) {
        case 0: return Normalize(vec3{1.f, -v, -u}); // +X
        case 1: return Normalize(vec3{-1.f, -v, u}); // -X
        case 2: return Normalize(vec3{u, 1.f, v}); // +Y
        case 3: return Normalize(vec3{u, -1.f, -v}); // -Y
        case 4: return Normalize(vec3{u, -v, 1.f}); // +Z
        default: return Normalize(vec3{-u, -v, -1.f}); // -Z
    }
}

// EXT_lights_image_based Appendix B (Romain Guy) irradiance reconstruction constants.
vec3 EvaluateIrradianceSH(const std::array<vec3, 9> &l, vec3 n) {
    static constexpr float c0{0.886227f}, c1{1.023327f}, c2{0.858086f}, c3{0.247708f}, c4{0.429043f};
    const vec3 irradiance =
        c0 * l[0] -
        c1 * n.y * l[1] +
        c1 * n.z * l[2] -
        c1 * n.x * l[3] +
        c2 * n.x * n.y * l[4] -
        c2 * n.y * n.z * l[5] +
        c3 * (3.f * n.z * n.z - 1.f) * l[6] -
        c2 * n.x * n.z * l[7] +
        c4 * (n.x * n.x - n.y * n.y) * l[8];
    return Max(irradiance, vec3{0});
}

using CubemapMipFacesF32 = std::array<DecodedImageF32, 6>;

CubemapMipFacesF32 BuildDiffuseCubemapFromIrradiance(const std::array<vec3, 9> &coefficients, uint32_t size = 32u) {
    CubemapMipFacesF32 mip{};
    for (uint32_t face = 0; face < 6u; ++face) {
        auto &image = mip[face];
        image.Width = size;
        image.Height = size;
        image.Pixels.resize(size * size * 4, 1.f);
        for (uint32_t y = 0; y < size; ++y) {
            for (uint32_t x = 0; x < size; ++x) {
                const auto u = 2.f * (x + 0.5f) / float(size) - 1.f;
                const auto v = 2.f * (y + 0.5f) / float(size) - 1.f;
                const auto rgb = EvaluateIrradianceSH(coefficients, CubemapFaceDirection(face, u, v));
                const auto offset = (size_t(y) * size + x) * 4u;
                image.Pixels[offset + 0] = rgb.x;
                image.Pixels[offset + 1] = rgb.y;
                image.Pixels[offset + 2] = rgb.z;
                image.Pixels[offset + 3] = 1.f;
            }
        }
    }
    return mip;
}

// Binds the cube at a new cube sampler slot.
CubemapEntry BindCube(const mtl::Context &ctx, mtl::BindlessSet &slots, mtl::Texture image) {
    auto sampler = MakeLinearSampler(ctx, MTL::SamplerAddressModeClampToEdge);
    const auto slot = slots.Allocate(SlotType::CubeSampler);
    slots.SetSampler({SlotType::CubeSampler, slot}, *image, sampler.get());
    return {.Image = std::move(image), .Sampler = std::move(sampler), .SamplerSlot = slot};
}
// Uploads square faces whose size halves at each level from the first.
CubemapEntry CreateCubemapEntryFromMipFacesF32(const mtl::Context &ctx, mtl::BindlessSet &slots, std::span<const CubemapMipFacesF32> mip_faces) {
    const uint32_t base_size = mip_faces.front()[0].Width;
    auto image = mtl::CreateTextureCube(ctx, MTL::PixelFormatRGBA16Float, base_size, MTL::TextureUsageShaderRead, uint32_t(mip_faces.size()));

    // The cube holds half floats, so each value clamps to the largest finite half.
    std::vector<_Float16> halves;
    for (uint32_t mip = 0; mip < mip_faces.size(); ++mip) {
        const uint32_t size = std::max(1u, base_size >> mip);
        for (uint32_t face = 0; face < 6u; ++face) {
            const auto &src = mip_faces[mip][face].Pixels;
            halves.resize(src.size());
            std::ranges::transform(src, halves.begin(), [](float value) { return _Float16(std::min(value, 65504.f)); });
            mtl::Upload(image, mip, std::as_bytes(std::span{halves}), size * 4u * sizeof(_Float16), face);
        }
    }

    return BindCube(ctx, slots, std::move(image));
}
// Cubemaps of the faces, with the diffuse irradiance from the coefficients or else the last specular level.
EnvironmentPrefiltered CreateEnvironment(const mtl::Context &ctx, mtl::BindlessSet &slots, std::span<const CubemapMipFacesF32> specular_mips, const std::optional<std::array<vec3, 9>> &irradiance, std::string name) {
    const CubemapMipFacesF32 diffuse = irradiance ? BuildDiffuseCubemapFromIrradiance(*irradiance) : specular_mips.back();
    return {
        .DiffuseEnv = CreateCubemapEntryFromMipFacesF32(ctx, slots, std::span{&diffuse, 1u}),
        .SpecularEnv = CreateCubemapEntryFromMipFacesF32(ctx, slots, specular_mips),
        .Name = std::move(name),
    };
}

struct KtxFormatPair {
    MTL::PixelFormat Format;
    basist::transcoder_texture_format BasisFmt;
};

KtxFormatPair SelectKtx2Format(const mtl::Context &ctx, bool srgb) {
    if (ctx.Device->supportsBCTextureCompression()) {
        return {srgb ? MTL::PixelFormatBC7_RGBAUnorm_sRGB : MTL::PixelFormatBC7_RGBAUnorm, basist::transcoder_texture_format::cTFBC7_RGBA};
    }
    return {srgb ? MTL::PixelFormatRGBA8Unorm_sRGB : MTL::PixelFormatRGBA8Unorm, basist::transcoder_texture_format::cTFRGBA32};
}

// The textures take the GPU's working set over this divisor.
// A large ray-traced scene holds a third of the working set outside its textures, which the other half holds one and a half times over.
constexpr uint64_t TextureBudgetDivisor = 2;
// The bytes of the compressed textures' sources and blocks a materialization pass gathers before it commits them.
constexpr uint64_t StagedBytesPerSubmit = 256u << 20;

// The bytes of a level's BC6H blocks, one per four by four texels.
uint64_t BlockBytes(uint32_t width, uint32_t height) { return uint64_t((width + 3u) / 4u) * ((height + 3u) / 4u) * 16u; }

// The mip chain of a texture that a materialization pass fills from its first level, and the texture whose BC6H blocks it encodes from the chain, if any.
struct PendingTexture {
    mtl::Texture Source;
    mtl::MipChain Chain;
    MTL::Texture *Compressed{};
    mtl::ResidentBuffer Blocks;
};
// The textures of a materialization pass that fill on the GPU, which each command fills a level at a time across them.
// The textures of the running command stay held until it completes.
struct TextureUploadBatch {
    const mtl::Context &Ctx;
    const mtl::ComputePipeline &Downsample, &Encode;
    std::vector<PendingTexture> Pending, Running;
    uint64_t RunningSerial{0};
    // The bytes of the pending sources and blocks of compressed textures.
    uint64_t StagedBytes{0};
};

// Commits a command that fills the pending mip chains, then encodes and copies the blocks of the compressed textures.
// Returns once the command committed before it completes, so the batch holds the textures of two commands at most.
void SubmitTextureUploadBatch(TextureUploadBatch &batch) {
    if (batch.Pending.empty()) return;
    const mtl::AutoreleaseScope native_scope;
    auto command = batch.Ctx.Begin();
    {
        const auto compute = command.BeginCompute();
        size_t levels = 0;
        for (const auto &pending : batch.Pending) levels = std::max(levels, pending.Chain.Levels.size());
        for (uint32_t mip = 1; mip < levels; ++mip) {
            for (const auto &pending : batch.Pending) {
                if (mip < pending.Chain.Levels.size()) mtl::RecordMipLevel(compute, batch.Downsample, pending.Chain, mip);
            }
            mtl::ComputeBarrier(compute);
        }
        const auto each_level = [&](auto &&f) {
            for (const auto &pending : batch.Pending) {
                if (!pending.Compressed) continue;
                uint64_t offset = 0;
                for (uint32_t mip = 0; mip < pending.Chain.Levels.size(); ++mip) {
                    const auto extent = pending.Chain.Levels[mip].Extent;
                    f(pending, mip, extent, offset);
                    offset += BlockBytes(extent.Width, extent.Height);
                }
            }
        };
        each_level([&](const PendingTexture &pending, uint32_t mip, mtl::Extent2D extent, uint64_t offset) {
            const auto blocks = extent.Blocks(4u);
            batch.Encode.Bind(compute);
            compute.Cmd->SetTexture(*pending.Chain.Levels[mip], 0);
            compute.Cmd->SetBuffer(*pending.Blocks, offset, 0);
            compute.Cmd->SetBytes(Bc6hEncodePushConstants{.Signed = pending.Compressed->pixelFormat() == MTL::PixelFormatBC6H_RGBFloat}, 1);
            compute->dispatchThreads(MTL::Size(blocks.Width, blocks.Height, 1), MTL::Size(8, 8, 1));
        });
        mtl::ComputeBarrier(compute);
        each_level([&](const PendingTexture &pending, uint32_t mip, mtl::Extent2D extent, uint64_t offset) {
            const uint32_t row = extent.Blocks(4u).Width * 16u;
            compute->copyFromBuffer(*pending.Blocks, offset, row, BlockBytes(extent.Width, extent.Height), MTL::Size(extent.Width, extent.Height, 1), pending.Compressed, 0, mip, MTL::Origin(0, 0, 0));
        });
        compute->endEncoding();
    }
    const auto serial = batch.Ctx.Commit(std::move(command));
    if (!batch.Running.empty()) (void)batch.Ctx.Wait(batch.RunningSerial);
    batch.Running = std::exchange(batch.Pending, {});
    batch.RunningSerial = serial;
    batch.StagedBytes = 0;
}
// Commits the pending textures and completes every fill before immediate readback and binding.
void FinishTextureUploadBatch(TextureUploadBatch &batch) {
    SubmitTextureUploadBatch(batch);
    if (!batch.Running.empty()) (void)batch.Ctx.Wait(batch.RunningSerial);
    batch.Running.clear();
}
} // namespace

float ClampMaxAnisotropy(float requested) { return std::clamp(requested, 1.f, MaxSamplerAnisotropy); }

void BuildSamplers(const mtl::Context &ctx, mtl::BindlessSet &slots, TextureStore &textures, float max_anisotropy) {
    textures.Samplers.clear();
    textures.Samplers.reserve(SamplerStates);
    for (uint32_t bits = 0; bits < SamplerStates; ++bits) {
        const auto sampling = UnpackSampling(uint16_t(bits));
        // Anisotropic filtering applies across mip levels.
        const bool anisotropic = sampling.Mip != MipFilter::None && max_anisotropy > 1.f;
        auto sampler = mtl::CreateSampler(ctx, {
                                                   ToMinMagFilter(sampling.MinFilter),
                                                   ToMinMagFilter(sampling.MagFilter),
                                                   ToMipFilter(sampling.Mip),
                                                   ToAddressMode(sampling.WrapS),
                                                   ToAddressMode(sampling.WrapT),
                                                   MTL::SamplerAddressModeRepeat,
                                                   anisotropic ? max_anisotropy : 1.f,
                                               });
        slots.SetSamplerState(bits, sampler.get());
        textures.Samplers.emplace_back(std::move(sampler));
    }
}

namespace {
void ReleaseCubeSlots(mtl::BindlessSet &slots, const EnvironmentPrefiltered &environment) {
    slots.Release({SlotType::CubeSampler, environment.DiffuseEnv.SamplerSlot});
    slots.Release({SlotType::CubeSampler, environment.SpecularEnv.SamplerSlot});
}
void ReleaseImportedSlots(mtl::BindlessSet &slots, const EnvironmentStore &environments) {
    for (const auto &[_, imported] : environments.Imported) {
        if (imported) ReleaseCubeSlots(slots, *imported);
    }
}
} // namespace

void ResetImportedEnvironments(state::Registry &r) {
    auto &environments = r.Resources.get<EnvironmentStore>();
    ReleaseImportedSlots(r.Resources.get<mtl::BindlessSet>(), environments);
    environments.Imported.clear();
}

void ReleaseOrphanEnvironments(state::Registry &r) {
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    const auto lights = r.view<const ImageLight>();
    std::erase_if(r.Resources.get<EnvironmentStore>().Imported, [&](const auto &entry) {
        if (std::ranges::any_of(lights, [&](state::Entity e) { return r.get<const ImageLight>(e).Source == entry.first; })) return false;
        if (entry.second) ReleaseCubeSlots(slots, *entry.second);
        return true;
    });
}

const EnvironmentPrefiltered &SceneWorld(const EnvironmentStore &environments, const ImageLight *light) {
    if (!light) return environments.EmptySceneWorld;
    const auto imported = std::ranges::find(environments.Imported, light->Source, [](const auto &entry) -> const ImageLightSource & { return entry.first; });
    return imported != environments.Imported.end() && imported->second ? *imported->second : environments.EmptySceneWorld;
}

void ReleaseEnvironmentSamplerSlots(mtl::BindlessSet &slots, const EnvironmentStore &environments) {
    for (const auto &hdri : environments.Hdris) {
        if (hdri.Prefiltered) ReleaseCubeSlots(slots, *hdri.Prefiltered);
    }
    ReleaseImportedSlots(slots, environments);
    ReleaseCubeSlots(slots, environments.EmptySceneWorld);
}

namespace {
struct MipUpload {
    uint32_t Level;
    size_t Offset, Bytes;
    uint32_t BytesPerRow;
};
// The host pixels of a pending upload: rows of the first level, or every transcoded KTX2 level located in `Data` by its MipUpload.
struct DecodedTexture {
    std::variant<std::vector<std::byte>, std::vector<_Float16>> Data;
    std::vector<MipUpload> Mips;
    MTL::PixelFormat Format;
    uint32_t Width, Height, BytesPerPixel;
};

std::expected<DecodedTexture, std::string> TranscodeKtx2(const mtl::Context &ctx, std::span<const std::byte> bytes, bool srgb, uint32_t drop, std::string_view name) {
    // The transcoder's global tables initialize once, before any thread transcodes.
    [[maybe_unused]] static const bool transcoder_ready = (basist::basisu_transcoder_init(), true);

    basist::ktx2_transcoder transcoder;
    if (!transcoder.init(bytes.data(), uint32_t(bytes.size()))) return std::unexpected{std::format("Failed to parse KTX2 image '{}'.", name)};
    if (!transcoder.start_transcoding()) return std::unexpected{std::format("Failed to start transcoding KTX2 image '{}'.", name)};

    const auto [texture_format, basis_fmt] = SelectKtx2Format(ctx, srgb);
    // The texture starts at the first level the budget keeps, or at the image's last level.
    const uint32_t first = std::min(drop, transcoder.get_levels() - 1u);
    const uint32_t width = std::max(1u, transcoder.get_width() >> first), height = std::max(1u, transcoder.get_height() >> first);
    const uint32_t mip_levels = transcoder.get_levels() - first;

    std::vector<std::byte> data;
    std::vector<MipUpload> mips;
    mips.reserve(mip_levels);
    size_t offset = 0;
    const uint32_t block_bytes = basist::basis_get_bytes_per_block_or_pixel(basis_fmt);
    // A block format addresses rows of blocks, an uncompressed one rows of pixels.
    const bool block_compressed = !basist::basis_transcoder_format_is_uncompressed(basis_fmt);
    for (uint32_t mip = 0; mip < mip_levels; ++mip) {
        const uint32_t mip_w = std::max(1u, width >> mip), mip_h = std::max(1u, height >> mip);
        const uint32_t mip_bytes = basist::basis_compute_transcoded_image_size_in_bytes(basis_fmt, mip_w, mip_h);
        const uint32_t block_count = mip_bytes / block_bytes;

        const size_t prev_size = data.size();
        data.resize(prev_size + mip_bytes);
        if (!transcoder.transcode_image_level(first + mip, 0, 0, data.data() + prev_size, block_count, basis_fmt)) {
            return std::unexpected{std::format("Failed to transcode KTX2 image '{}' mip {}.", name, mip)};
        }

        const uint32_t bytes_per_row = block_compressed ? ((mip_w + 3u) / 4u) * block_bytes : mip_w * block_bytes;
        mips.emplace_back(mip, offset, mip_bytes, bytes_per_row);
        offset += mip_bytes;
    }
    return DecodedTexture{.Data = std::move(data), .Mips = std::move(mips), .Format = texture_format, .Width = width, .Height = height, .BytesPerPixel = 0};
}

// Halves the extent of decoded RGBA rows by averaging each two by two block, clamped at the last row and column.
// Values average in linear light where the texture decodes from sRGB, as a generated mip chain averages them.
void HalveTexture(DecodedTexture &decoded) {
    const uint32_t width = std::max(1u, decoded.Width / 2u), height = std::max(1u, decoded.Height / 2u);
    const auto block = [&](uint32_t x, uint32_t y, uint32_t c, auto &&read) {
        const uint32_t x0 = std::min(2u * x, decoded.Width - 1u), x1 = std::min(2u * x + 1u, decoded.Width - 1u);
        const uint32_t y0 = std::min(2u * y, decoded.Height - 1u), y1 = std::min(2u * y + 1u, decoded.Height - 1u);
        const auto at = [&](uint32_t px, uint32_t py) { return read((size_t(py) * decoded.Width + px) * 4u + c); };
        return (at(x0, y0) + at(x1, y0) + at(x0, y1) + at(x1, y1)) * 0.25f;
    };
    std::visit(
        overloaded{
            [&](std::vector<_Float16> &pixels) {
                std::vector<_Float16> halved(size_t(width) * height * 4u);
                for (uint32_t y = 0; y < height; ++y) {
                    for (uint32_t x = 0; x < width; ++x) {
                        for (uint32_t c = 0; c < 4u; ++c) halved[(size_t(y) * width + x) * 4u + c] = _Float16(block(x, y, c, [&](size_t i) { return float(pixels[i]); }));
                    }
                }
                pixels = std::move(halved);
            },
            [&](std::vector<std::byte> &pixels) {
                const bool srgb = decoded.Format == MTL::PixelFormatRGBA8Unorm_sRGB;
                static const auto linear = [] {
                    std::array<float, 256> table{};
                    for (uint32_t i = 0; i < table.size(); ++i) {
                        const float v = float(i) / 255.f;
                        table[i] = v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
                    }
                    return table;
                }();
                std::vector<std::byte> halved(size_t(width) * height * 4u);
                for (uint32_t y = 0; y < height; ++y) {
                    for (uint32_t x = 0; x < width; ++x) {
                        for (uint32_t c = 0; c < 4u; ++c) {
                            const bool decode = srgb && c < 3u;
                            float v = block(x, y, c, [&](size_t i) { return decode ? linear[uint8_t(pixels[i])] : float(uint8_t(pixels[i])) / 255.f; });
                            if (decode) v = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f;
                            halved[(size_t(y) * width + x) * 4u + c] = std::byte(uint8_t(std::lround(std::clamp(v, 0.f, 1.f) * 255.f)));
                        }
                    }
                }
                pixels = std::move(halved);
            },
        },
        decoded.Data
    );
    decoded.Width = width;
    decoded.Height = height;
}

// Reads, decodes or transcodes the image on the calling thread, without the mip levels the texture budget drops.
// A floating-point image keeps its linear values in half floats, and any other decodes to 8-bit RGBA, stored as sRGB when a read decodes it from sRGB.
std::expected<DecodedTexture, std::string> DecodeTextureSource(const state::Registry &r, const Image &source, ImageUse use, uint32_t drop) {
    std::vector<std::byte> storage;
    const auto bytes = EncodedImageBytes(r, source, storage);
    if (!bytes) return std::unexpected{bytes.error()};
    const auto half = [](DecodedImageF16 &&image) { return DecodedTexture{.Data = std::move(image.Pixels), .Format = MTL::PixelFormatRGBA16Float, .Width = image.Width, .Height = image.Height, .BytesPerPixel = 4u * sizeof(_Float16)}; };
    // An OpenEXR file's stored mip level loads in place of the levels the budget drops.
    if (auto level = drop > 0 ? DecodeExrLevelRgba16f(*bytes, drop) : std::nullopt) return half(std::move(*level));
    auto decoded = [&]() -> std::expected<DecodedTexture, std::string> {
        switch (SniffMimeType(*bytes)) {
            case MimeType::KTX2: return TranscodeKtx2(r.Resources.get<const mtl::Context>(), *bytes, use.Srgb, drop, source.Name);
            case MimeType::EXR:
            case MimeType::HDR: return DecodeImageRgba16f(*bytes, source.Name).transform(half);
            default: return DecodeImageRgba8(*bytes, source.Name).transform([&](DecodedImage &&image) { return DecodedTexture{.Data = std::move(image.Pixels), .Format = use.Srgb ? MTL::PixelFormatRGBA8Unorm_sRGB : MTL::PixelFormatRGBA8Unorm, .Width = image.Width, .Height = image.Height, .BytesPerPixel = 4u}; });
        }
    }();
    for (uint32_t level = 0; decoded && decoded->Mips.empty() && level < drop; ++level) HalveTexture(*decoded);
    return decoded;
}

// The bits of each texel of the texture an image's encoded format uploads to.
uint32_t TexelBits(const mtl::Context &ctx, MimeType mime) {
    if (mime == MimeType::EXR || mime == MimeType::HDR) return 64u;
    if (mime == MimeType::KTX2) return SelectKtx2Format(ctx, false).Format == MTL::PixelFormatBC7_RGBAUnorm ? 8u : 32u;
    return 32u;
}

// The bytes of an image's textures for its reads after dropping mip levels from its extent, in BC6H blocks or in texels of the image's format.
// An 8-bit image read in both encodings across mip levels generates a mip chain in each.
uint64_t TextureBytes(mtl::Extent2D extent, uint32_t texel_bits, ImageUse use, uint32_t drop, bool compressed) {
    uint64_t bytes = 0;
    for (uint32_t w = std::max(1u, extent.Width >> drop), h = std::max(1u, extent.Height >> drop);; w = std::max(1u, w / 2u), h = std::max(1u, h / 2u)) {
        bytes += compressed ? BlockBytes(w, h) : uint64_t(w) * h * texel_bits / 8u;
        if (!use.Mips || (w == 1u && h == 1u)) break;
    }
    const uint64_t copies = texel_bits == 32u && use.Mips && use.Srgb && use.Linear ? 2u : 1u;
    return copies * bytes;
}

// The mip levels to drop from an extent so that its larger side is no larger than the limit.
uint32_t DropFor(mtl::Extent2D extent, uint32_t limit) {
    uint32_t drop = 0;
    while (std::max(extent.Width, extent.Height) >> drop > limit) ++drop;
    return drop;
}

// Whether the budget can store the image's texture in BC6H blocks, which hold color without alpha: the image decodes to half floats, and no read takes its alpha or it holds none.
bool Compressible(const TextureEntry &t) { return t.TexelBits == 64u && !(t.Use.Alpha && t.Alpha); }

// The power-of-two size limit of the read textures, whether they compress, and the bytes they take whole and uncompressed.
struct TextureBudget {
    uint32_t Limit;
    bool Compress;
    uint64_t WholeBytes;
};
// Textures load whole and uncompressed if they fit the budget, else compressed where they can be, whole if that fits and else no wider than the largest power-of-two size under which they fit.
TextureBudget BudgetTextures(std::span<const TextureEntry> held, std::span<const TextureEntry> pending, uint64_t budget) {
    const auto all = std::array{held, pending} | std::views::join;
    uint32_t largest = 1;
    for (const auto &t : all) largest = std::max({largest, t.Extent.Width, t.Extent.Height});
    const auto bytes = [&](uint32_t limit, bool compress) {
        uint64_t total = 0;
        for (const auto &t : all) total += TextureBytes(t.Extent, t.TexelBits, t.Use, DropFor(t.Extent, limit), compress && Compressible(t));
        return total;
    };
    const uint32_t whole = std::bit_ceil(largest);
    const uint64_t whole_bytes = bytes(whole, false);
    if (whole_bytes <= budget) return {whole, false, whole_bytes};
    for (uint32_t limit = whole;; limit /= 2u) {
        if (bytes(limit, true) <= budget || limit == 1u) return {limit, true, whole_bytes};
    }
}

// Uploads the decoded pixels, generates the mip chain of an image a read filters across mip levels and that has no transcoded levels, and binds the texture and its views at the image's slot.
// A generated mip chain averages in linear light where the texture decodes from sRGB, and averages the stored values otherwise.
// An image read both with and without sRGB decoding has a view in the other encoding, or a texture of its own where it generates its mip chain.
TextureEntry MaterializeTextureEntry(const mtl::Context &ctx, TextureUploadBatch &batch, mtl::BindlessSet &slots, state::Entity entity, uint32_t slot, ImageUse use, const DecodedTexture &decoded) {
    const mtl::AutoreleaseScope native_scope;
    const auto data = std::visit([](const auto &pixels) { return std::as_bytes(std::span{pixels}); }, decoded.Data);
    const auto other = use.Srgb && use.Linear ? OtherEncoding(decoded.Format) : std::nullopt;
    const bool generated = decoded.Mips.empty() && use.Mips;
    const auto upload = [&](MTL::PixelFormat format, MTL::TextureUsage views) {
        if (!decoded.Mips.empty()) {
            auto texture = mtl::CreateTexture2D(ctx, format, {decoded.Width, decoded.Height}, MTL::TextureUsageShaderRead | views, uint32_t(decoded.Mips.size()));
            for (const auto &mip : decoded.Mips) mtl::Upload(texture, mip.Level, data.subspan(mip.Offset, mip.Bytes), mip.BytesPerRow);
            return texture;
        }
        const uint32_t mip_levels = generated ? mtl::MipLevelCount(decoded.Width, decoded.Height) : 1u;
        const auto usage = (mip_levels > 1 ? MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite : MTL::TextureUsageShaderRead) | views;
        auto texture = mtl::CreateTexture2D(ctx, format, {decoded.Width, decoded.Height}, usage, mip_levels, MTL::StorageModeShared);
        mtl::Upload(texture, 0, data, decoded.Width * decoded.BytesPerPixel);
        if (mip_levels > 1) batch.Pending.push_back({.Chain = mtl::CreateMipChain(texture)});
        return texture;
    };
    auto texture = upload(decoded.Format, other && !generated ? MTL::TextureUsagePixelFormatView : MTL::TextureUsage(0));
    mtl::Texture view;
    if (other && generated) view = upload(*other, MTL::TextureUsage(0));
    else if (other) view = {ctx, NS::TransferPtr((*texture)->newTextureView(*other)), texture.Extent, texture.MipLevels};
    // A read in an encoding the image has no texture of reads the texture.
    auto *const encoded = view ? *view : *texture;
    const bool srgb_storage = decoded.Format == MTL::PixelFormatRGBA8Unorm_sRGB || decoded.Format == MTL::PixelFormatBC7_RGBAUnorm_sRGB;
    slots.SetTextureViews(slot, srgb_storage ? encoded : *texture, srgb_storage ? *texture : encoded);
    return {.ImageEntity = entity, .Slot = slot, .Use = use, .Texture = std::move(texture), .View = std::move(view)};
}

// Prefilters an equirectangular image into the diffuse and specular cubemaps of an environment.
EnvironmentPrefiltered PrefilterEquirectangular(const mtl::Context &ctx, mtl::BindlessSet &slots, const Pipelines &pipelines, const DecodedImageF32 &decoded, std::string name) {
    const mtl::AutoreleaseScope native_scope;
    constexpr auto rgba32f = MTL::PixelFormatRGBA32Float;
    const uint32_t eq_w = decoded.Width, eq_h = decoded.Height;

    const auto equirect = mtl::CreateTexture2D(ctx, rgba32f, {eq_w, eq_h}, MTL::TextureUsageShaderRead);
    mtl::Upload(equirect, 0, std::as_bytes(std::span{decoded.Pixels}), eq_w * 4u * sizeof(float));
    const uint32_t raw_size = 512, raw_mips = mtl::MipLevelCount(raw_size, raw_size);
    const auto raw_cube = mtl::CreateTextureCube(ctx, rgba32f, raw_size, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite, raw_mips);
    const auto raw_mip_chain = mtl::CreateMipChain(raw_cube);
    const auto raw_cube_write = mtl::CreateCubeMipView(raw_cube, 0);

    const uint32_t diff_size = 32;
    auto diff_cube = mtl::CreateTextureCube(ctx, MTL::PixelFormatRGBA16Float, diff_size, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite);
    const auto diff_write = mtl::CreateCubeMipView(diff_cube, 0);

    const uint32_t spec_size = 256, spec_mips = mtl::MipLevelCount(spec_size, spec_size);
    auto spec_cube = mtl::CreateTextureCube(ctx, MTL::PixelFormatRGBA16Float, spec_size, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite, spec_mips);
    std::vector<mtl::Texture> spec_writes;
    spec_writes.reserve(spec_mips);
    for (uint32_t mip = 0; mip < spec_mips; ++mip) {
        spec_writes.emplace_back(mtl::CreateCubeMipView(spec_cube, mip));
    }

    const auto equirect_sampler = MakeLinearSampler(ctx, MTL::SamplerAddressModeRepeat);
    const auto raw_cube_sampler = MakeLinearSampler(ctx, MTL::SamplerAddressModeClampToEdge);

    const auto prefilter_faces = [](
                                     mtl::ComputeEncoder compute, const mtl::ComputePipeline &pipeline,
                                     MTL::Texture *source, MTL::SamplerState *sampler, MTL::Texture *target, const auto &pc, uint32_t face_size
                                 ) {
        pipeline.Bind(compute);
        compute.Cmd->SetTexture(source, 0);
        compute.Cmd->SetSampler(sampler, 0);
        compute.Cmd->SetTexture(target, 1);
        compute.Cmd->SetBytes(pc, 0);
        compute->dispatchThreadgroups(MTL::Size((face_size + 7) / 8, (face_size + 7) / 8, 6), MTL::Size(8, 8, 1));
    };

    auto command = ctx.Begin();
    {
        mtl::PassChain chain{command};
        const auto compute = chain.BeginCompute("EnvironmentPrefilter");
        prefilter_faces(compute, pipelines.EquirectToCubemap, *equirect, equirect_sampler.get(), *raw_cube_write, CubeFacePushConstants{.FaceSize = raw_size}, raw_size);
        mtl::ComputeBarrier(compute);
        mtl::RecordMipmaps(compute, pipelines.MipDownsample, raw_mip_chain);
        prefilter_faces(compute, pipelines.DiffuseIrradiance, *raw_cube, raw_cube_sampler.get(), *diff_write, CubeFacePushConstants{.FaceSize = diff_size}, diff_size);

        for (uint32_t mip = 0; mip < spec_mips; ++mip) {
            const uint32_t mip_face_size = std::max(1u, spec_size >> mip);
            const PrefilterPushConstants pc{.FaceSize = mip_face_size, .SourceSize = raw_size, .Roughness = float(mip) / float(spec_mips - 1)};
            prefilter_faces(compute, pipelines.SpecularPrefilter, *raw_cube, raw_cube_sampler.get(), *spec_writes[mip], pc, mip_face_size);
        }
    }
    // Complete GPU work before releasing temporary textures.
    (void)ctx.Run(std::move(command));

    return {.DiffuseEnv = BindCube(ctx, slots, std::move(diff_cube)), .SpecularEnv = BindCube(ctx, slots, std::move(spec_cube)), .Name = std::move(name)};
}

// The image node's decoded floating-point pixels.
std::expected<DecodedImageF32, std::string> DecodeImageRgba32f(const state::Registry &r, state::Entity entity, FloatImageSamples samples = FloatImageSamples::Automatic) {
    const auto *image = r.valid(entity) ? r.try_get<const Image>(entity) : nullptr;
    if (!image) return std::unexpected{std::string{"The image does not exist."}};
    std::vector<std::byte> storage;
    const auto bytes = EncodedImageBytes(r, *image, storage);
    if (!bytes) return std::unexpected{bytes.error()};
    return ::DecodeImageRgba32f(*bytes, image->Name, samples);
}

std::expected<CubemapMipFacesF32, std::string> DecodeCubeFaces(const state::Registry &r, const std::array<state::Entity, 6> &images) {
    CubemapMipFacesF32 faces{};
    for (uint32_t face = 0; face < 6u; ++face) {
        auto decoded = DecodeImageRgba32f(r, images[face]);
        if (!decoded) return std::unexpected{std::move(decoded.error())};
        if (decoded->Width != decoded->Height) return std::unexpected{std::format("Face {} must be square (got {}x{}).", face, decoded->Width, decoded->Height)};
        // A face image holds its rows in the opposite order of the cubemap face.
        const size_t row_floats = size_t(decoded->Width) * 4u;
        for (uint32_t y = 0; y < decoded->Height / 2u; ++y) {
            auto *row0 = decoded->Pixels.data() + size_t(y) * row_floats;
            std::swap_ranges(row0, row0 + row_floats, decoded->Pixels.data() + size_t(decoded->Height - 1u - y) * row_floats);
        }
        faces[face] = std::move(*decoded);
    }
    return faces;
}

std::expected<EnvironmentPrefiltered, std::string> MaterializePrefiltered(const state::Registry &r, mtl::BindlessSet &slots, const PrefilteredImageLight &light) {
    if (light.SpecularImagesByMip.empty()) return std::unexpected{std::format("Image light '{}' has no specular images.", light.Name)};
    std::vector<CubemapMipFacesF32> specular_mips;
    specular_mips.reserve(light.SpecularImagesByMip.size());
    for (uint32_t mip = 0; mip < light.SpecularImagesByMip.size(); ++mip) {
        auto faces = DecodeCubeFaces(r, light.SpecularImagesByMip[mip]);
        if (!faces) return std::unexpected{std::format("Image light '{}' mip {}: {}", light.Name, mip, faces.error())};
        const uint32_t size = (*faces)[0].Width;
        if (mip == 0u && light.SpecularImageSize != 0u && size != light.SpecularImageSize) {
            return std::unexpected{std::format("Image light '{}' specular image size is {} but mip 0 is {}x{}.", light.Name, light.SpecularImageSize, size, size)};
        }
        const uint32_t expected_size = mip == 0u ? size : std::max(1u, specular_mips.front()[0].Width >> mip);
        if (std::ranges::any_of(*faces, [&](const auto &face) { return face.Width != expected_size; })) {
            return std::unexpected{std::format("Image light '{}' mip {} faces are not all {}x{}.", light.Name, mip, expected_size, expected_size)};
        }
        specular_mips.emplace_back(std::move(*faces));
    }
    return CreateEnvironment(r.Resources.get<const mtl::Context>(), slots, specular_mips, light.IrradianceCoefficients, light.Name);
}
} // namespace

MTL::Texture *TextureOf(const TextureStore &textures, const ImageRead &read) {
    const auto entry = std::ranges::find(textures.Textures, read.ImageEntity, &TextureEntry::ImageEntity);
    if (entry == textures.Textures.end() || !entry->Texture) return nullptr;
    return entry->View && read.Srgb != entry->Use.Srgb ? *entry->View : *entry->Texture;
}

TextureSync SyncTextures(state::Registry &r, std::span<const ImageRead> op_reads, std::span<const state::Entity> alpha_images) {
    std::map<uint32_t, ImageUse> uses;
    const auto add = [&](uint32_t slot, bool mips, bool srgb, bool alpha) {
        if (slot == InvalidSlot) return;
        auto &use = uses[slot];
        use.Mips |= mips;
        (srgb ? use.Srgb : use.Linear) = true;
        use.Alpha |= alpha;
    };
    const auto records = r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>();
    const auto add_record = [&](const PBRMaterial &material) {
        ForEachTexture(material, [&](const ::TextureInfo &texture) {
            const auto sampling = UnpackSampling(texture.Sampling);
            add(texture.Slot, sampling.Mip != MipFilter::None, sampling.Srgb, true);
        });
    };
    add_record(records.front());
    for (const auto [_, material] : r.view<const Material>().each()) add_record(records[material.Index]);
    // An op's read filters across mip levels.
    for (const auto &read : op_reads) {
        if (const auto *image = r.valid(read.ImageEntity) ? r.try_get<const Image>(read.ImageEntity) : nullptr) add(image->Slot, true, read.Srgb, false);
    }
    for (const auto entity : alpha_images) {
        const auto *image = r.valid(entity) ? r.try_get<const Image>(entity) : nullptr;
        if (const auto use = image ? uses.find(image->Slot) : uses.end(); use != uses.end()) use->second.Alpha = true;
    }

    auto &textures = r.Resources.get<TextureStore>();
    TextureSync sync;
    // A texture whose image is gone, has another slot or has other reads uploads again or goes.
    std::erase_if(textures.Textures, [&](const TextureEntry &entry) {
        const auto *image = r.valid(entry.ImageEntity) ? r.try_get<const Image>(entry.ImageEntity) : nullptr;
        const auto use = uses.find(entry.Slot);
        const bool changed = !image || image->Slot != entry.Slot || use == uses.end() || use->second != entry.Use;
        if (changed) sync.Changed.push_back(entry.ImageEntity);
        return changed;
    });
    // The read slots that no texture holds upload, at the extents and with the alpha their headers hold.
    for (const auto &entry : textures.Textures) uses.erase(entry.Slot);
    const auto &ctx = r.Resources.get<const mtl::Context>();
    std::vector<TextureEntry> uploads;
    for (const auto [e, image] : r.view<const Image>().each()) {
        if (const auto use = uses.find(image.Slot); use != uses.end()) uploads.push_back({.ImageEntity = e, .Slot = image.Slot, .Use = use->second, .TexelBits = TexelBits(ctx, image.MimeType)});
    }
    std::ranges::sort(uploads, {}, &TextureEntry::Slot);
    if (uploads.empty() && sync.Changed.empty()) return sync;
    ParallelFor(uint32_t(uploads.size()), [&](uint32_t i) {
        const auto &image = r.get<const Image>(uploads[i].ImageEntity);
        const auto header = std::visit(
            overloaded{
                [&](const std::string &path) { return ReadImageFileHeader(project::ResolveAsset(r, path), image.Name); },
                [&](const std::vector<std::byte> &bytes) { return ReadImageHeader(bytes, image.Name); },
            },
            image.Source
        );
        if (!header) return;
        uploads[i].Extent = {header->Width, header->Height};
        uploads[i].Alpha = header->Alpha;
    });
    // A texture that the budget's limit drops other levels from or compresses otherwise uploads again.
    const uint64_t budget_bytes = ctx.Device->recommendedMaxWorkingSetSize() / TextureBudgetDivisor;
    const auto budget = BudgetTextures(textures.Textures, uploads, budget_bytes);
    const auto compress = [&](const TextureEntry &t) { return budget.Compress && Compressible(t); };
    std::erase_if(textures.Textures, [&](TextureEntry &entry) {
        if (!entry.Texture || (DropFor(entry.Extent, budget.Limit) == entry.Drop && compress(entry) == entry.Compressed)) return false;
        sync.Changed.push_back(entry.ImageEntity);
        uploads.push_back({.ImageEntity = entry.ImageEntity, .Slot = entry.Slot, .Use = entry.Use, .Extent = entry.Extent, .Alpha = entry.Alpha, .TexelBits = entry.TexelBits});
        return true;
    });
    if (uploads.empty()) return sync;
    for (auto &upload : uploads) {
        upload.Drop = DropFor(upload.Extent, budget.Limit);
        upload.Compressed = compress(upload);
    }
    if (std::ranges::any_of(uploads, [](const TextureEntry &t) { return t.Compressed || t.Drop > 0u; })) {
        const auto all = std::array{std::span<const TextureEntry>{textures.Textures}, std::span<const TextureEntry>{uploads}} | std::views::join;
        const auto compressed = std::ranges::count_if(all, compress);
        const bool reduced = std::ranges::any_of(all, [&](const TextureEntry &t) { return DropFor(t.Extent, budget.Limit) > 0u; });
        const auto gib = [](uint64_t bytes) { return double(bytes) / double(1u << 30); };
        const auto load = reduced ? std::format("load no wider than {} pixels{}", budget.Limit, compressed > 0 ? std::format(", with {} BC6H compressed", compressed) : "") : std::format("{} load BC6H compressed", compressed);
        sync.Reduction = std::format("The {} textures take {:.1f} GiB whole, over the {:.1f} GiB texture budget, and {}", textures.Textures.size() + uploads.size(), gib(budget.WholeBytes), gib(budget_bytes), load);
    }

    auto &slots = r.Resources.get<mtl::BindlessSet>();
    std::vector<std::expected<TextureEntry, std::string>> results(uploads.size());
    {
        const auto &pipelines = GetPipelines(r);
        TextureUploadBatch batch{.Ctx = ctx, .Downsample = pipelines.MipDownsample, .Encode = pipelines.Bc6hEncode};
        std::mutex upload_mutex;
        ParallelFor(uint32_t(uploads.size()), [&](uint32_t i) {
            const auto &upload = uploads[i];
            const auto decoded = DecodeTextureSource(r, r.get<const Image>(upload.ImageEntity), upload.Use, upload.Drop);
            if (!decoded) {
                results[i] = std::unexpected{decoded.error()};
                return;
            }
            if (!upload.Compressed) {
                const std::lock_guard lock{upload_mutex};
                results[i] = MaterializeTextureEntry(ctx, batch, slots, upload.ImageEntity, upload.Slot, upload.Use, *decoded);
                return;
            }
            // The texture loads BC6H compressed from a half-float source, whose mip chain a read across mip levels fills.
            // The blocks are signed where a color channel holds a negative value, and else unsigned, which have twice the precision.
            const auto &pixels = std::get<std::vector<_Float16>>(decoded->Data);
            bool negative = false;
            for (size_t p = 0; p < pixels.size() && !negative; p += 4u) negative = pixels[p] < 0 || pixels[p + 1] < 0 || pixels[p + 2] < 0;
            const mtl::Extent2D extent{decoded->Width, decoded->Height};
            const uint32_t mip_levels = upload.Use.Mips ? mtl::MipLevelCount(extent.Width, extent.Height) : 1u;
            PendingTexture pending;
            mtl::Texture texture;
            { // The source takes the pixels outside the lock, before the batch holds it.
                const std::lock_guard lock{upload_mutex};
                const mtl::AutoreleaseScope native_scope;
                pending.Source = mtl::CreateTexture2D(ctx, MTL::PixelFormatRGBA16Float, extent, mip_levels > 1 ? MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite : MTL::TextureUsageShaderRead, mip_levels, MTL::StorageModeShared);
                texture = mtl::CreateTexture2D(ctx, negative ? MTL::PixelFormatBC6H_RGBFloat : MTL::PixelFormatBC6H_RGBUfloat, extent, MTL::TextureUsageShaderRead, mip_levels);
                pending.Chain = mtl::CreateMipChain(pending.Source);
                pending.Compressed = *texture;
                pending.Blocks = mtl::ResidentBuffer{ctx, TextureBytes(extent, 64u, upload.Use, 0u, true)};
            }
            mtl::Upload(pending.Source, 0, std::as_bytes(std::span{pixels}), decoded->Width * decoded->BytesPerPixel);
            const std::lock_guard lock{upload_mutex};
            const mtl::AutoreleaseScope native_scope;
            batch.StagedBytes += uint64_t((*pending.Source)->allocatedSize()) + pending.Blocks.Length();
            batch.Pending.push_back(std::move(pending));
            slots.SetTextureViews(upload.Slot, *texture, *texture);
            results[i] = TextureEntry{.ImageEntity = upload.ImageEntity, .Slot = upload.Slot, .Use = upload.Use, .Texture = std::move(texture)};
            // The sources and blocks of the compressed textures release once their fill completes, which bounds their memory.
            if (batch.StagedBytes >= StagedBytesPerSubmit) SubmitTextureUploadBatch(batch);
        });
        FinishTextureUploadBatch(batch);
    }
    for (uint32_t i = 0; i < results.size(); ++i) {
        sync.Changed.push_back(uploads[i].ImageEntity);
        if (results[i]) {
            auto &entry = textures.Textures.emplace_back(std::move(*results[i]));
            entry.Extent = uploads[i].Extent;
            entry.Alpha = uploads[i].Alpha;
            entry.TexelBits = uploads[i].TexelBits;
            entry.Drop = uploads[i].Drop;
            entry.Compressed = uploads[i].Compressed;
        } else {
            // An image that fails to load keeps an entry without a texture, which loads again once its reads change, and its slot reads no texture.
            textures.Textures.push_back({.ImageEntity = uploads[i].ImageEntity, .Slot = uploads[i].Slot, .Use = uploads[i].Use});
            slots.SetTextureViews(uploads[i].Slot, nullptr, nullptr);
            sync.Failures.emplace_back(std::format("Cannot load image '{}': {}", r.get<const Image>(uploads[i].ImageEntity).Name, results[i].error()));
        }
    }
    return sync;
}

void ReserveImageSlots(state::Registry &r) {
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    slots.Clear(SlotType::Texture);
    for (const auto [_, image] : r.view<const Image>().each()) slots.Reserve({SlotType::Texture, image.Slot});
    std::erase_if(r.Resources.get<TextureStore>().Textures, [&](const TextureEntry &entry) {
        const auto *image = r.valid(entry.ImageEntity) ? r.try_get<const Image>(entry.ImageEntity) : nullptr;
        return !image || image->Slot != entry.Slot;
    });
}

std::expected<EnvironmentPrefiltered, std::string> MaterializeImageLight(state::Registry &r, const ImageLightSource &source) {
    const auto &ctx = r.Resources.get<const mtl::Context>();
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    return std::visit(
        overloaded{
            [&](const PrefilteredImageLight &light) { return MaterializePrefiltered(r, slots, light); },
            [&](const EquirectangularImageLight &light) -> std::expected<EnvironmentPrefiltered, std::string> {
                const bool explicit_space = !light.ColorSpace.empty() && std::ranges::contains(mx::LinearRec709Spaces(), light.ColorSpace);
                auto decoded = DecodeImageRgba32f(r, light.ImageEntity, explicit_space ? FloatImageSamples::Stored : FloatImageSamples::Automatic);
                if (!decoded) return std::unexpected{decoded.error()};
                if (explicit_space) mx::ToLinearRec709(light.ColorSpace, std::span{decoded->Pixels});
                return PrefilterEquirectangular(ctx, slots, GetPipelines(r), *decoded, r.get<const Image>(light.ImageEntity).Name);
            },
            [&](vec3 color) -> std::expected<EnvironmentPrefiltered, std::string> { return BuildFlatColorEnvironment(ctx, slots, color, "World"); },
        },
        source
    );
}

EnvironmentPrefiltered BuildFlatColorEnvironment(const mtl::Context &ctx, mtl::BindlessSet &slots, vec3 color, std::string name) {
    CubemapMipFacesF32 face{};
    for (auto &image : face) image = {.Pixels = {color.x, color.y, color.z, 1.f}, .Width = 1, .Height = 1};
    return CreateEnvironment(ctx, slots, std::span{&face, 1u}, {}, std::move(name));
}

IblSamplers StudioIbl(state::Registry &r, std::string_view name) {
    auto &environments = r.Resources.get<EnvironmentStore>();
    auto &hdris = environments.Hdris;
    if (hdris.empty()) return MakeIblSamplers(environments.EmptySceneWorld);
    const auto it = std::ranges::find(hdris, name, &HdriEntry::Name);
    auto &hdri = it != hdris.end() ? *it : hdris.front();
    if (!hdri.Prefiltered) {
        const auto path = hdri.Path.string();
        const auto decoded = File::Read(hdri.Path).and_then([&](const auto &bytes) { return DecodeImageRgba32f(bytes, path); });
        if (!decoded) throw std::runtime_error(std::format("Failed to load HDR '{}': {}", path, decoded.error()));
        hdri.Prefiltered = PrefilterEquirectangular(r.Resources.get<const mtl::Context>(), r.Resources.get<mtl::BindlessSet>(), GetPipelines(r), *decoded, hdri.Name);
    }
    return MakeIblSamplers(*hdri.Prefiltered);
}

void RebuildStudioEnvironments(state::Registry &r) {
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    for (auto &hdri : r.Resources.get<EnvironmentStore>().Hdris) {
        if (!hdri.Prefiltered) continue;
        ReleaseCubeSlots(slots, *hdri.Prefiltered);
        hdri.Prefiltered.reset();
    }
}

IblSamplers MakeIblSamplers(const EnvironmentPrefiltered &pre) {
    return {
        .DiffuseEnvSamplerSlot = pre.DiffuseEnv.SamplerSlot,
        .SpecularEnvSamplerSlot = pre.SpecularEnv.SamplerSlot,
        .SpecularEnvMipCount = pre.SpecularEnv.Image.MipLevels,
    };
}

std::vector<std::byte> ReadbackImageRgba8(const mtl::Context &ctx, const mtl::Texture &texture, uint32_t x, uint32_t y, mtl::Extent2D extent) {
    const size_t byte_size = size_t(extent.Width) * extent.Height * 4u;
    std::vector<std::byte> out(byte_size);
    // A private attachment cannot be read directly, so it blits into a shared texture first.
    if (texture.Handle->storageMode() == MTL::StorageModePrivate) {
        const auto staging = mtl::CreateTexture2D(ctx, texture.Handle->pixelFormat(), extent, MTL::TextureUsageShaderRead);
        if (!mtl::CopyTextureRegion(ctx, texture, x, y, extent, staging)) {
            throw std::runtime_error("Failed to read back a private Metal texture.");
        }
        staging.Handle->getBytes(out.data(), extent.Width * 4u, MTL::Region::Make2D(0, 0, extent.Width, extent.Height), 0);
        return out;
    }
    texture.Handle->getBytes(out.data(), extent.Width * 4u, MTL::Region::Make2D(x, y, extent.Width, extent.Height), 0);
    return out;
}

HdriRefs GetHdriRefs(state::Registry &r, std::string_view selected) {
    const auto &hdris = r.Resources.get<EnvironmentStore>().Hdris;
    const auto it = std::ranges::find(hdris, selected, &HdriEntry::Name);
    HdriRefs refs{.ActiveIndex = it != hdris.end() ? uint32_t(std::distance(hdris.begin(), it)) : 0u};
    refs.Names.reserve(hdris.size());
    for (const auto &hdri : hdris) refs.Names.emplace_back(hdri.Name);
    return refs;
}

void Reset(TextureStore &textures, state::Registry &r) {
    textures.Textures.clear();
    r.Resources.get<mtl::BindlessSet>().Clear(SlotType::Texture);
}

void Reset(EnvironmentStore &, state::Registry &r) { ResetImportedEnvironments(r); }
