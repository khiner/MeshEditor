#include "render/Textures.h"
#include "metal/AutoreleaseScope.h"
#include "render/Photometry.h"
#include <future>
#include <set>

#include "File.h"
#include "Parallel.h"
#include "Variant.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "gpu/Bc6hEncodePushConstants.h"
#include "gpu/CubeFacePushConstants.h"
#include "gpu/PrefilterPushConstants.h"
#include "gpu/RayEnvironment.h"
#include "graph/MaterialGraphs.h"
#include "graph/MaterialImport.h"
#include "materialx/Library.h"
#include "metal/MetalCpp.h"
#include "metal/Mipmaps.h"
#include "metal/PassChain.h"
#include "numeric/VectorMath.h"
#include "ops/TextureGraph.h"
#include "render/GpuBuffers.h"
#include "render/HdriRefs.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "render/MaterialPatterns.h"
#include "render/MaterialTextureSchema.h"
#include "render/Pipelines.h"
#include "timeline/Timeline.h"
#include "usd/Package.h"

#include "project/Assets.h"
#include "state/Registry.h"
#include <basisu_transcoder.h>
#include <format>

// UsdLuxBlackbodyTemperatureAsRgb (OpenUSD 26.11), adapted to D65 at 6500 K and unit luminance.
vec3 SceneLight::Tint() const {
    if (!UseTemperature) return Color;
    static constexpr vec3 colors[]{
        {4.28349325f, 0.12490120f, 0.00000000f},
        {3.64002309f, 0.31617882f, 0.00000000f},
        {3.06619308f, 0.48675524f, 0.00000000f},
        {2.72433592f, 0.58828185f, 0.00092807f},
        {2.45168143f, 0.66740428f, 0.02001364f},
        {2.20475430f, 0.73544313f, 0.07313444f},
        {2.00103784f, 0.78964260f, 0.13610760f},
        {1.84023917f, 0.83101734f, 0.19974453f},
        {1.70813417f, 0.86374136f, 0.26458251f},
        {1.59826231f, 0.88985286f, 0.32945520f},
        {1.50564465f, 0.91091429f, 0.39354634f},
        {1.42682256f, 0.92802899f, 0.45611065f},
        {1.35906560f, 0.94203380f, 0.51689861f},
        {1.30037944f, 0.95356482f, 0.57548160f},
        {1.24915433f, 0.96310008f, 0.63186438f},
        {1.20416557f, 0.97102618f, 0.68582379f},
        {1.16441051f, 0.97762983f, 0.73747186f},
        {1.12909917f, 0.98315568f, 0.78671161f},
        {1.09757774f, 0.98778279f, 0.83369424f},
        {1.06931373f, 0.99167163f, 0.87839825f},
        {1.04386597f, 0.99493745f, 0.92098109f},
        {1.02051373f, 0.99772422f, 0.96213877f},
        {1.00000000f, 1.00000000f, 1.00000000f},
        {0.98140964f, 1.00190542f, 1.03586642f},
        {0.96367003f, 1.00358162f, 1.07149834f},
        {0.94778526f, 1.00495749f, 1.10464345f},
        {0.93321018f, 1.00610180f, 1.13622591f},
        {0.91976184f, 1.00706298f, 1.16630460f},
        {0.90739350f, 1.00785315f, 1.19489710f},
        {0.89591277f, 1.00851075f, 1.22218913f},
        {0.88529646f, 1.00904401f, 1.24816754f},
        {0.87540655f, 1.00947900f, 1.27298044f},
        {0.86621775f, 1.00982286f, 1.29663155f},
        {0.85762731f, 1.01009410f, 1.31924003f},
        {0.84961182f, 1.01029836f, 1.34081908f},
        {0.84133361f, 1.01045354f, 1.36365795f},
        {0.83505359f, 1.01054938f, 1.38120065f},
    };
    const float index = (std::clamp(Temperature, 1000.f, 10000.f) - 1000.f) / 250;
    const auto i = std::min(uint32_t(index), uint32_t(std::size(colors) - 2));
    return Color * (colors[i] + (colors[i + 1] - colors[i]) * (index - i));
}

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

SampledImage BindImage(const mtl::Context &ctx, mtl::BindlessSet &slots, mtl::Texture image, SlotType type = SlotType::CubeSampler) {
    auto sampler = MakeLinearSampler(ctx, MTL::SamplerAddressModeClampToEdge);
    const auto slot = slots.Allocate(type);
    slots.SetSampler({type, slot}, *image, sampler.get());
    return {.Image = std::move(image), .Sampler = std::move(sampler), .SamplerSlot = slot};
}
// Uploads square faces whose size halves at each level from the first.
SampledImage CreateCubemapEntryFromMipFacesF32(const mtl::Context &ctx, mtl::BindlessSet &slots, std::span<const CubemapMipFacesF32> mip_faces) {
    const uint32_t base_size = mip_faces.front()[0].Width;
    auto image = mtl::CreateTextureCube(ctx, MTL::PixelFormatRGBA16Float, base_size, MTL::TextureUsageShaderRead, uint32_t(mip_faces.size()));

    // Clamp cubemap values to the largest finite half.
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

    return BindImage(ctx, slots, std::move(image));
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

// Reserve half the GPU working set for textures.
// Allow 1.5 times the observed nontexture usage of one third in large ray-traced scenes.
constexpr uint64_t TextureBudgetDivisor = 2;
constexpr uint64_t StagedBytesPerSubmit = 256u << 20;

// The bytes of a level's BC6H blocks, one per four by four texels.
uint64_t BlockBytes(uint32_t width, uint32_t height) { return uint64_t((width + 3u) / 4u) * ((height + 3u) / 4u) * 16u; }

// Keep source mip chains and optional BC6H destinations together.
struct PendingTexture {
    mtl::Texture Source;
    mtl::MipChain Chain;
    MTL::Texture *Compressed{};
    mtl::ResidentBuffer Blocks;
};
// Fill one mip level at a time across textures in each command.
// Retain textures until their command completes.
struct TextureUploadBatch {
    const mtl::Context &Ctx;
    const mtl::ComputePipeline &Downsample, &Encode;
    std::vector<PendingTexture> Pending, Running;
    uint64_t RunningSerial{0};
    uint64_t StagedBytes{0};
};

// Generate mip levels before encoding and copying compressed blocks.
// Wait for the preceding command to limit retained textures to two batches.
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
    for (const auto &[_, panel] : environments.Panels)
        if (panel) slots.Release({SlotType::Sampler, panel->SamplerSlot});
    for (const auto &[_, imported] : environments.Imported) {
        if (imported) ReleaseCubeSlots(slots, *imported);
    }
}
} // namespace

void Reset(EnvironmentStore &store, state::Registry &r) {
    ReleaseImportedSlots(r.Resources.get<mtl::BindlessSet>(), store);
    store = {.Hdris = std::move(store.Hdris), .EmptySceneWorld = std::move(store.EmptySceneWorld)};
}

void ReleaseOrphanEnvironments(state::Registry &r) {
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    auto &store = r.Resources.get<EnvironmentStore>();
    const auto lights = r.view<const ImageLight>();
    std::set<std::pair<state::Entity, std::string_view>> images;
    std::set<std::string_view> profiles;
    for (const auto &[_, refs] : r.view<const LightAssets>(state::Stored).each()) {
        for (const auto &image : refs.Images) images.emplace(image.ImageEntity, image.ColorSpace);
        profiles.insert(refs.Profiles.begin(), refs.Profiles.end());
    }
    const auto referenced = [&](const LightTexture &image) { return images.contains({image.ImageEntity, image.ColorSpace}); };
    std::erase_if(store.Imported, [&](const auto &entry) {
        if (std::ranges::any_of(lights, [&](state::Entity e) { return r.get<const ImageLight>(e).Source == entry.first; })) return false;
        if (const auto *image = std::get_if<LightTexture>(&entry.first); image && referenced(*image)) return false;
        if (entry.second) {
            const auto slot = entry.second->SpecularEnv.SamplerSlot;
            store.Distributions.erase(slot);
            std::erase(store.PendingDistributions, slot);
            ReleaseCubeSlots(slots, *entry.second);
        }
        return true;
    });
    std::erase_if(store.Panels, [&](const auto &entry) {
        if (referenced(entry.first)) return false;
        if (entry.second) {
            const uint32_t key = ~entry.second->SamplerSlot;
            store.Distributions.erase(key);
            std::erase(store.PendingDistributions, key);
            slots.Release({SlotType::Sampler, entry.second->SamplerSlot});
        }
        return true;
    });
    std::erase_if(store.Profiles, [&](const auto &entry) { return !profiles.contains(entry.first); });
}

const EnvironmentPrefiltered &SceneWorld(const EnvironmentStore &environments, const ImageLight *light) {
    if (!light) return environments.EmptySceneWorld;
    for (const auto &[key, env] : environments.Imported)
        if (key == light->Source && env) return *env;
    return environments.EmptySceneWorld;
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
// Use rows of level zero or MipUpload offsets into Data for every transcoded KTX2 level.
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

// Average 2×2 blocks and clamp at the last row and column.
// Average sRGB in linear light to match generated mip levels.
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

uint32_t TexelBits(const mtl::Context &ctx, MimeType mime) {
    if (mime == MimeType::EXR || mime == MimeType::HDR) return 64u;
    if (mime == MimeType::KTX2) return SelectKtx2Format(ctx, false).Format == MTL::PixelFormatBC7_RGBAUnorm ? 8u : 32u;
    return 32u;
}

// Account for retained levels in BC6H blocks or native texels per encoding.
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

uint32_t DropFor(mtl::Extent2D extent, uint32_t limit) {
    uint32_t drop = 0;
    while (std::max(extent.Width, extent.Height) >> drop > limit) ++drop;
    return drop;
}

TextureSource SourceOf(const state::Registry &r, state::Entity e, bool srgb, bool automatic = false, std::string_view layer = {}) {
    const auto *image = r.try_get<const Image>(e);
    const bool embedded = !image || std::holds_alternative<std::vector<std::byte>>(image->Source);
    return {ImageFile(r, e), std::string{layer}, embedded ? e : state::Null, srgb, automatic};
}

std::span<const std::byte> EmbeddedBytes(const state::Registry &r, const TextureSource &source) {
    if (source.Embedded == state::Null) return {};
    return std::get<std::vector<std::byte>>(r.get<const Image>(source.Embedded).Source);
}

// Static slots have a common mip limit. Streaming members share the remaining budget.
std::expected<DecodedTexture, std::string> DecodeTexture(const mtl::Context &ctx, const TextureSource &source, std::span<const std::byte> bytes, std::optional<uint64_t> budget, uint32_t drop = 0) {
    std::vector<std::byte> storage;
    const auto member = usd::MapPackageMember(source.File);
    if (source.Embedded == state::Null) {
        if (member) bytes = member->Bytes;
        else {
            auto file = File::Read(source.File);
            if (!file) return std::unexpected{std::move(file.error())};
            storage = std::move(*file);
            bytes = storage;
        }
    }
    const bool srgb = source.Auto ? AutoSrgb(bytes) : source.Srgb;
    if (budget) {
        if (auto head = ReadImageHeader(bytes, source.File)) {
            const mtl::Extent2D extent{head->Width, head->Height};
            const auto bits = TexelBits(ctx, SniffMimeType(bytes));
            while (drop < DropFor(extent, 1) && TextureBytes(extent, bits, {.Mips = true}, drop, false) > *budget) ++drop;
        }
    }
    const auto half = [](DecodedImageF16 &&image) { return DecodedTexture{.Data = std::move(image.Pixels), .Format = MTL::PixelFormatRGBA16Float, .Width = image.Width, .Height = image.Height, .BytesPerPixel = 4u * sizeof(_Float16)}; };
    // Prefer the stored mip. For scanline EXRs, downsample the requested layer.
    const auto *layer = source.Layer.empty() ? nullptr : source.Layer.c_str();
    if (drop)
        if (auto level = DecodeExrLevelRgba16f(bytes, drop, layer)) return half(std::move(*level));
    auto decoded = [&]() -> std::expected<DecodedTexture, std::string> {
        if (layer) {
            if (auto image = DecodeExrLevelRgba16f(bytes, 0, layer)) return half(std::move(*image));
            return std::unexpected{std::format("Image has no layer '{}'", layer)};
        }
        switch (SniffMimeType(bytes)) {
            case MimeType::KTX2: return TranscodeKtx2(ctx, bytes, srgb, drop, source.File);
            case MimeType::EXR:
            case MimeType::HDR: return DecodeImageRgba16f(bytes, source.File).transform(half);
            default: return DecodeImageRgba8(bytes, source.File).transform([&](DecodedImage &&image) { return DecodedTexture{.Data = std::move(image.Pixels), .Format = srgb ? MTL::PixelFormatRGBA8Unorm_sRGB : MTL::PixelFormatRGBA8Unorm, .Width = image.Width, .Height = image.Height, .BytesPerPixel = 4u}; });
        }
    }();
    for (uint32_t level = 0; decoded && decoded->Mips.empty() && level < drop; ++level) HalveTexture(*decoded);
    return decoded;
}

// Use BC6H only for half-float sources with no required alpha channel.
bool Compressible(const TextureEntry &t) { return t.TexelBits == 64u && !(t.Use.Alpha && t.Alpha); }

struct TextureBudget {
    uint32_t Limit;
    bool Compress;
    uint64_t WholeBytes;
};
// Try full uncompressed textures, then full resolution with eligible compression, then the largest power-of-two size that fits.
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

// Generate missing mip chains on demand before binding texture views.
// Average sRGB in linear light and other data as stored.
// Use separate textures for generated mip chains in different encodings and shared views otherwise.
void UploadTexture(const mtl::Context &ctx, TextureUploadBatch &batch, mtl::BindlessSet &slots, TextureEntry &entry, const DecodedTexture &decoded) {
    const auto use = entry.Use;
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
    auto &texture = entry.Texture, &view = entry.View;
    texture = upload(decoded.Format, other && !generated ? MTL::TextureUsagePixelFormatView : MTL::TextureUsage(0));
    if (other && generated) view = upload(*other, MTL::TextureUsage(0));
    else if (other) view = {ctx, NS::TransferPtr((*texture)->newTextureView(*other)), texture.Extent, texture.MipLevels};
    // Use the existing texture when the requested encoding has no separate texture.
    auto *const encoded = view ? *view : *texture;
    const bool srgb_storage = decoded.Format == MTL::PixelFormatRGBA8Unorm_sRGB || decoded.Format == MTL::PixelFormatBC7_RGBAUnorm_sRGB;
    if (entry.Slot != InvalidSlot) slots.SetTextureViews(entry.Slot, srgb_storage ? encoded : *texture, srgb_storage ? *texture : encoded);
}

// Share the temporary HDR cube and submit all newly referenced maps together.
void Prefilter(const mtl::Context &ctx, const Pipelines &pipelines, std::span<const EnvironmentUpload> jobs) {
    if (jobs.empty()) return;
    const mtl::AutoreleaseScope native_scope;
    constexpr auto rgba32f = MTL::PixelFormatRGBA32Float;
    const auto repeat = MakeLinearSampler(ctx, MTL::SamplerAddressModeRepeat);
    const uint32_t raw_size = 512, raw_mips = mtl::MipLevelCount(raw_size, raw_size);
    auto raw_cube = mtl::CreateTextureCube(ctx, rgba32f, raw_size, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite, raw_mips);
    auto raw_mip_chain = mtl::CreateMipChain(raw_cube);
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
        for (const auto &[equirect, diff_write, spec_writes, mapping] : jobs) {
            const auto &equirect_sampler = mapping > 1 ? raw_cube_sampler : repeat;
            const auto diff_size = diff_write.Extent.Width;
            const auto spec_size = spec_writes.front().Extent.Width;
            const auto spec_mips = uint32_t(spec_writes.size());
            const auto compute = chain.BeginCompute("EnvironmentPrefilter", MTL::StageDispatch);
            prefilter_faces(compute, pipelines.EquirectToCubemap, *equirect, equirect_sampler.get(), *raw_mip_chain.Levels[0], CubeFacePushConstants{raw_size, mapping}, raw_size);
            mtl::ComputeBarrier(compute);
            mtl::RecordMipmaps(compute, pipelines.MipDownsample, raw_mip_chain);
            prefilter_faces(compute, pipelines.DiffuseIrradiance, *raw_cube, raw_cube_sampler.get(), *diff_write, CubeFacePushConstants{.FaceSize = diff_size}, diff_size);

            for (uint32_t mip = 0; mip < spec_mips; ++mip) {
                const uint32_t mip_face_size = std::max(1u, spec_size >> mip);
                const PrefilterPushConstants pc{.FaceSize = mip_face_size, .SourceSize = raw_size, .Roughness = float(mip) / float(spec_mips - 1)};
                prefilter_faces(compute, pipelines.SpecularPrefilter, *raw_cube, raw_cube_sampler.get(), *spec_writes[mip], pc, mip_face_size);
            }
        }
    }
    (void)ctx.Run(std::move(command));
}

EnvironmentPrefiltered PrefilterEquirectangular(const mtl::Context &ctx, mtl::BindlessSet &slots, const Pipelines &pipelines, const DecodedImageF32 &decoded, std::string name, uint32_t mapping = 1, EnvironmentStore *batch = nullptr) {
    const mtl::AutoreleaseScope native_scope;
    constexpr auto rgba32f = MTL::PixelFormatRGBA32Float;
    const uint32_t eq_w = decoded.Width, eq_h = decoded.Height;

    auto equirect = mtl::CreateTexture2D(ctx, rgba32f, {eq_w, eq_h}, MTL::TextureUsageShaderRead);
    mtl::Upload(equirect, 0, std::as_bytes(std::span{decoded.Pixels}), eq_w * 4u * sizeof(float));
    const uint32_t diff_size = 32;
    auto diff_cube = mtl::CreateTextureCube(ctx, MTL::PixelFormatRGBA16Float, diff_size, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite);
    auto diff_write = mtl::CreateCubeMipView(diff_cube, 0);

    const uint32_t spec_size = 256, spec_mips = mtl::MipLevelCount(spec_size, spec_size);
    auto spec_cube = mtl::CreateTextureCube(ctx, MTL::PixelFormatRGBA16Float, spec_size, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite, spec_mips);
    std::vector<mtl::Texture> spec_writes;
    spec_writes.reserve(spec_mips);
    for (uint32_t mip = 0; mip < spec_mips; ++mip) {
        spec_writes.emplace_back(mtl::CreateCubeMipView(spec_cube, mip));
    }

    EnvironmentUpload upload{std::move(equirect), std::move(diff_write), std::move(spec_writes), mapping ? mapping : eq_w * 4 == eq_h * 3 ? 4u :
                                                                                                                                            1u};
    if (batch) batch->PendingEnvironments.push_back(std::move(upload));
    else Prefilter(ctx, pipelines, {&upload, 1});
    return {.DiffuseEnv = BindImage(ctx, slots, std::move(diff_cube)), .SpecularEnv = BindImage(ctx, slots, std::move(spec_cube)), .Name = std::move(name)};
}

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
        // Reverse image rows for cubemap faces.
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

static void IndexTextures(TextureStore &textures) {
    textures.Index.clear();
    for (uint32_t i = 0; i < textures.Textures.size(); ++i) textures.Index.emplace(textures.Textures[i].ImageEntity, i);
}

MTL::Texture *TextureOf(const TextureStore &textures, const ImageRead &read) {
    const auto it = textures.Index.find(read.ImageEntity);
    if (it == textures.Index.end()) return nullptr;
    const auto &entry = textures.Textures[it->second];
    return entry.View && read.Srgb != entry.Use.Srgb ? *entry.View : *entry.Texture;
}

// Both document textures and sequence members decode in parallel and submit their mip work together.
static void UploadBatch(state::Registry &r, uint32_t count, auto entry, auto decode) {
    const auto &ctx = r.Resources.get<const mtl::Context>();
    const auto &pipelines = GetPipelines(r);
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    TextureUploadBatch batch{.Ctx = ctx, .Downsample = pipelines.MipDownsample, .Encode = pipelines.Bc6hEncode};
    std::mutex upload_mutex;
    ParallelFor(count, [&](uint32_t i) {
        auto &upload = entry(i);
        const auto decoded = decode(i, upload);
        if (!decoded) return;
        if (!upload.Compressed) {
            const std::lock_guard lock{upload_mutex};
            UploadTexture(ctx, batch, slots, upload, *decoded);
            return;
        }
        // Use signed blocks for negative colors and unsigned blocks otherwise for twice the precision.
        const auto &pixels = std::get<std::vector<_Float16>>(decoded->Data);
        bool negative = false;
        for (size_t p = 0; p < pixels.size() && !negative; p += 4u) negative = pixels[p] < 0 || pixels[p + 1] < 0 || pixels[p + 2] < 0;
        const mtl::Extent2D extent{decoded->Width, decoded->Height};
        const uint32_t mip_levels = upload.Use.Mips ? mtl::MipLevelCount(extent.Width, extent.Height) : 1u;
        PendingTexture pending;
        auto &texture = upload.Texture;
        { // Transfer pixels to the source outside the lock before batching.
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
        // Release compression sources and blocks after GPU completion.
        if (batch.StagedBytes >= StagedBytesPerSubmit) SubmitTextureUploadBatch(batch);
    });
    FinishTextureUploadBatch(batch);
}

static TextureSync UploadTextures(state::Registry &r, std::unordered_map<uint32_t, ImageUse> &uses) {
    auto &textures = r.Resources.get<TextureStore>();
    TextureSync sync;
    uses.erase(InvalidSlot);
    // Revalidate textures after image, slot or read changes.
    std::erase_if(textures.Textures, [&](const TextureEntry &entry) {
        const auto *image = r.valid(entry.ImageEntity) ? r.try_get<const Image>(entry.ImageEntity) : nullptr;
        const auto use = uses.find(entry.Slot);
        const bool changed = !image || image->Slot != entry.Slot || use == uses.end() || use->second != entry.Use;
        if (changed) sync.Changed.push_back(entry.ImageEntity);
        return changed;
    });
    // Use header dimensions and alpha for pending uploads.
    for (const auto &entry : textures.Textures) uses.erase(entry.Slot);
    const auto &ctx = r.Resources.get<const mtl::Context>();
    std::vector<TextureEntry> uploads;
    uploads.reserve(uses.size());
    for (const auto [e, image] : r.view<const Image>().each()) {
        if (uploads.size() == uses.size()) break;
        if (const auto use = uses.find(image.Slot); use != uses.end()) uploads.push_back({.ImageEntity = e, .Slot = image.Slot, .Use = use->second, .TexelBits = TexelBits(ctx, image.MimeType)});
    }
    if (uploads.empty() && sync.Changed.empty()) return sync;
    std::ranges::sort(uploads, {}, &TextureEntry::Slot);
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
    // Reupload when the budget changes mip selection or compression.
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
        sync.Warnings.emplace_back(std::format("The {} textures take {:.1f} GiB whole, over the {:.1f} GiB texture budget, and {}", textures.Textures.size() + uploads.size(), gib(budget.WholeBytes), gib(budget_bytes), load));
    }

    auto &slots = r.Resources.get<mtl::BindlessSet>();
    std::vector<std::string> errors(uploads.size());
    const auto decode = [&](uint32_t i, const TextureEntry &upload) {
        const auto source = SourceOf(r, upload.ImageEntity, upload.Use.Srgb);
        auto decoded = DecodeTexture(ctx, source, EmbeddedBytes(r, source), {}, upload.Drop);
        if (!decoded) errors[i] = std::move(decoded.error());
        return decoded;
    };
    UploadBatch(r, uint32_t(uploads.size()), [&](uint32_t i) -> auto & { return uploads[i]; }, decode);
    for (uint32_t i = 0; i < uploads.size(); ++i) {
        auto &entry = uploads[i];
        sync.Changed.push_back(entry.ImageEntity);
        if (entry.Texture) continue;
        // Keep a null slot after load failure and exclude it from the texture budget.
        entry.Extent = {};
        slots.SetTextureViews(entry.Slot, nullptr, nullptr);
        const auto &image = r.get<const Image>(entry.ImageEntity);
        (image.Tile ? sync.Warnings : sync.Failures).emplace_back(std::format("Cannot load image '{}': {}", image.Name, errors[i]));
    }
    textures.Textures.append_range(uploads | std::views::as_rvalue);
    return sync;
}

// Resolve the authored file first. Range and offset belong to the reader, so two uses
// of one image can select different members while sharing the same resident pixels.
struct ImageFrames {
    using Request = FramePixels::Request;
    // Document slots are already resident and outside the streaming eviction policy.
    std::map<TextureSource, MTL::Texture *> Document;
    std::map<TextureSource, std::shared_ptr<FramePixels::Member>> Members;
    std::map<Request, std::weak_ptr<FramePixels>> Bindings;
    graph::TileDirectories Directories;
    using Decodes = std::map<TextureSource, std::expected<DecodedTexture, std::string>>;
    Decodes Next;
    std::future<void> Pending;
    uint64_t Clock{}, Budget{}, Resident{};
    std::optional<int64_t> Prefetched;
    std::atomic_bool Stopped{};
    ~ImageFrames() {
        Stopped = true;
        if (Pending.valid()) Pending.wait();
    }
    // Keep space for incoming frames and their staging pixels. Render poses hold
    // references to their members and always survive eviction.
    void Trim() {
        Resident = 0;
        std::vector<decltype(Members)::iterator> idle;
        for (auto it = Members.begin(); it != Members.end(); ++it) {
            if (auto &t = it->second->Entry.Texture) Resident += (*t)->allocatedSize();
            if (it->second.use_count() == 1) idle.push_back(it);
        }
        std::ranges::sort(idle, {}, [](auto it) { return it->second->LastUse; });
        for (auto it : idle) {
            if (Resident <= Budget / 2 && Clock - it->second->LastUse <= 8) break;
            if (auto &t = it->second->Entry.Texture) Resident -= (*t)->allocatedSize();
            Members.erase(it);
        }
    }
    void EachMember(const Request &request, const state::Registry &r, auto add) {
        const auto &source = request.Image;
        if (!(request.Flags & 8u)) add(UdimFirst, source);
        else if (source.Embedded != state::Null) {
            for (const auto &[tile, e] : r.get<const Udim>(source.Embedded).Tiles) add(tile, SourceOf(r, e, source.Srgb, source.Auto, source.Layer));
        } else {
            for (auto &[tile, path, type] : graph::UdimTiles(source.File, &Directories)) add(tile, TextureSource{std::move(path), source.Layer, state::Null, source.Srgb, source.Auto});
        }
    }
};

static ImageFrames::Request FrameRequest(const state::Registry &r, const ImageInput &input, double frame, bool predict = false) {
    const graph::ImageReader reader{r, input, predict ? std::optional{animation::FrameSeconds(r, frame)} : std::nullopt};
    const auto *read = reader.Image();
    if (!read || !r.valid(read->ImageEntity)) return {};
    auto source = SourceOf(r, read->ImageEntity, read->Srgb, read->Auto, reader.Text("layer"));
    if (IsSequence(source.File)) {
        const auto n = reader.Member(frame);
        if (!n) return {};
        source.File = FrameFile(source.File, *n);
    }
    const bool usd = reader.Operation.Node == "UsdUVTexture";
    if (usd)
        if (const auto space = reader.Text("sourceColorSpace"); !space.empty()) {
            source.Srgb = space == "sRGB";
            source.Auto = space != "raw" && !source.Srgb;
        }
    const auto u = usd ? ops::AddressMode(reader.Text("wrapS", "constant")) : reader.Text("uaddressmode", "periodic");
    const auto v = usd ? ops::AddressMode(reader.Text("wrapT", "constant")) : reader.Text("vaddressmode", "periodic");
    const auto filter = reader.Text("filtertype");
    // Clamp at the edge and let the shader supply the authored border color.
    const auto sampling = ops::ImageSampling(u == "constant" ? "clamp" : u, v == "constant" ? "clamp" : v, filter);
    const uint32_t flags = (u == "constant") | (v == "constant") << 1u | (filter == "cubic") << 2u | (source.File.contains(UdimToken) || r.all_of<Udim>(read->ImageEntity)) << 3u | usd << 4u;
    return {std::move(source), PackSampling(sampling), flags};
}

bool CanCaptureFrames(const TextureStore &textures, uint32_t samples) {
    const auto &cache = *textures.Frames;
    return cache.Resident <= cache.Budget / (samples + 1);
}

bool WaitingForImageFrame(const TextureStore &textures) {
    const auto *cache = textures.Frames.get();
    return cache && cache->Pending.valid() && cache->Pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
}

static void Prefetch(state::Registry &r, double frame) {
    const auto &textures = r.Resources.get<const TextureStore>();
    auto &cache = *textures.Frames;
    if (textures.Animated.empty() || WaitingForImageFrame(textures)) return;
    const auto &range = r.get<const TimelineRange>(state::Document);
    auto next = int64_t(std::floor(frame)) + (r.get<const TimelinePlayback>(state::Document).Reverse ? -1 : 1);
    if (next > range.EndFrame) next = range.StartFrame;
    if (next < range.StartFrame) next = range.EndFrame;
    if (cache.Prefetched == next) return;
    cache.Prefetched = next;
    cache.Next.clear();
    for (auto it : textures.Animated) {
        auto request = FrameRequest(r, it->first, double(next), true);
        if (request.Image.File.empty() || request.Image.Embedded != state::Null) continue;
        cache.EachMember(request, r, [&](uint32_t, const auto &source) {
            if (!cache.Members.contains(source) && !cache.Document.contains(source)) cache.Next.try_emplace(source);
        });
    }
    if (cache.Next.empty() || cache.Budget <= cache.Resident) {
        cache.Next.clear();
        return;
    }
    const uint64_t budget = (cache.Budget - cache.Resident) / 2 / cache.Next.size();
    const auto &ctx = r.Resources.get<const mtl::Context>();
    std::vector<ImageFrames::Decodes::iterator> jobs;
    for (auto i = cache.Next.begin(); i != cache.Next.end(); ++i) jobs.push_back(i);
    auto work = std::make_shared<std::packaged_task<void()>>([&cache, &ctx, budget, jobs = std::move(jobs)] {
        ParallelFor(uint32_t(jobs.size()), [&](uint32_t i) {
            if (!cache.Stopped) jobs[i]->second = DecodeTexture(ctx, jobs[i]->first, {}, budget);
        });
    });
    cache.Pending = work->get_future();
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ (*work)(); });
}

bool SyncImageFrames(state::Registry &r, double frame, bool rebuild, bool prefetch, bool transient) {
    auto &store = r.Resources.get<TextureStore>();
    const bool layout = !transient && std::exchange(store.FrameInputsDirty, false);
    if (!layout && !rebuild && store.Animated.empty()) return false;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    store.Changed.clear();
    if (rebuild || layout) {
        decltype(store.Inputs) inputs;
        for (const auto &[input, _] : r.Resources.get<const MaterialPatterns>().Frames) inputs.try_emplace(input);
        for (const auto &input : store.GeometryInputs) inputs.try_emplace(input);
        if (!rebuild)
            for (auto &[input, binding] : inputs)
                if (auto previous = store.Inputs.find(input); previous != store.Inputs.end()) binding = std::move(previous->second);
        store.Animated.clear();
        store.Inputs = std::move(inputs);
        if (store.Inputs.empty()) {
            store.Frames.reset();
            return false;
        }
        if (rebuild || !store.Frames) {
            auto &cache = *(store.Frames = std::make_shared<ImageFrames>());
            cache.Budget = ctx.Device->recommendedMaxWorkingSetSize() / TextureBudgetDivisor;
            for (const auto &t : store.Textures) {
                cache.Budget -= std::min(cache.Budget, TextureBytes(t.Extent, t.TexelBits, t.Use, t.Drop, t.Compressed));
                if (!t.Texture || !t.Use.Mips || (t.Compressed && t.Alpha)) continue;
                for (bool srgb : {false, true}) {
                    if (!(srgb ? t.Use.Srgb : t.Use.Linear)) continue;
                    cache.Document.emplace(SourceOf(r, t.ImageEntity, srgb), TextureOf(store, {t.ImageEntity, srgb}));
                }
            }
        }
    }
    auto &cache = *store.Frames;
    std::vector<FramePixels *> build;
    std::vector<std::pair<const TextureSource *, FramePixels::Member *>> loads;
    const bool predict = transient && frame != r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    ++cache.Clock;
    const auto update = [&](auto it) {
        auto &[input, current] = *it;
        const bool material = r.all_of<graph::MaterialGraph>(graph::GraphOf(r, input.Owner));
        if (transient && material) return;
        auto request = FrameRequest(r, input, frame, predict);
        if (current && current->Key == request) return;
        store.Changed.push_back(it);
        if (!transient && !material) InvalidateNode(r, input.Owner);
        auto &shared = cache.Bindings[request];
        current = shared.lock();
        if (current) return;
        auto binding = std::make_shared<FramePixels>();
        current = binding;
        shared = binding;
        binding->Key = std::move(request);
        if (binding->Key.Image.File.empty()) return;
        build.push_back(binding.get());
        cache.EachMember(binding->Key, r, [&](uint32_t number, TextureSource source) {
            auto [item, inserted] = cache.Members.try_emplace(std::move(source));
            auto &member = item->second;
            if (inserted) {
                member = std::make_shared<FramePixels::Member>();
                if (auto doc = cache.Document.find(item->first); doc != cache.Document.end()) member->Shared = doc->second;
                else loads.emplace_back(&item->first, member.get());
            }
            member->LastUse = cache.Clock;
            binding->Members.emplace_back(number, member);
        });
    };
    if (layout || rebuild) {
        for (auto it = store.Inputs.begin(); it != store.Inputs.end(); ++it) {
            if (graph::ImageReader{r, it->first}.Animated()) store.Animated.push_back(it);
            update(it);
        }
    } else
        for (auto it : store.Animated) update(it);
    if (store.Changed.empty()) {
        if (prefetch) Prefetch(r, frame);
        return false;
    }
    std::erase_if(cache.Bindings, [](auto &item) { return item.second.expired(); });
    if (!loads.empty()) {
        if (cache.Pending.valid() && std::ranges::any_of(loads, [&](const auto &load) { return cache.Next.contains(*load.first); })) cache.Pending.get();
        const auto available = cache.Budget - std::min(cache.Resident, cache.Budget);
        const auto budget = available / 2 / loads.size();
        const auto decode = [&](uint32_t i, TextureEntry &entry) {
            const auto &source = *loads[i].first;
            entry.Slot = InvalidSlot;
            entry.Use.Add(true, source.Srgb, true);
            if (auto next = cache.Next.find(source); next != cache.Next.end()) return std::move(next->second);
            return DecodeTexture(ctx, source, EmbeddedBytes(r, source), budget);
        };
        UploadBatch(r, uint32_t(loads.size()), [&](uint32_t i) -> auto & { return loads[i].second->Entry; }, decode);
    }
    for (auto *pixels : build) {
        if (pixels->Members.empty()) continue;
        const auto &key = pixels->Key;
        const bool tiled = key.Flags & 8u;
        if (!tiled && !pixels->Members.front().second->Get()) continue;
        pixels->Binding = mtl::ResidentBuffer{ctx, (3 + (tiled ? UdimCount : 0)) * sizeof(uint64_t)};
        auto *words = reinterpret_cast<uint64_t *>(pixels->Binding.Contents().data());
        words[0] = pixels->Binding.Address() + 24;
        words[1] = store.Samplers[key.Sampler]->gpuResourceID()._impl;
        words[2] = key.Flags;
        if (tiled) std::fill_n(words + 3, UdimCount, 0);
        for (auto &[number, member] : pixels->Members)
            if (auto *texture = member->Get()) {
                words[tiled ? 3 + number - UdimFirst : 0] = texture->gpuResourceID()._impl;
                pixels->Extent = {uint32_t(texture->width()), uint32_t(texture->height())};
            }
    }
    cache.Trim();
    if (!WaitingForImageFrame(store)) {
        cache.Next.clear();
        cache.Prefetched.reset();
    }
    if (prefetch) Prefetch(r, frame);
    ++store.FrameRevision;
    return true;
}

TextureSync SyncTextures(state::Registry &r) {
    auto &textures = r.Resources.get<TextureStore>();
    std::unordered_map<state::Entity, ImageUse> reads;
    textures.GeometryInputs.clear();
    for (const auto [e, op] : r.view<const graph::Op>().each()) {
        if (op.Images.empty() && op.Shared.empty() && !r.all_of<AnimationClips>(e)) continue;
        const auto *node = r.try_get<const graph::GraphNode>(e);
        const bool material = node && r.all_of<graph::MaterialGraph>(node->Graph);
        if (!graph::IndirectImage(r, e, op)) {
            for (const auto &[_, read] : op.Images) reads[read.ImageEntity].Add(true, read.Srgb, !material);
        } else if (node && !material) {
            const auto &def = *graph::DefinitionOf(op.Node);
            for (uint16_t s = 0; s < def.Inputs; ++s)
                if (def.Sockets[s].Types == graph::TypeBit(graph::DataType::Image)) textures.GeometryInputs.push_back(graph::FrameInput(e, op, s));
        }
    }
    for (const auto [_, program] : r.view<const graph::MaterialProgram>().each())
        for (const auto e : program.AlphaImages)
            if (const auto it = reads.find(e); it != reads.end()) it->second.Alpha = true;

    std::unordered_map<uint32_t, ImageUse> uses;
    decltype(textures.TileAddresses) sets;
    for (const auto &[e, read] : reads) {
        if (!r.valid(e)) continue;
        if (const auto *set = r.try_get<const Udim>(e)) {
            for (const auto &[_, tile] : set->Tiles) uses.emplace(r.get<const Image>(tile).Slot, read);
            if (read.Linear) sets.try_emplace({e, false});
            if (read.Srgb) sets.try_emplace({e, true});
        } else if (const auto *image = r.try_get<const Image>(e)) uses.emplace(image->Slot, read);
    }
    const auto records = r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>();
    const auto add_record = [&](const PBRMaterial &material) {
        ForEachTexture(material, [&](const ::TextureInfo &texture) {
            if (texture.Slot == InvalidSlot) return;
            const auto sampling = UnpackSampling(texture.Sampling);
            uses[texture.Slot].Add(sampling.Mip != MipFilter::None, sampling.Srgb, true);
        });
    };
    add_record(records.front());
    for (const auto [_, material] : r.view<const Material>().each()) add_record(records[material.Index]);
    auto sync = UploadTextures(r, uses);
    if (!sync.Changed.empty()) IndexTextures(textures);
    using Table = std::array<uint64_t, UdimCount>;
    auto tables = textures.Tiles.SetCount<Table>(uint32_t(sets.size()));
    uint32_t index = 0;
    for (auto &[key, address] : sets) {
        const auto [e, srgb] = key;
        Table handles{};
        for (const auto &[number, image] : r.get<const Udim>(e).Tiles)
            if (auto *texture = TextureOf(textures, {image, srgb})) handles[number - UdimFirst] = texture->gpuResourceID()._impl;
        address = (*textures.Tiles)->gpuAddress() + index * sizeof(Table);
        const auto previous = textures.TileAddresses.find(key);
        if (previous == textures.TileAddresses.end() || previous->second != address || tables[index] != handles) {
            tables[index] = handles;
            sync.Changed.push_back(e);
        }
        ++index;
    }
    textures.TileAddresses = std::move(sets);
    return sync;
}

void ReserveImageSlots(state::Registry &r) {
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    slots.Clear(SlotType::Texture);
    for (const auto [_, image] : r.view<const Image>().each())
        if (image.Slot != InvalidSlot) slots.Reserve({SlotType::Texture, image.Slot});
    auto &textures = r.Resources.get<TextureStore>();
    std::erase_if(textures.Textures, [&](const TextureEntry &entry) {
        const auto *image = r.valid(entry.ImageEntity) ? r.try_get<const Image>(entry.ImageEntity) : nullptr;
        return !image || image->Slot != entry.Slot;
    });
    IndexTextures(textures);
}

void FinishEnvironments(state::Registry &r) {
    auto &pending = r.Resources.get<EnvironmentStore>().PendingEnvironments;
    if (!pending.empty()) Prefilter(r.Resources.get<const mtl::Context>(), GetPipelines(r), pending);
    pending.clear();
}

uint32_t EnvironmentDistribution(state::Registry &r, uint32_t texture) {
    auto &store = r.Resources.get<EnvironmentStore>();
    const auto bytes = (DistributionRows(texture) * (RayEnvironmentStride + 1u) + 1u) * sizeof(float);
    auto [it, inserted] = store.Distributions.try_emplace(texture, r.Resources.get<GpuBuffers>().Ctx, bytes);
    if (inserted) {
        it->second.SetUsedSize(bytes);
        store.PendingDistributions.push_back(texture);
    }
    return it->second.Slot;
}

static std::expected<DecodedImageF32, std::string> LightImage(const state::Registry &r, const LightTexture &light) {
    const bool explicit_space = !light.ColorSpace.empty() && std::ranges::contains(mx::LinearRec709Spaces(), light.ColorSpace);
    auto decoded = DecodeImageRgba32f(r, light.ImageEntity, explicit_space ? FloatImageSamples::Stored : FloatImageSamples::Automatic);
    if (decoded && explicit_space) mx::ToLinearRec709(light.ColorSpace, std::span{decoded->Pixels});
    return decoded;
}

std::string ResolveLightAssets(state::Registry &r, state::Entity owner, const SceneLight &light, LightSource &source) {
    const auto *assets = r.try_get<const LightAssets>(owner);
    if (!assets) return {};
    auto &store = r.Resources.get<EnvironmentStore>();
    std::string error;
    if (light.Profile && light.Profile <= assets->Profiles.size()) {
        const auto &key = assets->Profiles[light.Profile - 1];
        auto [it, inserted] = store.Profiles.try_emplace(key);
        auto &profile = it->second;
        if (inserted) {
            if (auto values = ReadPhotometry(project::ResolveAsset(r, key))) {
                profile.Data.emplace(r.Resources.get<GpuBuffers>().Ctx, BytesOf(values->Table));
                profile.Gain = values->Gain;
            } else error = values.error();
        }
        if (profile.Data) {
            source.Profile = profile.Data->Slot;
            if (light.NormalizeProfile) source.ProfileGain = profile.Gain;
        }
    }
    if (light.Map && light.Map <= assets->Images.size()) {
        auto image = assets->Images[light.Map - 1];
        if (image.ImageEntity == state::Null) return error;
        if (light.Type == LightType::Dome) {
            image.Mapping = light.Mapping;
            if (auto *env = ResolveEnvironment(r, image, error)) {
                source.Texture = env->SpecularEnv.SamplerSlot;
                source.Distribution = EnvironmentDistribution(r, source.Texture);
            } else source.Intensity = 0;
        } else if (light.Type == LightType::Rectangle) {
            auto [it, inserted] = store.Panels.try_emplace(image);
            if (inserted) {
                if (auto decoded = LightImage(r, image)) {
                    const auto &ctx = r.Resources.get<const mtl::Context>();
                    auto &slots = r.Resources.get<mtl::BindlessSet>();
                    auto tex = mtl::CreateTexture2D(ctx, MTL::PixelFormatRGBA32Float, {decoded->Width, decoded->Height}, MTL::TextureUsageShaderRead);
                    mtl::Upload(tex, 0, std::as_bytes(std::span{decoded->Pixels}), decoded->Width * 4 * sizeof(float));
                    it->second = BindImage(ctx, slots, std::move(tex), SlotType::Sampler);
                } else error = decoded.error();
            }
            if (it->second) {
                source.Texture = it->second->SamplerSlot;
                source.Distribution = EnvironmentDistribution(r, ~source.Texture);
            }
        }
    }
    return error;
}

const EnvironmentPrefiltered *ResolveEnvironment(state::Registry &r, const ImageLightSource &source, std::string &error) {
    auto &store = r.Resources.get<EnvironmentStore>();
    for (const auto &[key, env] : store.Imported)
        if (key == source) return env ? &*env : nullptr;
    auto &env = store.Imported.emplace_back(source, std::nullopt).second;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    auto result = std::visit(
        overloaded{
            [&](const PrefilteredImageLight &light) { return MaterializePrefiltered(r, slots, light); },
            [&](const LightTexture &light) -> std::expected<EnvironmentPrefiltered, std::string> {
                auto decoded = LightImage(r, light);
                if (!decoded) return std::unexpected{decoded.error()};
                return PrefilterEquirectangular(ctx, slots, GetPipelines(r), *decoded, r.get<const Image>(light.ImageEntity).Name, light.Mapping, &r.Resources.get<EnvironmentStore>());
            },
            [&](std::monostate) -> std::expected<EnvironmentPrefiltered, std::string> { return BuildFlatColorEnvironment(ctx, slots, vec3{1}, "World"); },
        },
        source
    );
    if (result) return &env.emplace(std::move(*result));
    error = result.error();
    return nullptr;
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
        auto &store = r.Resources.get<EnvironmentStore>();
        const auto slot = hdri.Prefiltered->SpecularEnv.SamplerSlot;
        store.Distributions.erase(slot);
        std::erase(store.PendingDistributions, slot);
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
    // Blit private attachments to shared textures before readback.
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
    textures.Frames.reset();
    textures.Animated.clear();
    textures.Changed.clear();
    textures.GeometryInputs.clear();
    textures.Inputs.clear();
    textures.Textures.clear();
    textures.Index.clear();
    textures.TileAddresses.clear();
    textures.Tiles.SetUsedSize(0);
    r.Resources.get<mtl::BindlessSet>().Clear(SlotType::Texture);
}
