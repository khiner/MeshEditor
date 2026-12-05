#include "render/Textures.h"
#include "metal/AutoreleaseScope.h"

#include "File.h"
#include "Parallel.h"
#include "Variant.h"
#include "gpu/CubeFacePushConstants.h"
#include "gpu/PrefilterPushConstants.h"
#include "image/ImageDecode.h"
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

#include "state/Registry.h"
#include <basisu_transcoder.h>
#include <format>
#include <mutex>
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

// One command carries every mip generation of a materialization pass.
struct TextureUploadBatch {
    TextureUploadBatch(const mtl::Context &ctx, const mtl::ComputePipeline &downsample) : Downsample(downsample) {
        const mtl::AutoreleaseScope native_scope;
        Cmd.emplace(ctx.Begin());
    }
    ~TextureUploadBatch() {
        const mtl::AutoreleaseScope native_scope;
        if (Encoder) Encoder->endEncoding();
        Cmd.reset();
    }
    TextureUploadBatch(const TextureUploadBatch &) = delete;
    TextureUploadBatch &operator=(const TextureUploadBatch &) = delete;

    const mtl::ComputePipeline &Downsample;
    std::optional<mtl::Command> Cmd;
    NS::SharedPtr<MTL4::ComputeCommandEncoder> Encoder;
    std::vector<mtl::MipChain> Chains;
};

// Records the texture's mip generation, which the submit completes.
void GenerateMipmaps(TextureUploadBatch &batch, const mtl::Texture &image) {
    const mtl::AutoreleaseScope native_scope;
    if (!batch.Encoder) batch.Encoder = NS::RetainPtr(batch.Cmd->BeginCompute().Pass);
    mtl::RecordMipmaps({&*batch.Cmd, batch.Encoder.get()}, batch.Downsample, batch.Chains.emplace_back(mtl::CreateMipChain(image)));
}

void SubmitTextureUploadBatch(TextureUploadBatch &batch) {
    const mtl::AutoreleaseScope native_scope;
    if (!batch.Cmd) return;
    if (const auto encoder = std::exchange(batch.Encoder, {})) encoder->endEncoding();
    // Complete uploads before immediate readback and binding.
    (void)batch.Cmd->Ctx.Run(std::move(*batch.Cmd));
    batch.Cmd.reset();
    batch.Chains.clear();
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

std::expected<DecodedTexture, std::string> TranscodeKtx2(const mtl::Context &ctx, std::span<const std::byte> bytes, bool srgb, std::string_view name) {
    // The transcoder's global tables initialize once, before any thread transcodes.
    [[maybe_unused]] static const bool transcoder_ready = (basist::basisu_transcoder_init(), true);

    basist::ktx2_transcoder transcoder;
    if (!transcoder.init(bytes.data(), uint32_t(bytes.size()))) return std::unexpected{std::format("Failed to parse KTX2 image '{}'.", name)};
    if (!transcoder.start_transcoding()) return std::unexpected{std::format("Failed to start transcoding KTX2 image '{}'.", name)};

    const auto [texture_format, basis_fmt] = SelectKtx2Format(ctx, srgb);
    const uint32_t width = transcoder.get_width(), height = transcoder.get_height();
    const uint32_t mip_levels = transcoder.get_levels();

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
        if (!transcoder.transcode_image_level(mip, 0, 0, data.data() + prev_size, block_count, basis_fmt)) {
            return std::unexpected{std::format("Failed to transcode KTX2 image '{}' mip {}.", name, mip)};
        }

        const uint32_t bytes_per_row = block_compressed ? ((mip_w + 3u) / 4u) * block_bytes : mip_w * block_bytes;
        mips.emplace_back(mip, offset, mip_bytes, bytes_per_row);
        offset += mip_bytes;
    }
    return DecodedTexture{.Data = std::move(data), .Mips = std::move(mips), .Format = texture_format, .Width = width, .Height = height, .BytesPerPixel = 0};
}

// Reads, decodes or transcodes the image on the calling thread.
// A floating-point image keeps its linear values in half floats, and any other decodes to 8-bit RGBA, stored as sRGB when a read decodes it from sRGB.
std::expected<DecodedTexture, std::string> DecodeTextureSource(const state::Registry &r, const Image &source, ImageUse use) {
    std::vector<std::byte> storage;
    const auto bytes = EncodedImageBytes(r, source, storage);
    if (!bytes) return std::unexpected{bytes.error()};
    const auto half = [](DecodedImageF16 &&image) { return DecodedTexture{.Data = std::move(image.Pixels), .Format = MTL::PixelFormatRGBA16Float, .Width = image.Width, .Height = image.Height, .BytesPerPixel = 4u * sizeof(_Float16)}; };
    switch (SniffMimeType(*bytes)) {
        case MimeType::KTX2: return TranscodeKtx2(r.Resources.get<const mtl::Context>(), *bytes, use.Srgb, source.Name);
        case MimeType::EXR:
        case MimeType::HDR: {
            auto decoded = DecodeImageRgba16f(*bytes, source.Name);
            if (!decoded) return std::unexpected{std::move(decoded.error())};
            return DecodedTexture{.Data = std::move(decoded->Pixels), .Format = MTL::PixelFormatRGBA16Float, .Width = decoded->Width, .Height = decoded->Height, .BytesPerPixel = 4u * sizeof(_Float16)};
        }
        default: {
            auto decoded = DecodeImageRgba8(*bytes, source.Name);
            if (!decoded) return std::unexpected{std::move(decoded.error())};
            return DecodedTexture{.Data = std::move(decoded->Pixels), .Format = use.Srgb ? MTL::PixelFormatRGBA8Unorm_sRGB : MTL::PixelFormatRGBA8Unorm, .Width = decoded->Width, .Height = decoded->Height, .BytesPerPixel = 4u};
        }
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
        if (mip_levels > 1) GenerateMipmaps(batch, texture);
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
std::expected<DecodedImageF32, std::string> DecodeImageRgba32f(const state::Registry &r, state::Entity entity) {
    const auto *image = r.valid(entity) ? r.try_get<const Image>(entity) : nullptr;
    if (!image) return std::unexpected{std::string{"The image does not exist."}};
    std::vector<std::byte> storage;
    const auto bytes = EncodedImageBytes(r, *image, storage);
    if (!bytes) return std::unexpected{bytes.error()};
    return ::DecodeImageRgba32f(*bytes, image->Name);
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

TextureSync SyncTextures(state::Registry &r, std::span<const ImageRead> op_reads) {
    std::map<uint32_t, ImageUse> uses;
    const auto add = [&](uint32_t slot, bool mips, bool srgb) {
        if (slot == InvalidSlot) return;
        auto &use = uses[slot];
        use.Mips |= mips;
        (srgb ? use.Srgb : use.Linear) = true;
    };
    const auto records = r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>();
    const auto add_record = [&](const PBRMaterial &material) {
        ForEachTexture(material, [&](const ::TextureInfo &texture) {
            const auto sampling = UnpackSampling(texture.Sampling);
            add(texture.Slot, sampling.Mip != MipFilter::None, sampling.Srgb);
        });
    };
    add_record(records.front());
    for (const auto [_, material] : r.view<const Material>().each()) add_record(records[material.Index]);
    // An op's read filters across mip levels.
    for (const auto &read : op_reads) {
        if (const auto *image = r.valid(read.ImageEntity) ? r.try_get<const Image>(read.ImageEntity) : nullptr) add(image->Slot, true, read.Srgb);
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
    struct Upload {
        state::Entity ImageEntity;
        uint32_t Slot;
        ImageUse Use;
    };
    // The read slots that no texture holds upload.
    for (const auto &entry : textures.Textures) uses.erase(entry.Slot);
    if (uses.empty()) return sync;
    std::vector<Upload> uploads;
    for (const auto [e, image] : r.view<const Image>().each()) {
        if (const auto use = uses.find(image.Slot); use != uses.end()) uploads.emplace_back(e, image.Slot, use->second);
    }
    std::ranges::sort(uploads, {}, &Upload::Slot);
    if (uploads.empty()) return sync;

    auto &slots = r.Resources.get<mtl::BindlessSet>();
    const auto &ctx = r.Resources.get<const mtl::Context>();
    std::vector<std::expected<TextureEntry, std::string>> results(uploads.size());
    {
        TextureUploadBatch batch{ctx, GetPipelines(r).MipDownsample};
        std::mutex upload_mutex;
        ParallelFor(uint32_t(uploads.size()), [&](uint32_t i) {
            const auto &upload = uploads[i];
            const auto decoded = DecodeTextureSource(r, r.get<const Image>(upload.ImageEntity), upload.Use);
            if (!decoded) {
                results[i] = std::unexpected{decoded.error()};
                return;
            }
            const std::lock_guard lock{upload_mutex};
            results[i] = MaterializeTextureEntry(ctx, batch, slots, upload.ImageEntity, upload.Slot, upload.Use, *decoded);
        });
        SubmitTextureUploadBatch(batch);
    }
    for (uint32_t i = 0; i < results.size(); ++i) {
        sync.Changed.push_back(uploads[i].ImageEntity);
        if (results[i]) {
            textures.Textures.emplace_back(std::move(*results[i]));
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
                const auto decoded = DecodeImageRgba32f(r, light.ImageEntity);
                if (!decoded) return std::unexpected{decoded.error()};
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
