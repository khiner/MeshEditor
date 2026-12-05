#pragma once

#include "gltf/GltfSchema.h"
#include "gpu/TextureInfo.h"
#include "state/Entity.h"

#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>

// Source-form glTF data retained for round-trip serialization.

// Material texture slots in MaterialSourceMeta::TextureSlots order.
enum MaterialTextureSlot : uint8_t {
    MTS_BaseColor,
    MTS_MetallicRoughness,
    MTS_Normal,
    MTS_Occlusion,
    MTS_Emissive,
    MTS_Specular,
    MTS_SpecularColor,
    MTS_SheenColor,
    MTS_SheenRoughness,
    MTS_Transmission,
    MTS_DiffuseTransmission,
    MTS_DiffuseTransmissionColor,
    MTS_VolumeThickness,
    MTS_Clearcoat,
    MTS_ClearcoatRoughness,
    MTS_ClearcoatNormal,
    MTS_Anisotropy,
    MTS_Iridescence,
    MTS_IridescenceThickness,
    MTS_Count,
};

namespace gltf {
// TexCoord contains the extension override or base value.
struct TextureTransformMeta {
    bool SourceHadExtension{};
    uint32_t SourceBaseTexCoord{};
    std::optional<uint32_t> SourceTexCoordOverride{};
};

// Source data of an imported material that its record in the material buffer does not hold, on the material entity.
struct MaterialSourceMeta {
    std::array<TextureTransformMeta, 5> BaseSlotMeta{}; // BaseColor..Emissive
    // The index into SourceAssets::Textures of the texture each slot read when its document was loaded.
    std::array<uint32_t, MTS_Count> TextureSlots = [] { std::array<uint32_t, MTS_Count> a; a.fill(InvalidSlot); return a; }();
    bool NameWasEmpty{};
    bool ImplicitDefault{}; // glTF's material for primitives without a material reference.

    enum ExtensionBit : uint16_t {
        ExtIor = 1u << 0,
        ExtDispersion = 1u << 1,
        ExtEmissiveStrength = 1u << 2,
        ExtSheen = 1u << 3,
        ExtSpecular = 1u << 4,
        ExtTransmission = 1u << 5,
        ExtDiffuseTransmission = 1u << 6,
        ExtVolume = 1u << 7,
        ExtClearcoat = 1u << 8,
        ExtAnisotropy = 1u << 9,
        ExtIridescence = 1u << 10,
    };
    uint16_t ExtensionPresence{};
};

// How a glTF document stored an image node: its bytes in a data URI rather than a buffer view, for a file a declared MIME type, and its extras.
// An image node without one stores its bytes in a buffer view or a file without a declared MIME type, and has no extras.
struct ImageSourceMeta {
    bool DataUri{};
    bool DeclaredMimeType{};
    bool Unnamed{}; // The document names no image holding its bytes, which the load names
    std::string Extras{}; // Minified JSON.
};
enum class SamplerFilter : uint8_t {
    Nearest,
    Linear,
    NearestMipMapNearest,
    LinearMipMapNearest,
    NearestMipMapLinear,
    LinearMipMapLinear,
};
// A glTF sampler as its document wrote it.
struct SourceSampler {
    std::optional<SamplerFilter> MagFilter, MinFilter;
    TextureWrap WrapS, WrapT;
    std::string Name;
};
// A glTF texture: its sampler, by index into SourceAssets::Samplers, and its image nodes, one per encoding its document holds, in order of preference.
struct SourceTexture {
    std::optional<uint32_t> Sampler;
    std::vector<state::Entity> Images;
    std::string Name;
};
// The sampling of a read of a texture with the sampler, or of a texture without one, which glTF filters linearly across mip levels and repeats.
constexpr TextureSampling SamplingOf(const SourceSampler *sampler, bool srgb) {
    if (!sampler) return {.Srgb = srgb};
    const auto min = sampler->MinFilter.value_or(SamplerFilter::LinearMipMapLinear);
    const bool linear_min = min == SamplerFilter::Linear || min == SamplerFilter::LinearMipMapNearest || min == SamplerFilter::LinearMipMapLinear;
    const auto mip = min == SamplerFilter::Nearest || min == SamplerFilter::Linear              ? MipFilter::None :
        min == SamplerFilter::NearestMipMapNearest || min == SamplerFilter::LinearMipMapNearest ? MipFilter::Nearest :
                                                                                                  MipFilter::Linear;
    return {
        .WrapS = sampler->WrapS,
        .WrapT = sampler->WrapT,
        .MagFilter = sampler->MagFilter == SamplerFilter::Nearest ? TextureFilter::Nearest : TextureFilter::Linear,
        .MinFilter = linear_min ? TextureFilter::Linear : TextureFilter::Nearest,
        .Mip = mip,
        .Srgb = srgb,
    };
}

// Source-form scene data retained on the document entity.
// Samplers and Textures hold the glTF samplers and textures of the last loaded document, which an export writes again where a read still equals its texture.
struct SourceAssets {
    std::string Copyright, Generator, MinVersion;
    std::string AssetExtras, AssetExtensions; // Minified JSON.
    std::vector<std::string> ExtensionsRequired;
    std::map<uint64_t, std::string> ExtrasByEntity; // Ordered for deterministic snapshots.
    std::vector<SourceSampler> Samplers;
    std::vector<SourceTexture> Textures;
};
} // namespace gltf
