#pragma once

#include "gpu/IblSamplers.h"
#include "metal/Image.h"
#include "render/LightComponents.h"

#include "state/Entity.h"
#include <expected>
#include <filesystem>
#include <optional>

namespace mtl {
struct BindlessSet;
} // namespace mtl
struct ImageRead;

inline constexpr float MaxSamplerAnisotropy{16.f};

struct ActiveSamplerAnisotropy {
    float Value{1.f};
};

// How the reads of an image sample it: across mip levels, decoding from sRGB, without decoding, and whether any takes its alpha.
struct ImageUse {
    bool Mips, Srgb, Linear, Alpha;
    bool operator==(const ImageUse &) const = default;
};
// The GPU texture of an image node that some read samples, at the image's slot, or none for an image that failed to load.
// An image read both with and without sRGB decoding has a view of its texture in the other encoding, or a texture of its own there where its mip chain is generated.
struct TextureEntry {
    state::Entity ImageEntity;
    uint32_t Slot;
    ImageUse Use;
    mtl::Texture Texture, View;
    // The image's own extent, whether it holds alpha, and the bits of each texel its uncompressed texture stores.
    mtl::Extent2D Extent{};
    bool Alpha{false};
    uint32_t TexelBits{0};
    // The mip levels the texture budget drops from the image, and whether its texture holds BC6H blocks.
    uint32_t Drop{0};
    bool Compressed{false};
};

struct TextureStore {
    std::vector<TextureEntry> Textures;
    // The sampler of each sampling state, at its index in the bindless sampler table.
    std::vector<NS::SharedPtr<MTL::SamplerState>> Samplers;

    TextureStore() = default;
    TextureStore(const TextureStore &) = delete;
    TextureStore &operator=(const TextureStore &) = delete;
    TextureStore(TextureStore &&) = default;
    TextureStore &operator=(TextureStore &&) = default;
};

struct CubemapEntry {
    mtl::Texture Image;
    NS::SharedPtr<MTL::SamplerState> Sampler;
    uint32_t SamplerSlot;
};

struct EnvironmentPrefiltered {
    CubemapEntry DiffuseEnv; // 32×32, 1 mip
    CubemapEntry SpecularEnv; // 256×256, 9 mips (sheen reuses this)
    std::string Name;
};

struct HdriEntry {
    std::string Name;
    std::filesystem::path Path;
    std::optional<EnvironmentPrefiltered> Prefiltered;
};

struct EnvironmentStore {
    std::vector<HdriEntry> Hdris;
    // The environment of each image light source a shown scene has drawn with, or none for a source that failed to load.
    std::vector<std::pair<ImageLightSource, std::optional<EnvironmentPrefiltered>>> Imported;
    EnvironmentPrefiltered EmptySceneWorld; // 1x1 flat-color cubemap, the world of a scene without an image light.

    EnvironmentStore() = default;
    EnvironmentStore(const EnvironmentStore &) = delete;
    EnvironmentStore &operator=(const EnvironmentStore &) = delete;
    EnvironmentStore(EnvironmentStore &&) = default;
    EnvironmentStore &operator=(EnvironmentStore &&) = default;
};

// Clamp a requested anisotropy to the device limit (1 when unsupported).
float ClampMaxAnisotropy(float requested);
// Creates the sampler of each sampling state at the max anisotropy, which applies to the states that filter across mip levels.
void BuildSamplers(const mtl::Context &, mtl::BindlessSet &, TextureStore &, float max_anisotropy);
void ReleaseEnvironmentSamplerSlots(mtl::BindlessSet &, const EnvironmentStore &);

// Synchronous mip-0 readback in the image's native RGBA8/BGRA8 order.
std::vector<std::byte> ReadbackImageRgba8(const mtl::Context &, const mtl::Texture &, uint32_t x, uint32_t y, mtl::Extent2D);

// The texture of the image node in the encoding the read decodes, or null for an image no material or op read samples.
MTL::Texture *TextureOf(const TextureStore &, const ImageRead &);
// The images whose textures a sync uploaded or released, the reason of each upload that failed, and how the texture budget reduced the uploads.
struct TextureSync {
    std::vector<state::Entity> Changed;
    std::vector<std::string> Failures;
    std::optional<std::string> Reduction;
};
// Uploads each image that a read of a material record or of `op_reads` samples, once, in the encodings and with the mip levels its reads take.
// A record's read takes the image's alpha, and an op's read takes it where `alpha_images` holds the image.
// Releases the texture of each image no read samples.
// The read images' textures fit half of the GPU's working set: whole and uncompressed if they fit, else BC6H compressed where the image is half-float and no read takes an alpha it holds, whole if that fits and else no wider than one power-of-two size.
TextureSync SyncTextures(state::Registry &, std::span<const ImageRead> op_reads, std::span<const state::Entity> alpha_images);
// Holds the texture slot of each image node and releases every other one, and releases each texture whose image no longer holds its slot.
void ReserveImageSlots(state::Registry &);
// Decodes and prefilters the image light's source into cubemaps at two new cube sampler slots.
std::expected<EnvironmentPrefiltered, std::string> MaterializeImageLight(state::Registry &, const ImageLightSource &);
// Releases every imported environment, so each shown scene's image light loads its source again.
void ResetImportedEnvironments(state::Registry &);
// Releases the environment of each source no image light holds.
void ReleaseOrphanEnvironments(state::Registry &);
// The world a scene with the image light draws: its source's environment once loaded, and else the empty world.
const EnvironmentPrefiltered &SceneWorld(const EnvironmentStore &, const ImageLight *);
// Releases the imported and pending scene worlds and selects the empty one.
void Reset(EnvironmentStore &, state::Registry &);
// Releases the image textures and every texture slot.
void Reset(TextureStore &, state::Registry &);
// Allocate a 1x1x6 cubemap (1 mip) of the given linear color.
EnvironmentPrefiltered BuildFlatColorEnvironment(const mtl::Context &, mtl::BindlessSet &, vec3 color, std::string name);
IblSamplers MakeIblSamplers(const EnvironmentPrefiltered &);

// The samplers of the named studio HDRI, or of the first HDRI when none has the name, prefiltering it on first use.
// Without studio HDRIs, the scene world's samplers.
IblSamplers StudioIbl(state::Registry &, std::string_view name);
// Releases every prefiltered studio HDRI, which the next frame that shows one prefilters again.
void RebuildStudioEnvironments(state::Registry &);
