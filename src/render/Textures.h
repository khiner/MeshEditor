#pragma once

#include "gpu/IblSamplers.h"
#include "metal/Buffer.h"
#include "metal/Image.h"
#include "render/ImageRead.h"
#include "render/LightComponents.h"

#include <filesystem>

namespace mtl {
struct BindlessSet;
} // namespace mtl

inline constexpr float MaxSamplerAnisotropy{16.f};

struct ActiveSamplerAnisotropy {
    float Value{1.f};
};

struct ImageUse {
    bool Mips, Srgb, Linear, Alpha;
    void Add(bool mips, bool srgb, bool alpha) {
        Mips |= mips;
        (srgb ? Srgb : Linear) = true;
        Alpha |= alpha;
    }
    bool operator==(const ImageUse &) const = default;
};
// Missing textures indicate load failure.
// Share views across encodings except when generating distinct mip chains.
struct TextureEntry {
    state::Entity ImageEntity;
    uint32_t Slot;
    ImageUse Use;
    mtl::Texture Texture, View;
    mtl::Extent2D Extent{};
    bool Alpha{false};
    float FieldOfView{}; // ImageHeader's
    uint32_t TexelBits{0};
    uint32_t Drop{0};
    bool Compressed{false};
};

// Resolve asset references before scheduling work. Embedded sources use the document identity.
struct TextureSource {
    std::string File, Layer;
    state::Entity Embedded{state::Null};
    bool Srgb{}, Auto{}, Upright{};
    auto operator<=>(const TextureSource &) const = default;
};

struct ImageFrames;
struct FramePixels {
    struct Request {
        TextureSource Image;
        uint16_t Sampler{};
        uint32_t Flags{};
        auto operator<=>(const Request &) const = default;
    };
    struct Member {
        TextureEntry Entry;
        uint64_t LastUse{};
        MTL::Texture *Shared{}; // A document texture stays resident until the next texture sync.
        MTL::Texture *Get() const { return Shared ? Shared : *Entry.Texture; }
    };
    Request Key;
    mtl::ResidentBuffer Binding;
    mtl::Extent2D Extent{};
    std::vector<std::pair<uint32_t, std::shared_ptr<Member>>> Members;
    uint64_t Address() const { return Binding ? Binding.Address() : 0; }
};
struct TextureStore {
    std::shared_ptr<ImageFrames> Frames;
    std::map<ImageInput, std::shared_ptr<const FramePixels>> Inputs;
    // Only readers driven by the active clip or a frame pattern change between events.
    std::vector<decltype(Inputs)::iterator> Animated, Changed;
    std::vector<ImageInput> GeometryInputs;
    uint64_t FrameRevision{}, UploadRevision{};
    bool FrameInputsDirty{};
    std::vector<TextureEntry> Textures;
    std::unordered_map<state::Entity, uint32_t> Index;
    // One table of Metal texture IDs per sampled set and encoding.
    mtl::Buffer Tiles;
    std::map<std::pair<state::Entity, bool>, uint64_t> TileAddresses;
    std::vector<NS::SharedPtr<MTL::SamplerState>> Samplers;

    explicit TextureStore(mtl::BufferContext &ctx) : Tiles(ctx, 0, mtl::NoSlot{}) {}
};

struct SampledImage {
    mtl::Texture Image;
    NS::SharedPtr<MTL::SamplerState> Sampler;
    uint32_t SamplerSlot;
};

struct EnvironmentPrefiltered {
    SampledImage DiffuseEnv; // 32×32, 1 mip
    SampledImage SpecularEnv; // 256×256, 9 mips (sheen reuses this)
    std::string Name;
};

struct PhotometricProfile {
    std::optional<mtl::Buffer> Data;
    float Gain{};
};

struct HdriEntry {
    std::string Name;
    std::filesystem::path Path;
    std::optional<EnvironmentPrefiltered> Prefiltered;
};

struct EnvironmentUpload {
    mtl::Texture Source, Diffuse;
    std::vector<mtl::Texture> Specular;
    uint32_t Mapping;
};
struct EnvironmentStore {
    std::vector<HdriEntry> Hdris;
    // Cache each environment used by a shown scene or none on load failure.
    std::vector<std::pair<ImageLightSource, std::optional<EnvironmentPrefiltered>>> Imported;
    std::map<LightTexture, std::optional<SampledImage>> Panels;
    std::map<std::string, PhotometricProfile, std::less<>> Profiles;
    std::map<uint32_t, mtl::Buffer> Distributions;
    std::vector<uint32_t> PendingDistributions;
    std::vector<EnvironmentUpload> PendingEnvironments;
    EnvironmentPrefiltered EmptySceneWorld; // 1x1 flat-color cubemap, the world of a scene without an image light.
};

// Clamp a requested anisotropy to the device limit (1 when unsupported).
float ClampMaxAnisotropy(float requested);
// Apply maximum anisotropy only to samplers filtering across mip levels.
void BuildSamplers(const mtl::Context &, mtl::BindlessSet &, TextureStore &, float max_anisotropy);
struct LightSource;
void FinishEnvironments(state::Registry &);
uint32_t EnvironmentDistribution(state::Registry &, uint32_t texture);
std::string ResolveLightAssets(state::Registry &, state::Entity, const SceneLight &, LightSource &);
void ReleaseEnvironmentSamplerSlots(mtl::BindlessSet &, const EnvironmentStore &);

// Synchronous mip-0 readback in the image's native RGBA8/BGRA8 order.
std::vector<std::byte> ReadbackImageRgba8(const mtl::Context &, const mtl::Texture &, uint32_t x, uint32_t y, mtl::Extent2D);

// Return null for images unused by materials and ops.
MTL::Texture *TextureOf(const TextureStore &, const ImageRead &);
bool CanCaptureFrames(const TextureStore &, uint32_t samples);
bool WaitingForImageFrame(const TextureStore &);
bool SyncImageFrames(state::Registry &, double frame, bool rebuild, bool prefetch, bool transient = false);
struct TextureSync {
    std::vector<state::Entity> Changed;
    std::vector<std::string> Failures, Warnings;
};
// Upload each sampled image once in the encodings and mip levels required by materials and graph inputs.
// Release textures for images without readers.
// Prefer BC6H on eligible half-float images before dropping mip levels to fit half the GPU working set.
TextureSync SyncTextures(state::Registry &);
// Release unused texture slots and textures whose image lost its slot.
void ReserveImageSlots(state::Registry &);
// Cache each world or dome once, including failures.
const EnvironmentPrefiltered *ResolveEnvironment(state::Registry &, const ImageLightSource &, std::string &error);
// Release environments no longer referenced by image lights.
void ReleaseOrphanEnvironments(state::Registry &);
// Return the loaded environment or the empty world.
const EnvironmentPrefiltered &SceneWorld(const EnvironmentStore &, const ImageLight *);
void Reset(EnvironmentStore &, state::Registry &);
void Reset(TextureStore &, state::Registry &);
// Allocate a 1x1x6 cubemap (1 mip) of the given linear color.
EnvironmentPrefiltered BuildFlatColorEnvironment(const mtl::Context &, mtl::BindlessSet &, vec3 color, std::string name);
IblSamplers MakeIblSamplers(const EnvironmentPrefiltered &);

// Prefilter the named studio HDRI on first use and fall back to the first HDRI.
// Use scene world samplers when no studio HDRIs exist.
IblSamplers StudioIbl(state::Registry &, std::string_view name);
// Release studio HDRIs for prefiltering on next use.
void RebuildStudioEnvironments(state::Registry &);
