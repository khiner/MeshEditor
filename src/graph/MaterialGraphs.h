#pragma once

#include "animation/AnimationData.h"
#include "gpu/MaterialPattern.h"
#include "gpu/OpDriver.h"
#include "graph/Cook.h"
#include "graph/OpNodes.h"
#include "render/Image.h"
#include "render/MaterialLodAttributes.h"

#include <deque>
#include <set>

struct PBRMaterial;
enum class SurfaceModel : uint32_t;
namespace state {
struct Registry;
} // namespace state
namespace usd {
struct KeptPrim;
} // namespace usd

namespace graph {
// Read a document image, or an output of the image op at Path.
struct MaterialImage : OpImage {
    NodePath Path;
    uint32_t Output{};
};
ImageValue ImageOf(const state::Registry &, state::Entity material, const MaterialImage &);
// Inputs is zero on faults and without a surface link. Uniform surfaces omit the per-hit numeric program.
// Base indexes the material's value block and Attributes follows attribute table order.
struct MaterialCode {
    std::optional<uint32_t> Program;
    uint32_t Needs{};
    uint64_t Inputs{};
    uint32_t Words{}, Base{};
    std::vector<MaterialImage> Images;
    std::vector<ops::Attribute> Attributes;
    std::vector<std::pair<uint32_t, state::Entity>> AttributeInputs;
};
using PartColors = std::array<vec3, VolumePartCount>;
// A program over the grids of a volume.
// It writes the parts and then a color for each that has the same value at every voxel, and is zero for a part that is zero at every voxel.
struct VolumeCode : MaterialCode {
    uint32_t Sums{}; // A bit per part that adds up grids times values that are the same at every voxel
};
// The values of a material's volume where each grid that it reads is zero, then where each in turn is one, then where each in turn is missing, and last where all are missing.
struct MaterialVolume {
    store::Hash128 Inputs{}; // Everything that the values depend on
    uint32_t Parts{}; // A bit per part that is not zero at every voxel
    std::vector<PartColors> Points{};
};
// A displacement input whose variation the patch evaluator can bound.
// Keep offsets into the live value block so animated coefficients follow the material.
struct HeightRecipe {
    enum class Operation { Add,
                           Subtract,
                           Multiply,
                           Sine,
                           Cosine };
    struct Step {
        Operation Op;
        uint32_t Word{};
    };
    std::vector<Step> Steps;
    uint32_t Component{}, Image{InvalidOffset}, Sampling{};
    bool Cubic{};
};
struct MaterialProgram : MaterialCode {
    std::unique_ptr<MaterialCode> Displacement;
    std::optional<HeightRecipe> Height;
    std::unique_ptr<VolumeCode> Volume;
    std::vector<uint32_t> Surface;
    std::vector<state::Entity> AlphaImages;
    struct Binding {
        state::Entity Owner;
        uint16_t Input;
        bool Shared, Displaced;
        uint32_t Offset;
        const AnimationChannel *Channel(const state::Registry &) const;
    };
    std::vector<Binding> Bindings; // Literal or port owning each value of the block
    uint32_t Flags{};
    BoundaryProgram Coverage, Optics, Glow;
    // Direct reads use the same image table as the surface program.
    std::optional<PatternAlpha> Alpha;
};

void RegisterMaterialGraphHandlers(state::Registry &);
// The attributes a program reads, with the names that its graph's inputs choose.
std::vector<ops::Attribute> AttributesOf(const state::Registry &shading, const MaterialCode &);
// Resolve coverage and transmission once after graph compilation and material edits.
void UpdateSurfaceModes(state::Registry &, state::Entity material);
// Invalidate previews after changing material or subgraph literals.
void NoteMaterialValues(state::Registry &, state::Entity, uint16_t);
// Any stored value may have changed.
void NoteAllMaterialValues(state::Registry &);
void NoteSharedInput(state::Registry &, state::Entity, uint16_t);
// Refresh pattern image tables after texture changes.
void UpdateFrameImages(state::Registry &);
void NoteAttributeName(state::Registry &);
void NotePatternImages(state::Registry &, std::span<const state::Entity> images);
// Material graphs with an image or text op
std::vector<state::Entity> MaterialsWithImages(const state::Registry &);
// Track graph, material record and texture changes visible in previews.
uint64_t MaterialsRevision(const state::Registry &);
// Return whether the first output at `path` converts to a preview color.
bool HasPreviewValue(state::Registry &, state::Entity material, std::span<const state::Entity> path);
// Use the first output at `path` as the borrower's default base color.
// Disable computation for an empty path, incompatible output or failed program.
void ShowNodeValue(state::Registry &, state::Registry &borrower, state::Entity material, std::span<const state::Entity> path);

// Write an edited or embedded set, or a turned sequence, once per export, with one filename pattern for all its tiles or frames.
// Clear Created on success. An abandoned export removes only the files it added.
struct ImageExport {
    std::filesystem::path Directory;
    bool Package{}, Animated{};
    static bool PackageExtension(const std::filesystem::path &);
    std::set<std::filesystem::path> Created;
    std::map<state::Entity, std::string> Patterns;
    std::map<std::string, state::Entity> ByFile;
    std::expected<std::string, std::string> WriteAsset(std::string_view name, std::span<const std::byte>, bool png = false, bool upright = false);
    // Return the path of an image or tile set, and write PNG files for a picture that its orientation turns, as other readers use the stored rows.
    std::expected<std::string, std::string> WriteImage(const state::Registry &, state::Entity);
    std::string TilePattern(const std::string &name) const;
    ~ImageExport();

private:
    std::expected<std::string, std::string> WriteTiles(const state::Registry &, state::Entity);
};
// Compare numeric shader defaults before allocating storage for an authored value.
inline bool MatchesDefault(const mx::Port &port, const auto &value) {
    const auto &words = std::get<std::vector<uint32_t>>(port.Default);
    return words.size() * sizeof(uint32_t) == sizeof(value) && std::memcmp(words.data(), &value, sizeof(value)) == 0;
}
struct MaterialXAuthoring {
    bool DisplayColor{};
    // A graph input uses its channel directly. A material input can combine two fields.
    struct Field {
        std::function<mx::Value(const PBRMaterial &)> Read;
        const AnimationChannel *A{}, *B{};
        explicit operator bool() const { return A || B; }
    };
    using Input = std::pair<uint32_t, std::string_view>;
    std::map<Input, Field> Samples;
    std::map<uint32_t, ImageInput> Readers;
    std::map<uint32_t, const usd::KeptPrim *> ShaderMetadata;
};
// Export a MaterialX graph using surface, surface_unlit, open_pbr_surface, gltf_pbr or UsdPreviewSurface.
// Preserve linked inputs, texture transforms, texture coordinates, addressing and channels and use material values elsewhere.
// Keep animated transforms at all values for stable graph structure.
// Inline subgraphs, write the images of filter ops and pass the input of a blurred field through.
std::expected<mx::MaterialDocument, std::string> MaterialXOf(const state::Registry &, state::Entity material, const PBRMaterial &record, ImageExport *images = nullptr, MaterialXAuthoring *authoring = nullptr);
// Include definitions for MeshEditor nodes used in the document.
std::expected<std::string, std::string> WriteMaterialX(const state::Registry &, state::Entity material, ImageExport * = nullptr);
// Mesh-independent inputs have a null Mesh. Write preview textures as each GPU batch completes.
// Uniform values and glTF packing use tightly packed Texels, top row first.
struct BakedInput {
    PbrInput Input;
    state::Entity Mesh;
    uint32_t Width, Height, Components;
    std::vector<float> Texels;
    std::string File;
    std::string Uv{};
    bool ApplyBaseFactor{};
};
using BakedInputs = std::vector<const BakedInput *>;
// Share mesh-independent inputs across meshes and check texture overlap with BakeConflict.
struct BakedMaterial {
    state::Entity Material, Mesh;
    BakedInputs Inputs;
    std::vector<uint32_t> Slots;
    bool DisplayColor{};
};
// Report each fallback to material values by material, input or mesh.
struct MaterialBake {
    struct PrimvarReader {
        std::string Name;
        mx::Type Type;
        mx::Value Fallback;
    };
    std::map<std::pair<state::Entity, PbrInput>, PrimvarReader> Primvars;
    struct TextureRead {
        std::string File;
        std::string Uv;
        uint32_t Sampling;
        std::string Channel;
        std::array<float, 4> Fallback, Scale, Bias;
    };
    std::map<std::pair<state::Entity, PbrInput>, TextureRead> Textures;
    std::deque<BakedInput> Inputs; // Own the results referenced by Materials.
    std::vector<BakedMaterial> Materials;
    std::vector<std::string> Unbaked;
    std::string Error;
};
float PreviewScale(PbrInput, const PBRMaterial &);
// For USD, bake only the requested bindings and share UV-only tiles across meshes.
// Extend the nearest layout value beyond mesh boundaries for mip filtering.
// Report missing UVs, unsupported texel evaluations, texture conflicts and inputs the target cannot represent.
MaterialBake BakeMaterialInputs(state::Registry &, uint32_t size, ImageExport *preview = nullptr, std::vector<BakedMaterial> bindings = {});
// Recompile changed graphs before cooking geometry and resolve named attributes after slot assignment.
void SettleMaterialGraphs(state::Registry &);
void SyncAttributeRows(state::Registry &, bool slots_changed);
// List the attributes a material reads, including what `debug_channels` show, one bit per DebugChannel.
MaterialReads MaterialReadsOf(const state::Registry &, uint32_t material, uint32_t debug_channels);
void ResetPrograms(state::Registry &);
} // namespace graph
