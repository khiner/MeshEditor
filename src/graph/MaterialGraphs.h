#pragma once

#include "animation/AnimationData.h"
#include "gpu/MaterialPattern.h"
#include "graph/Cook.h"
#include "ops/Compile.h"
#include "render/Image.h"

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
// Inputs is zero on faults. Uniform surfaces omit the per-hit numeric program.
// Base indexes the material's value block and Attributes follows attribute table order.
struct MaterialCode {
    std::optional<uint32_t> Program;
    uint32_t Needs{};
    uint64_t Inputs{};
    uint32_t Words{}, Base{};
    std::vector<ImageRead> Images;
    std::vector<ops::Attribute> Attributes;
};
struct MaterialProgram : MaterialCode {
    std::unique_ptr<MaterialCode> Displacement;
    std::vector<uint32_t> Surface;
    std::vector<state::Entity> AlphaImages;
    uint32_t Flags{};
    BoundaryProgram Coverage, Optics;
    // Direct reads use the same image table as the surface program.
    std::optional<PatternAlpha> Alpha;
};

void RegisterMaterialGraphHandlers(state::Registry &);
// Resolve coverage and transmission once after graph compilation and material edits.
void UpdateSurfaceModes(state::Registry &, state::Entity material);
// Invalidate previews after changing material or subgraph literals.
void NoteMaterialValues(state::Registry &);
// Refresh pattern image tables after texture changes.
void NotePatternImages(state::Registry &, std::span<const state::Entity> images);
// Track graph, material record and texture changes visible in previews.
uint64_t MaterialsRevision(const state::Registry &);
// Return whether the first output at `path` converts to a preview color.
bool HasPreviewValue(state::Registry &, state::Entity material, std::span<const state::Entity> path);
// Use the first output at `path` as the borrower's default base color.
// Disable computation for an empty path, incompatible output or failed program.
void ShowNodeValue(state::Registry &, state::Registry &borrower, state::Entity material, std::span<const state::Entity> path);

struct MaterialXInputChannel {
    uint32_t Node, Port;
    ChannelTarget Target;
};
// Write an edited or embedded set once per export, with one filename pattern for all its tiles.
// Clear Created on success. An abandoned export removes only the files it added.
struct ImageExport {
    std::filesystem::path Directory;
    bool Package{};
    std::set<std::filesystem::path> Created;
    std::map<state::Entity, std::string> Patterns;
    std::map<std::string, state::Entity> ByFile;
    std::expected<std::string, std::string> WriteAsset(std::string_view name, std::span<const std::byte>, bool png = false);
    std::expected<std::string, std::string> WriteTiles(const state::Registry &, state::Entity);
    ~ImageExport();
};
struct MaterialXAuthoring {
    ImageExport *Images{};
    std::vector<MaterialXInputChannel> Channels;
    std::map<uint32_t, const usd::KeptPrim *> ShaderMetadata;
};
// Export a MaterialX graph using surface, surface_unlit, open_pbr_surface, gltf_pbr or UsdPreviewSurface.
// Preserve linked inputs, texture transforms, UV sets, addressing and channels and use material values elsewhere.
// Keep animated transforms at all values for stable graph structure.
// Inline subgraphs and pass blur inputs through.
std::expected<mx::MaterialDocument, std::string> MaterialXOf(const state::Registry &, state::Entity material, const PBRMaterial &record, MaterialXAuthoring *authoring = nullptr);
// Include definitions for MeshEditor nodes used in the document.
std::expected<std::string, std::string> WriteMaterialX(const state::Registry &, state::Entity material, ImageExport * = nullptr);
// A null Mesh denotes the unit UV square and other meshes supply their first UV set.
// Store Components floats per texel in material units, top row first.
struct BakedInput {
    PbrInput Input;
    state::Entity Mesh;
    uint32_t Width, Height, Components;
    std::vector<float> Texels;
};
// Share mesh-independent inputs across meshes and check texture overlap with BakeConflict.
struct BakedMaterial {
    state::Entity Material, Mesh;
    std::vector<std::shared_ptr<const BakedInput>> Inputs;
};
// Report each fallback to material values by material, input or mesh.
struct MaterialBake {
    struct PrimvarReader {
        std::string Name;
        mx::Type Type;
        mx::Value Fallback;
    };
    std::map<std::pair<state::Entity, PbrInput>, PrimvarReader> Primvars;
    struct TiledRead {
        state::Entity Image;
        uint32_t Set, Sampling;
        std::string Channel;
        std::array<float, 4> Fallback, Scale, Bias;
    };
    std::map<std::pair<state::Entity, PbrInput>, TiledRead> Tiles;
    std::vector<BakedMaterial> Materials;
    std::vector<std::string> Unbaked;
};
// Bake `size` by `size` textures over UV set zero, sharing mesh-independent bakes over the unit square.
// Extend the nearest layout value beyond mesh boundaries for mip filtering.
// Report missing UVs, unsupported texel evaluations, texture conflicts and inputs the target cannot represent.
MaterialBake BakeMaterialInputs(state::Registry &, uint32_t size, SurfaceModel target);
// Recompile changed graphs before cooking geometry and resolve named attributes after slot assignment.
void SettleMaterialGraphs(state::Registry &);
void SyncPatternAttributes(state::Registry &, bool slots_changed);
void ResetPrograms(state::Registry &);
} // namespace graph
