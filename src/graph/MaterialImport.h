#pragma once

#include "animation/AnimationData.h"
#include "image/MimeType.h"
#include "state/Entity.h"
#include "usd/Geom.h"

#include <expected>

namespace graph {
struct ImportedMaterial {
    state::Entity Material;
    std::vector<std::string> Primvars;
    std::vector<AnimationChannel> Channels; // Keys for record fields affected by sample times
};
struct ImageHead {
    MimeType Type;
    bool AutoSrgb;
};
struct TileFile {
    uint32_t Number;
    std::string Path;
    MimeType Type{};
};
struct ImportedImage {
    state::Entity Image{state::Null};
    ImageHead Head{};
    std::vector<TileFile> Tiles;
};
struct ShadeNetwork;
std::vector<TileFile> UdimTiles(std::string_view pattern);
// Share images by file and reuse prefetched networks and headers.
struct MaterialImport {
    float MetersPerUnit{1.f};
    std::string DocumentColorSpace;
    // Per-material assignment of named UV readers shared by all placements.
    std::map<std::string, std::map<std::string, uint32_t>, std::less<>> Texcoords;
    std::map<std::string, ImportedMaterial, std::less<>> Materials; // By Material prim path
    std::map<std::string, ImportedImage, std::less<>> Images; // By resolved file
    std::map<std::string, std::shared_ptr<const ShadeNetwork>, std::less<>> Networks; // By Material prim path
};
// Discover sibling tiles from one numbered file. Keep existing readers of a relinked set.
std::expected<state::Entity, std::string> LinkUdim(state::Registry &, const std::filesystem::path &, state::Entity set);
// Reuse images and header decoding across imports in the same context.
// Copy package members and embedded images into the document and reference other files externally.
// Prefer the authored name to the filename.
const ImportedImage &ImportImage(state::Registry &, MaterialImport &, const std::string &file, const usd::HeldImage & = {});
// Read material networks and prefetch their image headers.
void ReadNetworks(MaterialImport &, std::span<const usd::Prim> materials);
void AssignTextureSets(MaterialImport &, std::span<const std::vector<std::string_view>> bindings);
// Reuse existing imports by Material prim and represent inputs exactly with record fields or op nodes.
// Report unsupported inputs and unresolved textures as action warnings.
std::expected<ImportedMaterial, std::string> ImportMaterial(state::Registry &, usd::Prim material, MaterialImport &);
// Report individual material failures through action::Errors and fail on unreadable or material-free documents.
std::expected<std::vector<ImportedMaterial>, std::string> ImportMaterialX(state::Registry &, const std::filesystem::path &);
} // namespace graph
