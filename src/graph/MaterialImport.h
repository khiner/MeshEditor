#pragma once

#include "animation/AnimationData.h"
#include "image/MimeType.h"
#include "state/Entity.h"
#include "usd/Geom.h"

#include <expected>
#include <filesystem>
#include <map>

namespace graph {
struct ImportedMaterial {
    state::Entity Material;
    std::vector<std::pair<state::Entity, AnimationChannel>> Channels;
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
// A sequence and its uses share a sorted list of filenames per directory.
using TileDirectories = std::map<std::filesystem::path, std::vector<std::string>>;
std::vector<TileFile> UdimTiles(std::string_view pattern, TileDirectories *directories = nullptr);
// Share images by file and reuse prefetched networks and headers.
struct MaterialImport {
    float MetersPerUnit{1.f};
    std::string DocumentColorSpace;
    std::map<std::string, state::Entity, std::less<>> Keyed;
    std::map<std::string, ImportedImage, std::less<>> Images; // By resolved file
    std::map<std::string, std::shared_ptr<ShadeNetwork>, std::less<>> Networks; // By Material prim path
};
// The name of every frame of a numbered file, whose sequence is among `files` or beside it.
std::expected<std::filesystem::path, std::string> SequencePattern(const std::filesystem::path &, bool tiled, std::span<const std::string> files = {});
// The frames whose files a pattern names, in order.
std::vector<int> SequenceFrames(const std::filesystem::path &pattern);
// Discover sibling tiles from one numbered file. Keep existing readers of a relinked set.
std::expected<state::Entity, std::string> LinkUdim(state::Registry &, const std::filesystem::path &, state::Entity set);
// Reuse images and header decoding across imports in the same context.
// Copy package members and embedded images into the document and reference other files externally.
// Prefer the authored name to the filename.
const ImportedImage &ImportImage(state::Registry &, MaterialImport &, const std::string &file, const usd::HeldImage & = {});
// Read material networks and prefetch their image headers.
void ReadNetworks(MaterialImport &, std::span<const usd::Prim> materials);
// Consume a prefetched network unless the mesh also needs the other sidedness.
// Report unsupported inputs and unresolved textures as action warnings.
// Ignore the display primvars held by the bound gprims unless the network multiplies by them.
std::expected<ImportedMaterial, std::string> ImportMaterial(state::Registry &, usd::Prim material, MaterialImport &, uint8_t held_display = 0, bool reuse = false);
// Report individual material failures through action::Errors and fail on unreadable or material-free documents.
std::expected<std::vector<ImportedMaterial>, std::string> ImportMaterialX(state::Registry &, const std::filesystem::path &);
} // namespace graph
