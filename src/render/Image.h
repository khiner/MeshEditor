#pragma once

#include "image/ImageDecode.h"
#include "image/MimeType.h"
#include "numeric/vec2.h"
#include "state/Entity.h"

#include <map>
#include <variant>

// The source is a file by asset reference, or the bytes the document embeds.
struct Image {
    std::variant<std::string, std::vector<std::byte>> Source;
    MimeType MimeType;
    std::string Name;
    uint32_t Slot;
    bool Tile{}; // Owned by a UDIM set
};
// Count embedded images by name.
struct EmbeddedImageNames {
    std::map<std::string, uint32_t, std::less<>> Counts;
    bool Stale{}; // An image changed in place, which the counts reflect once rebuilt
};
void Reset(EmbeddedImageNames &, state::Registry &);

inline constexpr std::string_view UdimToken{"<UDIM>"};
inline constexpr uint32_t UdimFirst = 1001, UdimCount = 100;
// A tiled read shares the document's images and their texture slots.
struct Udim {
    std::string Name, Pattern;
    std::map<uint32_t, state::Entity> Tiles;
};

struct ImageRead {
    state::Entity ImageEntity{state::Null};
    bool Srgb{};
    bool operator==(const ImageRead &) const = default;
};

// Fail the document without assigning a slot if Metal's binding limit is exceeded.
// Use unique names for embedded images referenced by name.
// Default to Image and insert a number before the extension for duplicates.
state::Entity AddImage(state::Registry &, std::variant<std::string, std::vector<std::byte>> source, MimeType, std::string name, bool tile = false);
std::expected<state::Entity, std::string> AddImageFile(state::Registry &, const std::filesystem::path &, bool tile = false);
// Tiles belong to their set and cannot be selected separately.
bool IsDocumentImage(const state::Registry &, state::Entity, bool tiled);
void AppendDocumentImages(const state::Registry &, std::vector<state::Entity> &, bool tiled);
std::string ImageFile(const state::Registry &, state::Entity);
state::Entity ImageAt(const state::Registry &, uint32_t slot);
// Use storage for encoded bytes read from an external source.
std::expected<std::span<const std::byte>, std::string> EncodedImageBytes(const state::Registry &, const Image &, std::vector<std::byte> &storage);
std::optional<DecodedImage> DecodeImageRgba8(const state::Registry &, state::Entity image);

// Scale tangent axes separately in the normal map's coordinate set.
struct NormalMapRef {
    state::Entity ImageEntity;
    uint32_t TexCoord;
    numeric::vec2 Scale;
};
// Use the first primitive's material.
std::optional<NormalMapRef> MeshMaterialNormalMap(const state::Registry &, state::Entity mesh_entity);
