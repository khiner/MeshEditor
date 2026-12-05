#pragma once

#include "image/ImageDecode.h"
#include "image/MimeType.h"
#include "numeric/vec2.h"
#include "state/Entity.h"

#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

// An image node: its encoded source, its name, and its slot in the texture table that reads of it hold.
// The source is a file by asset reference, or the bytes the document embeds.
struct Image {
    std::variant<std::string, std::vector<std::byte>> Source;
    MimeType MimeType;
    std::string Name;
    uint32_t Slot;
};
// Derived: the number of images holding their bytes under each name.
struct EmbeddedImageNames {
    std::map<std::string, uint32_t, std::less<>> Counts;
    bool Stale{}; // An image changed in place, which the counts reflect once rebuilt
};
void Reset(EmbeddedImageNames &, state::Registry &);

// A read of an image node by an op: the image, and whether it decodes the image from sRGB.
struct ImageRead {
    state::Entity ImageEntity{state::Null};
    bool Srgb{};
    bool operator==(const ImageRead &) const = default;
};

// Creates an image node at a new texture slot.
// Past the slots Metal binds at once, the node holds no slot and the document fails.
// An image holding its bytes takes a name no other such image holds, since its name identifies it where a document refers to it.
// An unnamed one takes the name "Image", and a taken name gains a number before its extension.
state::Entity AddImage(state::Registry &, std::variant<std::string, std::vector<std::byte>> source, MimeType, std::string name);
// Creates an image node of the image file, or returns why it cannot.
std::expected<state::Entity, std::string> AddImageFile(state::Registry &, const std::filesystem::path &);
// The image node at the texture slot, or null.
state::Entity ImageAt(const state::Registry &, uint32_t slot);
// The image's encoded bytes, which `storage` holds when they are read from the image's source file.
std::expected<std::span<const std::byte>, std::string> EncodedImageBytes(const state::Registry &, const Image &, std::vector<std::byte> &storage);
// The image node's decoded RGBA8 pixels.
std::optional<DecodedImage> DecodeImageRgba8(const state::Registry &, state::Entity image);

// A tangent-space normal map: its image node, and the coordinate set and the scale of each tangent axis it reads with.
struct NormalMapRef {
    state::Entity ImageEntity;
    uint32_t TexCoord;
    numeric::vec2 Scale;
};
// The normal map of the mesh's first primitive's material.
std::optional<NormalMapRef> MeshMaterialNormalMap(const state::Registry &, state::Entity mesh_entity);
