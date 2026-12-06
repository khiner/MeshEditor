#pragma once

#include "animation/AnimationData.h"
#include "image/MimeType.h"
#include "state/Entity.h"
#include "usd/Geom.h"

#include <expected>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace graph {
// A material built from a shading network, and the primvar name of each texture coordinate set it reads, by set index.
struct ImportedMaterial {
    state::Entity Material;
    std::vector<std::string> Primvars;
    std::vector<AnimationChannel> Channels; // Keys of the record fields its time-sampled inputs vary
};
// The type an image file's header holds, and whether it leaves the image decoding from sRGB.
struct ImageHead {
    MimeType Type;
    bool AutoSrgb;
};
// An image an import reads, and its file's header.
struct ImportedImage {
    state::Entity Image;
    ImageHead Head;
};
struct ShadeNetwork;
// The materials and images one import builds, which materials reading one file share.
// Networks and Heads hold what the import read ahead of building them.
struct MaterialImport {
    std::string DocumentColorSpace;
    std::map<std::string, ImportedMaterial, std::less<>> Materials; // By Material prim path
    std::map<std::string, ImportedImage, std::less<>> Images; // By resolved file
    std::map<std::string, std::shared_ptr<const ShadeNetwork>, std::less<>> Networks; // By Material prim path
    std::map<std::string, ImageHead, std::less<>> Heads; // By resolved file
};
// The image of a file or package member, which the imports sharing the context share, with its header's sRGB decoding read once.
// A package member's bytes and an embedded image's file copy into the document, and another file is an asset reference.
// The image takes its held name, or else its file's name.
const ImportedImage &ImportImage(state::Registry &, MaterialImport &, const std::string &file, const usd::HeldImage & = {});
// Reads the shading networks of the Material prims, and in parallel the headers of the image files they read, for an import of the materials.
void ReadNetworks(MaterialImport &, std::span<const usd::Prim> materials);
// The material of a UsdShade Material prim, created through the component writes of the material and node actions.
// Its record holds each surface input the record expresses exactly, and op nodes compute the others.
// The import gives the material it built for the prim already.
// Inputs the material does not express and texture files that do not resolve are reported as action warnings.
std::expected<ImportedMaterial, std::string> ImportMaterial(state::Registry &, usd::Prim material, MaterialImport &);
// Adds each material of a MaterialX document, reporting each it cannot build through action::Errors.
// Fails when the document does not open or holds no material.
std::expected<std::vector<ImportedMaterial>, std::string> ImportMaterialX(state::Registry &, const std::filesystem::path &);
} // namespace graph
