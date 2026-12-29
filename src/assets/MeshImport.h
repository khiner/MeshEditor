#pragma once

#include "mesh/MeshStore.h"

#include <filesystem>

struct ObjPlyMaterial {
    vec4 BaseColorFactor;
    float MetallicFactor, RoughnessFactor;
    std::string Name;

    // OBJ fields
    std::optional<std::filesystem::path> BaseColorTexturePath{}, NormalTexturePath{}, AlphaTexturePath{};
};

struct MeshDataWithMaterials {
    MeshData Mesh;
    MeshAttributes Attrs;
    MeshPrimitives Primitives;
    std::vector<ObjPlyMaterial> Materials;
};

std::expected<MeshDataWithMaterials, std::string> ReadMeshFile(const std::filesystem::path &);

struct SplatSource;
// Write a cloud in the layout of a trained capture, which ReadSplatPly reads.
// Its other attributes follow as float and int properties, one per component. Fail for linear colors, which the layout cannot mark.
// `element` is the header of another element, whose `rows` follow the splats.
bool WriteSplatPly(const std::filesystem::path &, const SplatSource &, std::string_view element = {}, std::span<const std::byte> rows = {});
