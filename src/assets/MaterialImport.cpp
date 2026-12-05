#include "assets/MaterialImport.h"
#include "File.h"
#include "assets/MeshImport.h"
#include "image/MimeType.h"
#include "project/Assets.h"
#include "render/GpuBuffers.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "render/MaterialTextureSchema.h"
#include "state/Registry.h"
#include <format>
std::expected<std::vector<uint32_t>, std::string> ImportObjPlyMaterials(state::Registry &r, std::span<const ObjPlyMaterial> materials, const std::filesystem::path &mesh_path) {
    std::map<std::filesystem::path, MimeType> texture_formats;
    const auto texture_path_of = [&](const std::filesystem::path &path) {
        return (path.is_relative() ? mesh_path.parent_path() / path : path).lexically_normal();
    };
    const auto check_texture = [&](const std::optional<std::filesystem::path> &source_path, std::string_view material_name, std::string_view texture_label) -> std::expected<void, std::string> {
        if (!source_path) return {};
        const auto path = texture_path_of(*source_path);
        if (texture_formats.contains(path)) return {};
        const auto read = File::Read(path);
        if (!read) return std::unexpected{std::format("Cannot read OBJ texture '{}' for material '{}' ({}): {}", path.string(), material_name, texture_label, read.error())};
        const auto mime = SniffMimeType(*read);
        if (mime == MimeType::None) return std::unexpected{std::format("OBJ texture '{}' is not in a supported image format.", path.string())};
        texture_formats.emplace(path, mime);
        return {};
    };
    for (const auto &source : materials) {
        if (const auto checked = check_texture(source.BaseColorTexturePath, source.Name, "baseColor"); !checked) return std::unexpected{checked.error()};
        if (const auto checked = check_texture(source.NormalTexturePath, source.Name, "normal"); !checked) return std::unexpected{checked.error()};
        if (const auto checked = check_texture(source.AlphaTexturePath, source.Name, "alpha"); !checked) return std::unexpected{checked.error()};
    }

    // Each texture file is one image node, which a slot reads repeating and filtered linearly across mip levels.
    std::map<std::filesystem::path, uint32_t> image_slots;
    const auto read_image = [&](const std::optional<std::filesystem::path> &source_texture_path, bool srgb) -> ::TextureInfo {
        if (!source_texture_path) return {};
        const auto texture_path = texture_path_of(*source_texture_path);
        auto [slot, adding] = image_slots.try_emplace(texture_path, InvalidSlot);
        if (adding) slot->second = r.get<const Image>(AddImage(r, project::AssetReference(r, texture_path).string(), texture_formats.at(texture_path), texture_path.filename().string())).Slot;
        return {.Slot = slot->second, .Sampling = srgb ? DefaultColorSampling : DefaultSampling};
    };

    std::vector<uint32_t> scene_material_indices(materials.size(), 0u);
    r.Resources.get<MaterialRecords>().Reserve((r.Resources.get<MaterialRecords>().Count<PBRMaterial>() + materials.size()) * sizeof(PBRMaterial));
    for (uint32_t material_index = 0; material_index < materials.size(); ++material_index) {
        const auto &source = materials[material_index];
        const auto material_name = source.Name.empty() ? std::format("Material{}", material_index) : source.Name;
        const auto alpha_texture = read_image(source.AlphaTexturePath, false);
        PBRMaterial material{
            .BaseColorFactor = source.BaseColorFactor,
            .BaseColorTexture = read_image(source.BaseColorTexturePath, true),
            .MetallicFactor = std::clamp(source.MetallicFactor, 0.f, 1.f),
            .RoughnessFactor = std::clamp(source.RoughnessFactor, 0.f, 1.f),
            .NormalTexture = read_image(source.NormalTexturePath, false),
            .AlphaMode = (source.BaseColorFactor.w < 1.f || alpha_texture.Slot != InvalidSlot) ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque,
        };
        UnpackGltfSlots(material);
        // An alpha texture's alpha channel is the coverage.
        if (alpha_texture.Slot != InvalidSlot) material.OpacityTexture = {.Texture = alpha_texture, .Channel = ColorChannel::Alpha};
        const auto entity = AddMaterial(r, material, material_name);
        scene_material_indices[material_index] = r.get<const Material>(entity).Index;
    }

    return scene_material_indices;
}
