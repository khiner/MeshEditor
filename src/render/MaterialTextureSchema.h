#pragma once

#include "gltf/SourceAssets.h"
#include "gpu/PBRMaterial.h"

// Follow MaterialTextureSlot order with accessor, sRGB decode flag, glTF label and pointer path per texture.
// The metallic-roughness slot is the roughness texture, which glTF's packing shares with metalness.
struct MaterialTextureSlotInfo {
    ::TextureInfo &(*Get)(PBRMaterial &);
    bool Srgb;
    std::string_view Label;
    std::string_view Pointer;
};
constexpr std::array<MaterialTextureSlotInfo, MTS_Count> MaterialTextureSlots{{
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.BaseColorTexture; }, true, "baseColor", "pbrMetallicRoughness/baseColorTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.RoughnessTexture.Texture; }, false, "metallicRoughness", "pbrMetallicRoughness/metallicRoughnessTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.NormalTexture; }, false, "normal", "normalTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.OcclusionTexture.Texture; }, false, "occlusion", "occlusionTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.EmissiveTexture; }, true, "emissive", "emissiveTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Specular.Texture.Texture; }, false, "specular", "extensions/KHR_materials_specular/specularTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Specular.ColorTexture; }, true, "specularColor", "extensions/KHR_materials_specular/specularColorTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Sheen.ColorTexture; }, true, "sheenColor", "extensions/KHR_materials_sheen/sheenColorTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Sheen.RoughnessTexture.Texture; }, false, "sheenRoughness", "extensions/KHR_materials_sheen/sheenRoughnessTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Transmission.Texture.Texture; }, false, "transmission", "extensions/KHR_materials_transmission/transmissionTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.DiffuseTransmission.Texture.Texture; }, false, "diffuseTransmission", "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.DiffuseTransmission.ColorTexture; }, true, "diffuseTransmissionColor", "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionColorTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Volume.ThicknessTexture.Texture; }, false, "thickness", "extensions/KHR_materials_volume/thicknessTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Clearcoat.Texture.Texture; }, false, "clearcoat", "extensions/KHR_materials_clearcoat/clearcoatTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Clearcoat.RoughnessTexture.Texture; }, false, "clearcoatRoughness", "extensions/KHR_materials_clearcoat/clearcoatRoughnessTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Clearcoat.NormalTexture; }, false, "clearcoatNormal", "extensions/KHR_materials_clearcoat/clearcoatNormalTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Anisotropy.Texture; }, false, "anisotropy", "extensions/KHR_materials_anisotropy/anisotropyTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Iridescence.Texture.Texture; }, false, "iridescence", "extensions/KHR_materials_iridescence/iridescenceTexture"},
    {[](PBRMaterial &m) -> ::TextureInfo & { return m.Iridescence.ThicknessTexture.Texture; }, false, "iridescenceThickness", "extensions/KHR_materials_iridescence/iridescenceThicknessTexture"},
}};

// Pack metallic in roughness blue and opacity in base color alpha.
inline void UnpackGltfSlots(PBRMaterial &m) {
    m.MetallicTexture = {m.RoughnessTexture.Texture, ColorChannel::Blue};
    m.OpacityTexture = {m.BaseColorTexture, ColorChannel::Alpha};
}
inline void ForEachTexture(const PBRMaterial &m, auto &&f) {
    const auto walk = [&](this const auto &self, const auto &value) -> void {
        using T = std::remove_cvref_t<decltype(value)>;
        if constexpr (std::same_as<T, ::TextureInfo>) f(value);
        else if constexpr (field::Walkable<T>) field::ForEach(value, [&](const auto &member, auto) { self(member); });
    };
    walk(m);
}
// Material image references identify each texture slot by its byte offset in the record.
inline void ForEachTextureSlot(const PBRMaterial &m, auto &&f) {
    ForEachTexture(m, [&](const TextureInfo &t) { f(t.Slot, uint16_t(reinterpret_cast<const std::byte *>(&t.Slot) - reinterpret_cast<const std::byte *>(&m))); });
}
// Call f(texture, packed) per scalar texture with the channel from the default glTF record.
inline void ForEachTextureChannel(const PBRMaterial &m, auto &&f) {
    const auto walk = [&](this const auto &self, const auto &ours, const auto &gltf) -> void {
        using T = std::remove_cvref_t<decltype(ours)>;
        if constexpr (std::same_as<T, TextureChannel>) f(ours, gltf.Channel);
        else if constexpr (field::Walkable<T> && !std::same_as<T, ::TextureInfo>) {
            const auto &[... defaults] = gltf;
            field::ForEach(ours, [&](const auto &member, auto i) { self(member, defaults...[i]); });
        }
    };
    walk(m, PBRMaterial{});
}
// Require glTF scalar channels, metallic and roughness in one texture and applicable opacity in base color when textured.
inline bool PacksLikeGltf(const PBRMaterial &m) {
    const auto shares = [](const ::TextureInfo &a, const ::TextureInfo &b) { return a.Slot == InvalidSlot ? b.Slot == InvalidSlot : a == b; };
    const bool opaque = m.AlphaMode == MaterialAlphaMode::Opaque;
    if (!shares(m.MetallicTexture.Texture, m.RoughnessTexture.Texture) || (!opaque && !shares(m.OpacityTexture.Texture, m.BaseColorTexture))) return false;
    bool packs = true;
    ForEachTextureChannel(m, [&](const TextureChannel &t, ColorChannel packed) { packs &= t.Texture.Slot == InvalidSlot || t.Channel == packed || (opaque && &t == &m.OpacityTexture); });
    return packs;
}
