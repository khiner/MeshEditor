#include "gpu/PbrFeature.h"
#include "mesh/MeshStore.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"
#include "render/MaterialTextureSchema.h"
#include "state/Registry.h"

#include <cmath>
#include <format>

uint32_t PbrFeaturesOf(const PBRMaterial &mat) {
    PbrFeatureMask mask{0};
    if (mat.Transmission.Factor > 0.f || mat.Transmission.Texture.Texture.Slot != InvalidSlot) mask |= PbrFeature::Transmission;
    if (mat.Clearcoat.Factor > 0.f || mat.Clearcoat.Texture.Texture.Slot != InvalidSlot) mask |= PbrFeature::Clearcoat;
    if (mat.Model == SurfaceModel::OpenPbr) {
        mask |= PbrFeature::OpenPbr;
        // A thin wall transmits the diffuse light of its subsurface.
        if (mat.OpenPbr.SubsurfaceWeight > 0.f && mat.Volume.ThicknessFactor == 0.f) mask |= PbrFeature::DiffuseTrans;
        if (mat.OpenPbr.DiffuseRoughness > 0.f) mask |= PbrFeature::DiffuseRoughness;
        // The metal's edge tint is the specular color times the specular weight.
        const bool metal = mat.MetallicFactor > 0.f, tinted = mat.Specular.ColorFactor != vec3{1.f} || mat.Specular.ColorTexture.Slot != InvalidSlot || mat.Specular.Factor != 1.f || mat.Specular.Texture.Texture.Slot != InvalidSlot;
        if (metal && tinted) mask |= PbrFeature::MetalTint;
        if (mat.OpenPbr.FuzzWeight > 0.f) mask |= PbrFeature::Fuzz;
    } else {
        if (mat.DiffuseTransmission.Factor > 0.f || mat.DiffuseTransmission.Texture.Texture.Slot != InvalidSlot) mask |= PbrFeature::DiffuseTrans;
        if (mat.Sheen.RoughnessFactor > 0.f || mat.Sheen.ColorTexture.Slot != InvalidSlot) mask |= PbrFeature::Sheen;
    }
    if (mat.Anisotropy.Strength != 0.f || mat.Anisotropy.Texture.Slot != InvalidSlot) mask |= PbrFeature::Anisotropy;
    if (mat.Iridescence.Factor > 0.f || mat.Iridescence.Texture.Texture.Slot != InvalidSlot) mask |= PbrFeature::Iridescence;
    return mask;
}

GltfModel GltfModelOf(const PBRMaterial &m) {
    if (m.Model != SurfaceModel::OpenPbr) return {m, {}};
    const auto &o = m.OpenPbr;
    GltfModel gltf{m, {}};
    auto &g = gltf.Record;
    const auto lost = [&](bool when, const char *input) {
        if (when) gltf.Lost.emplace_back(input);
    };
    g.Model = SurfaceModel::Gltf;
    g.OpenPbr = {};
    // The base weight scales the base color of the diffuse and metal lobes, as glTF's base color does.
    for (uint32_t c = 0; c < 3; ++c) g.BaseColorFactor[c] = m.BaseColorFactor[c] * o.BaseWeight;
    // The coat roughens the specular lobe beneath it, which glTF leaves as it is.
    if (m.Clearcoat.Factor > 0.f) {
        const float r2 = m.RoughnessFactor * m.RoughnessFactor, c2 = m.Clearcoat.RoughnessFactor * m.Clearcoat.RoughnessFactor;
        g.RoughnessFactor = std::lerp(m.RoughnessFactor, std::sqrt(std::sqrt(std::min(1.f, 2.f * c2 * c2 + r2 * r2))), m.Clearcoat.Factor);
    }
    // The specular weight scales the dielectric reflectance at normal incidence, which glTF's specular color scales.
    g.Specular.Factor = 1.f;
    g.Specular.ColorFactor = m.Specular.ColorFactor * m.Specular.Factor;
    lost(m.Specular.ColorFactor != vec3{1.f} || m.Specular.ColorTexture.Slot != InvalidSlot, "specular_color");
    lost(m.Specular.Factor != 1.f && m.MetallicFactor > 0.f, "specular_weight");
    lost(m.Anisotropy.Strength > 0.f, "specular_roughness_anisotropy");
    // A transmission color with a depth is glTF's attenuation, and one without tints the surface, which glTF's base color does.
    lost(m.Volume.AttenuationDistance <= 0.f && m.Volume.AttenuationColor != vec3{1.f} && m.Transmission.Factor > 0.f, "transmission_color");
    lost(o.TransmissionScatter != vec3{0.f} && m.Transmission.Factor > 0.f, "transmission_scatter");
    // glTF's dispersion is twenty over the Abbe number, which the shader holds to at least 1e-6.
    g.Dispersion = 20.f * m.Dispersion / std::max(o.DispersionAbbe, 1e-6f);
    // A thin wall's subsurface light is diffuse transmission.
    if (o.SubsurfaceWeight > 0.f && m.Volume.ThicknessFactor == 0.f) {
        g.DiffuseTransmission.Factor = o.SubsurfaceWeight * (0.5f + 0.5f * o.SubsurfaceAnisotropy);
        g.DiffuseTransmission.ColorFactor = o.SubsurfaceColor;
    }
    lost(o.SubsurfaceWeight > 0.f, "subsurface_weight");
    lost(o.DiffuseRoughness > 0.f, "base_diffuse_roughness");
    // Fuzz is glTF's sheen, whose Charlie lobe differs from Zeltner's.
    g.Sheen.ColorFactor = m.Sheen.ColorFactor * o.FuzzWeight;
    g.Sheen.RoughnessFactor = o.FuzzWeight > 0.f ? m.Sheen.RoughnessFactor : 0.f;
    if (o.FuzzWeight == 0.f) g.Sheen.ColorTexture.Slot = g.Sheen.RoughnessTexture.Texture.Slot = InvalidSlot;
    lost(o.FuzzWeight > 0.f, "fuzz_weight");
    lost(m.Clearcoat.Factor > 0.f && o.CoatIor != 1.5f, "coat_ior");
    lost(m.Clearcoat.Factor > 0.f && o.CoatColor != vec3{1.f}, "coat_color");
    lost(m.Clearcoat.Factor > 0.f && o.CoatDarkening > 0.f, "coat_darkening");
    lost(m.Clearcoat.Factor > 0.f && o.CoatAnisotropy > 0.f, "coat_roughness_anisotropy");
    // OpenPBR's thin film thickness is in micrometers, and glTF's in nanometers.
    g.Iridescence.ThicknessMaximum = g.Iridescence.ThicknessMinimum = m.Iridescence.ThicknessMaximum * 1000.f;
    lost(m.Clearcoat.Factor > 0.f && m.EmissiveStrength > 0.f, "emission_color");
    return gltf;
}

std::vector<state::Entity> MaterialsByIndex(const state::Registry &r) {
    std::vector<state::Entity> entities(r.Resources.get<MaterialRecords>().Count<PBRMaterial>(), state::Null);
    for (const auto [e, material] : r.view<const Material>().each()) entities[material.Index] = e;
    return entities;
}
state::Entity MaterialAt(const state::Registry &r, uint32_t index) {
    for (const auto [e, material] : r.view<const Material>().each()) {
        if (material.Index == index) return e;
    }
    return state::Null;
}

uint32_t MaterialIndexOf(const state::Registry &r, state::Entity material) {
    const auto *record = r.valid(material) ? r.try_get<const Material>(material) : nullptr;
    return record ? record->Index : 0u;
}

std::string UvSetName(uint32_t index) { return index == 0u ? "st" : std::format("st{}", index); }

state::Entity AddMaterial(state::Registry &r, const PBRMaterial &value, std::string name) {
    // A texture without an image samples nothing, so it holds the default record's sampling there and materials that read the same images hold equal records.
    // Its coordinate set and transform stay, since a program reads the frame of its coordinates from them.
    auto record = value;
    const PBRMaterial defaults{};
    ForEachTexture(defaults, [&](const TextureInfo &d) {
        auto &t = *reinterpret_cast<TextureInfo *>(reinterpret_cast<std::byte *>(&record) + (reinterpret_cast<const std::byte *>(&d) - reinterpret_cast<const std::byte *>(&defaults)));
        if (t.Slot == InvalidSlot) t.Sampling = d.Sampling;
    });
    auto &materials = r.Resources.get<MaterialRecords>();
    const auto used = MaterialsByIndex(r);
    // The default record at index 0 is never free.
    const auto index = uint32_t(std::find(used.begin() + 1, used.end(), state::Null) - used.begin());
    if (index == used.size()) materials.Append(record);
    else materials.Update(std::as_bytes(std::span{&record, 1}), uint64_t(index) * sizeof(PBRMaterial));
    const auto e = r.create();
    r.emplace<Material>(e, index, std::move(name));
    r.emplace<MaterialPreview>(e);
    return e;
}

std::optional<state::Entity> DisplayedMaterial(const state::Registry &r, state::Entity mesh_entity) {
    const auto *slot = r.try_get<const MeshMaterialSlotSelection>(mesh_entity);
    if (!slot) return {};
    if (const auto *pending = r.try_get<const MeshMaterialAssignment>(mesh_entity); pending && pending->PrimitiveIndex == slot->PrimitiveIndex) return pending->Material;
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto materials = meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(GetMesh(r, mesh_entity).GetStoreId()).PrimitiveMaterials);
    if (slot->PrimitiveIndex >= materials.size()) return {};
    return MaterialAt(r, materials[slot->PrimitiveIndex]);
}
