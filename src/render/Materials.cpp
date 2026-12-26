#include "gpu/MaterialPattern.h"
#include "materialx/Surface.h"
#include "mesh/MeshStore.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"
#include "render/MaterialTextureSchema.h"
#include "state/Registry.h"
#include <format>

std::string_view SurfaceInputName(PbrInput input, SurfaceModel model) { return model == SurfaceModel::None ? std::string_view{} : mx::SurfaceInputs[size_t(input)].Names[size_t(model)]; }

const mx::Declaration &SurfaceDeclaration(SurfaceModel model) {
    const auto &lib = mx::Libraries();
    return lib.Declarations[mx::NodeDeclarations(lib, mx::SurfaceShaders[size_t(model)]).front()];
}

const mx::Port *SurfacePort(SurfaceModel model, PbrInput input) {
    static const std::array extensions{
        mx::Port{.Name = std::string{mx::GltfExtensionInputs[0].Name}, .Type = mx::Type::Float, .UiName = "Weight", .UiFolder = "Diffuse transmission"},
        mx::Port{.Name = std::string{mx::GltfExtensionInputs[1].Name}, .Type = mx::Type::Color3, .UiName = "Color", .UiFolder = "Diffuse transmission"},
    };
    static const auto ports = [] {
        std::array<std::array<const mx::Port *, size_t(PbrInput::Count)>, mx::SurfaceShaders.size()> result{};
        for (size_t m = 0; m < result.size(); ++m) {
            const auto &d = SurfaceDeclaration(SurfaceModel(m));
            for (size_t i = 0; i < result[m].size(); ++i) {
                const auto name = SurfaceInputName(PbrInput(i), SurfaceModel(m));
                if (name.empty()) continue;
                const auto port = mx::PortOf(d, name);
                if (port < d.Inputs.size()) result[m][i] = &d.Inputs[port];
                else if (auto it = std::ranges::find(extensions, name, &mx::Port::Name); it != extensions.end()) result[m][i] = &*it;
                if (!result[m][i] || result[m][i]->Type != mx::SurfaceInputs[i].Type) throw std::runtime_error(std::format("Unexpected surface input {}.{}", d.Node, name));
            }
        }
        return result;
    }();
    if (input == PbrInput::Displacement) model = SurfaceModel::UsdPreview;
    return model == SurfaceModel::None ? nullptr : ports[size_t(model)][size_t(input)];
}

PbrFeatureMask PbrFeaturesOf(const PBRMaterial &mat, uint64_t connections) {
    if (!HasSurface(mat)) return 0;
    if (connections & LayeredInputs) return FeatureBit(PbrFeature::LayeredBase);
    PbrFeatureMask mask{};
    constexpr auto optical_depth = PbrInputBit(PbrInput::AttenuationColor) | PbrInputBit(PbrInput::AttenuationDistance) | PbrInputBit(PbrInput::Scatter);
    const bool volume = SolidMedium(mat) || ((Transmissive(mat) || (connections & PbrInputBit(PbrInput::Transmission))) && (mat.Volume.ThicknessFactor > 0.f || (connections & PbrInputBit(PbrInput::Thickness))));
    if (volume && !FillsMesh(mat) && ((mat.GraphInputs & GraphDistribution) || (connections & optical_depth) || (mat.Volume.AttenuationDistance > 0 && (mat.Volume.AttenuationColor != vec3{1} || mat.OpenPbr.TransmissionScatter != vec3{}))))
        mask |= PbrFeature::Extinction;
    if (Transmissive(mat)) mask |= PbrFeature::Transmission;
    if (connections & DistributionInputs) {
        mask |= PbrFeature::MaterialXSurface;
        if (mat.GraphInputs & GraphDiffuseTransmission) mask |= PbrFeature::DiffuseTrans;
        return mask;
    }
    if (UnlitSurface(mat)) return 0;
    // A connected input can activate its lobe even when the stored weight is zero.
    const auto linked = [&](PbrInput input) { return (connections & PbrInputBit(input)) != 0; };
    const bool specular = mat.Model == SurfaceModel::UsdPreview && mat.SpecularWorkflow;
    if ((!specular && mat.MetallicFactor > 0.f) || linked(PbrInput::Metallic)) mask |= PbrFeature::Metal;
    if (specular || mat.MetallicFactor < 1.f || mat.MetallicTexture.Texture.Slot != InvalidSlot || mat.RoughnessTexture.Texture.Slot != InvalidSlot || linked(PbrInput::Metallic))
        mask |= PbrFeature::Dielectric;
    if (mat.Clearcoat.Factor > 0.f || linked(PbrInput::Clearcoat)) mask |= PbrFeature::Clearcoat;
    if (mat.Model == SurfaceModel::UsdPreview) return mask | PbrFeature::UsdPreview;
    if (linked(PbrInput::Transmission)) mask |= PbrFeature::Transmission;
    if (mat.Iridescence.Factor > 0.f || linked(PbrInput::Iridescence)) mask |= PbrFeature::Iridescence;
    if (mat.Anisotropy.Strength != 0.f || mat.OpenPbr.CoatAnisotropy != 0.f || linked(PbrInput::AnisotropyStrength)) mask |= PbrFeature::Anisotropy;
    if (mat.Model == SurfaceModel::OpenPbr) {
        mask |= PbrFeature::OpenPbr;
        if (linked(PbrInput::CoatAnisotropy)) mask |= PbrFeature::Anisotropy;
        if (mat.OpenPbr.SubsurfaceWeight > 0.f || mat.OpenPbr.TransmissionScatter != vec3{} || linked(PbrInput::SubsurfaceWeight) || linked(PbrInput::Scatter)) mask |= PbrFeature::DiffuseTrans;
        if (mat.OpenPbr.DiffuseRoughness > 0.f || linked(PbrInput::DiffuseRoughness)) mask |= PbrFeature::DiffuseRoughness;
        if (mat.OpenPbr.FuzzWeight > 0.f || linked(PbrInput::FuzzWeight)) mask |= PbrFeature::Fuzz;
    } else {
        if (mat.DiffuseTransmission.Factor > 0.f || linked(PbrInput::DiffuseTransmission)) mask |= PbrFeature::DiffuseTrans;
        if (mat.Sheen.ColorFactor != vec3{} || linked(PbrInput::SheenColor)) mask |= PbrFeature::Sheen;
    }
    return mask;
}

GltfModel GltfModelOf(const PBRMaterial &m) {
    const auto &o = m.OpenPbr;
    GltfModel gltf{m, {}};
    auto &g = gltf.Record;
    const auto lost = [&](bool when, const char *input) {
        if (when) gltf.Lost.emplace_back(input);
    };
    lost(m.GraphInputs & GraphVolume, "volume");
    if (m.Model == SurfaceModel::Gltf) return gltf;
    g.Model = SurfaceModel::Gltf;
    g.OpenPbr = {};
    g.Unlit = 0;
    g.DiffuseTransmission = {};
    if (m.Model == SurfaceModel::None) {
        g.BaseColorFactor.w = 0.f;
        g.AlphaMode = MaterialAlphaMode::Blend;
        return gltf;
    }
    if (m.Model == SurfaceModel::UsdPreview) {
        g.Transmission = {};
        g.Sheen = {};
        g.Anisotropy = {};
        g.Iridescence = {};
        g.Volume = {};
        g.Dispersion = 0.f;
        g.Clearcoat.NormalTexture = {};
        if (m.SpecularWorkflow) {
            g.MetallicFactor = 0.f;
            g.MetallicTexture = {};
            const float ratio = (m.Ior - 1.f) / (m.Ior + 1.f);
            if (ratio != 0.f) g.Specular.ColorFactor /= ratio * ratio;
            lost(true, "USD specular workflow");
        } else g.Specular = {};
        g.EmissiveStrength = 1.f;
        lost(m.OcclusionStrength != 1.f, "occlusion multiplier");
        lost(!m.Presence && m.AlphaMode == MaterialAlphaMode::Blend, "transparent reflection and emission");
        g.Presence = g.SpecularWorkflow = 0;
        return gltf;
    }
    // The base weight scales the base color of the diffuse and metal lobes, as glTF's base color does.
    for (uint32_t c = 0; c < 3; ++c) g.BaseColorFactor[c] = m.BaseColorFactor[c] * o.BaseWeight;
    // Account for coat roughening of the underlying specular lobe absent in glTF.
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
    // Map transmission color to glTF attenuation with depth or base color without depth.
    lost(m.Volume.AttenuationDistance <= 0.f && m.Volume.AttenuationColor != vec3{1.f} && m.Transmission.Factor > 0.f, "transmission_color");
    lost(o.TransmissionScatter != vec3{0.f} && m.Transmission.Factor > 0.f, "transmission_scatter");
    // Compute glTF dispersion as twenty divided by the Abbe number clamped to at least 1e-6.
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

std::vector<std::string> TextureUvNames(const state::Registry &r) {
    const auto *uvs = r.try_get<const TextureUvs>(state::Document);
    return uvs ? uvs->Names : std::vector{UvSetName(0), UvSetName(1)};
}
uint32_t InternTextureUv(state::Registry &r, std::string_view name) {
    auto names = TextureUvNames(r);
    const auto index = uint32_t(std::ranges::find(names, name) - names.begin());
    if (index == names.size()) {
        names.emplace_back(name);
        r.emplace_or_replace<TextureUvs>(state::Document, std::move(names));
    }
    return index;
}

state::Entity AddMaterial(state::Registry &r, const PBRMaterial &value, std::string name) {
    // Reset sampling on missing images for equal records with identical reads.
    // Preserve the coordinate set and transform for programs using their frame.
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
