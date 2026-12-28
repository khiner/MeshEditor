#pragma once

#include "gpu/Anisotropy.h"
#include "gpu/Clearcoat.h"
#include "gpu/DiffuseTransmission.h"
#include "gpu/Iridescence.h"
#include "gpu/MaterialAlphaMode.h"
#include "gpu/OpenPbr.h"
#include "gpu/Sheen.h"
#include "gpu/Specular.h"
#include "gpu/Transmission.h"
#include "gpu/Volume.h"

struct PBRMaterial {
    vec4 BaseColorFactor DEFAULT(1);
    TextureInfo BaseColorTexture DEFAULT(.Sampling = DefaultColorSampling);
    TextureChannel OpacityTexture DEFAULT(.Channel = ColorChannel::Alpha);
    float MetallicFactor DEFAULT(1);
    float RoughnessFactor DEFAULT(1);
    TextureChannel MetallicTexture DEFAULT(.Channel = ColorChannel::Blue);
    TextureChannel RoughnessTexture DEFAULT(.Channel = ColorChannel::Green);
    vec2 NormalScale DEFAULT(1);
    TextureInfo NormalTexture DEFAULT();
    float OcclusionStrength DEFAULT(1);
    TextureChannel OcclusionTexture DEFAULT();
    vec3 EmissiveFactor DEFAULT(0);
    float EmissiveStrength DEFAULT(1);
    TextureInfo EmissiveTexture DEFAULT(.Sampling = DefaultColorSampling);
    MaterialAlphaMode AlphaMode DEFAULT(MaterialAlphaMode::Opaque);
    float AlphaCutoff DEFAULT(0.5);
    uint32_t DoubleSided DEFAULT();
    uint32_t Unlit DEFAULT();
    uint32_t DisplayFallback DEFAULT(); // An unbound surface preview generated from display primvars
    uint32_t MeshColor DEFAULT(1);
    uint32_t MeshOpacity DEFAULT(1);
    float Ior DEFAULT(1.5);
    float Dispersion DEFAULT(0);
    Sheen Sheen DEFAULT();
    Specular Specular DEFAULT();
    Transmission Transmission DEFAULT();
    DiffuseTransmission DiffuseTransmission DEFAULT();
    Volume Volume DEFAULT();
    Clearcoat Clearcoat DEFAULT();
    Anisotropy Anisotropy DEFAULT();
    Iridescence Iridescence DEFAULT();
    SurfaceModel Model DEFAULT(SurfaceModel::Gltf);
    OpenPbr OpenPbr DEFAULT();
    uint32_t SpecularWorkflow DEFAULT();
    uint32_t Presence DEFAULT();
    float Displacement DEFAULT();
    float DisplacementScale DEFAULT(1);
    vec2 DisplacementUV DEFAULT(0);
    uint32_t GraphInputs DEFAULT();
};
GPU_CONSTANT uint32_t GraphTransmission = 1, GraphOpacity = 2, GraphDirectMask = 4, GraphDistribution = 8, GraphMedium = 16, GraphDiffuseTransmission = 32, GraphVolume = 64;
#ifdef __METAL_VERSION__
using MaterialRead = PBRMaterial;
#else
using MaterialRead = const PBRMaterial &;
#endif

inline bool HasSurface(MaterialRead m) {
    return m.Model != SurfaceModel::None || (m.GraphInputs & GraphDistribution);
}
// Arbitrary graph cutouts need the computed hit value. Defer them to the existing coverage layers.
inline bool DeferredMask(MaterialRead m) {
    return m.AlphaMode == MaterialAlphaMode::Mask && (m.GraphInputs & (GraphOpacity | GraphDirectMask)) == GraphOpacity;
}
inline bool LayeredCoverage(MaterialRead m) {
    return m.AlphaMode == MaterialAlphaMode::Blend || DeferredMask(m);
}
inline bool UnlitSurface(MaterialRead m) {
    return m.Model == SurfaceModel::Gltf && m.Unlit && !(m.GraphInputs & GraphDistribution);
}
inline bool Transmissive(MaterialRead m) {
    if (m.GraphInputs & GraphDistribution) return m.GraphInputs & GraphTransmission;
    return m.Model != SurfaceModel::UsdPreview && m.Model != SurfaceModel::None && !UnlitSurface(m) && ((m.GraphInputs & GraphTransmission) || m.Transmission.Factor > 0.f);
}
inline bool SolidMedium(MaterialRead m) {
    return Transmissive(m) && ((m.GraphInputs & GraphMedium) || (!(m.GraphInputs & GraphDistribution) && m.Volume.ThicknessFactor > 0.f));
}
// A linked volume fills the inside of a mesh in place of the surface's medium. A thin wall has no inside.
inline bool FillsMesh(MaterialRead m) {
    return (m.GraphInputs & GraphVolume) && (!Transmissive(m) || SolidMedium(m));
}
// Arbitrary lobes keep their own normals, widths and sampling probabilities.
inline bool DeferredGlass(MaterialRead m) {
    return Transmissive(m) && !(m.GraphInputs & GraphDistribution);
}
#ifdef __METAL_VERSION__
// Return the factors from a mesh's displayColor and displayOpacity.
inline float4 MeshFactor(MaterialRead m, float4 color) { return float4(m.MeshColor ? color.rgb : float3(1), m.MeshOpacity ? color.a : 1.f); }
inline bool TransparentSurface(device const PBRMaterial &m) {
    return m.Model == SurfaceModel::UsdPreview && !m.Presence && m.AlphaMode == MaterialAlphaMode::Blend;
}
inline float ForegroundWeight(device const PBRMaterial &m, float coverage) {
    return TransparentSurface(m) ? 1.0f : coverage;
}
#else
inline MaterialAlphaMode SurfaceAlphaMode(const PBRMaterial &m, bool linked) {
    if (m.Model == SurfaceModel::None) return MaterialAlphaMode::Opaque;
    if (m.Model == SurfaceModel::UsdPreview && m.AlphaCutoff > 0.f) return MaterialAlphaMode::Mask;
    return linked || m.OpacityTexture.Texture.Slot != InvalidSlot || m.BaseColorFactor.w < 1.f ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
}
template<> inline constexpr field::SpecTable<PBRMaterial> Specs<PBRMaterial>{
    {&PBRMaterial::BaseColorFactor, {.Widget = FieldWidget::Color, .Label = "Base color", .Help = "Multiplier on the base color texture. Alpha is coverage, multiplied by the opacity texture."}},
    {&PBRMaterial::BaseColorTexture, {.Help = "sRGB base color, multiplied by the base color factor"}},
    {&PBRMaterial::OpacityTexture, {.Help = "Coverage, multiplied by the base color factor's alpha"}},
    {&PBRMaterial::MetallicFactor, {.Min = 0, .Max = 1, .Label = "Metallic", .Help = "Metalness, multiplied by the metallic texture"}},
    {&PBRMaterial::RoughnessFactor, {.Min = 0, .Max = 1, .Label = "Roughness", .Help = "Roughness, multiplied by the roughness texture"}},
    {&PBRMaterial::MetallicTexture, {.Help = "Metalness"}},
    {&PBRMaterial::RoughnessTexture, {.Help = "Roughness"}},
    {&PBRMaterial::NormalScale, {.Min = -2, .Max = 2, .Help = "Multipliers on the sampled normal's X and Y"}},
    {&PBRMaterial::NormalTexture, {.Help = "Tangent-space normal map"}},
    {&PBRMaterial::OcclusionStrength, {.Min = 0, .Max = 1, .Help = "Ambient occlusion amount"}},
    {&PBRMaterial::OcclusionTexture, {.Help = "Ambient occlusion"}},
    {&PBRMaterial::EmissiveFactor, {.Widget = FieldWidget::Color, .Label = "Emissive", .Help = "Multiplier on the emissive texture"}},
    {&PBRMaterial::EmissiveStrength, {.Min = 0, .Speed = 0.01f, .Widget = FieldWidget::Drag, .Help = "Multiplier on the emitted light"}},
    {&PBRMaterial::EmissiveTexture, {.Help = "sRGB emitted color, multiplied by the emissive factor"}},
    {&PBRMaterial::AlphaMode, {.Help = "Opaque ignores alpha, Mask cuts out below the alpha cutoff, and Blend composites by alpha"}},
    {&PBRMaterial::AlphaCutoff, {.Min = 0, .Max = 1, .Help = "Alpha below which Mask mode discards the surface"}},
    {&PBRMaterial::DoubleSided, {.Widget = FieldWidget::Checkbox, .Help = "Render back faces, lit with flipped normals"}},
    {&PBRMaterial::Unlit, {.Widget = FieldWidget::Checkbox, .Help = "Shade with the base color alone, ignoring lighting"}},
    {&PBRMaterial::MeshColor, {.Widget = FieldWidget::Checkbox, .Label = "Mesh color", .Help = "Multiply the base color by the mesh's displayColor attribute"}},
    {&PBRMaterial::MeshOpacity, {.Widget = FieldWidget::Checkbox, .Label = "Mesh opacity", .Help = "Multiply coverage by the mesh's displayOpacity attribute"}},
    {&PBRMaterial::Ior, {.Min = 1, .Max = 3, .Label = "IOR", .Help = "Index of refraction"}},
    {&PBRMaterial::Dispersion, {.Min = 0, .Max = 1, .Help = "Spread of the index of refraction across wavelengths, as 20 over the Abbe number"}},
    {&PBRMaterial::Sheen, {.Help = "Back-scattering layer of cloth-like materials (KHR_materials_sheen)"}},
    {&PBRMaterial::Specular, {.Help = "Strength and color of dielectric specular reflection (KHR_materials_specular)"}},
    {&PBRMaterial::Transmission, {.Help = "Light passing through the surface, as in glass (KHR_materials_transmission)"}},
    {&PBRMaterial::DiffuseTransmission, {.Help = "Light scattering through thin surfaces, as in leaves and paper (KHR_materials_diffuse_transmission)"}},
    {&PBRMaterial::Volume, {.Help = "Thickness and absorption of the volume behind a transmissive surface (KHR_materials_volume)"}},
    {&PBRMaterial::Clearcoat, {.Help = "Clear reflective layer over the base material (KHR_materials_clearcoat)"}},
    {&PBRMaterial::Anisotropy, {.Help = "Directional stretching of specular highlights, as in brushed metal (KHR_materials_anisotropy)"}},
    {&PBRMaterial::Iridescence, {.Help = "Thin-film interference that shifts color with view angle (KHR_materials_iridescence)"}},
    {&PBRMaterial::SpecularWorkflow, {.Widget = FieldWidget::Checkbox, .Label = "Specular workflow", .Help = "Use the RGB specular color at normal incidence and white at grazing angles. Metallic has no effect in this workflow."}},
    {&PBRMaterial::Displacement, {.Help = "Move surface vertices along their normals in object space. Use subdivision for finer detail. A vector input uses the surface tangent frame."}},
    {&PBRMaterial::DisplacementUV, {.Label = "Tangent offset", .Help = "Move vertices along the surface derivatives of the first UV map. The two components are measured in UV units."}},
    {&PBRMaterial::DisplacementScale, {.Label = "Displacement scale", .Help = "Multiply the displacement before moving vertices. Negative values reverse the direction."}},
    {&PBRMaterial::Presence, {.Widget = FieldWidget::Checkbox, .Label = "Presence", .Help = "Scale the entire surface by opacity. When off, reflection and emission remain visible. A positive opacity threshold overrides this choice."}},
    {&PBRMaterial::Model, {.Help = "The surface definition supplies the parameters and units"}},
    {&PBRMaterial::OpenPbr, {.Help = "The open_pbr_surface inputs glTF has no field for, which the OpenPbr model reads"}},
};
#endif
