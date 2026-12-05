#pragma once

#include "gpu/Types.h"

// The parameterization a material's record holds.
// An OpenPbr record's shared fields hold the open_pbr_surface inputs of the same meaning as their values: specular weight and color, thin film thickness in micrometers, the dispersion scale, and the transmission color and depth.
enum class SurfaceModel : uint32_t {
    Gltf,
    OpenPbr,
};

// The open_pbr_surface inputs without a glTF field.
// A nonzero volume thickness is a closed volume, and zero is a thin wall.
struct OpenPbr {
    float BaseWeight DEFAULT(1);
    float DiffuseRoughness DEFAULT(0);
    vec3 CoatColor DEFAULT(1);
    float CoatIor DEFAULT(1.6);
    float CoatAnisotropy DEFAULT(0);
    float CoatDarkening DEFAULT(1);
    float FuzzWeight DEFAULT(0);
    float SubsurfaceWeight DEFAULT(0);
    vec3 SubsurfaceColor DEFAULT(0.8, 0.8, 0.8);
    float SubsurfaceRadius DEFAULT(1);
    vec3 SubsurfaceRadiusScale DEFAULT(1, 0.5, 0.25);
    float SubsurfaceAnisotropy DEFAULT(0);
    vec3 TransmissionScatter DEFAULT(0);
    float TransmissionScatterAnisotropy DEFAULT(0);
    float DispersionAbbe DEFAULT(20);
};
#ifndef __METAL_VERSION__
template<> inline constexpr field::SpecTable<OpenPbr> Specs<OpenPbr>{
    {&OpenPbr::BaseWeight, {.Min = 0, .Max = 1, .Help = "Multiplier on the base color of the diffuse and metal lobes"}},
    {&OpenPbr::DiffuseRoughness, {.Min = 0, .Max = 1, .Help = "Roughness of the energy-compensated Oren-Nayar diffuse lobe"}},
    {&OpenPbr::CoatColor, {.Widget = FieldWidget::Color, .Help = "Tint of the light passing through the coat"}},
    {&OpenPbr::CoatIor, {.Min = 1, .Max = 3, .Label = "Coat IOR", .Help = "Index of refraction of the coat"}},
    {&OpenPbr::CoatAnisotropy, {.Min = 0, .Max = 1, .Help = "Directional stretching of the coat's highlights, held and exported without rendering"}},
    {&OpenPbr::CoatDarkening, {.Min = 0, .Max = 1, .Help = "Darkening of the base by light reflected back inside the coat"}},
    {&OpenPbr::FuzzWeight, {.Min = 0, .Max = 1, .Help = "Amount of the fuzz layer over the coat"}},
    {&OpenPbr::SubsurfaceWeight, {.Min = 0, .Max = 1, .Help = "Mix of subsurface scattering into the dielectric base, shaded as diffuse light"}},
    {&OpenPbr::SubsurfaceColor, {.Widget = FieldWidget::Color, .Help = "Albedo of the subsurface scattering"}},
    {&OpenPbr::SubsurfaceRadius, {.Min = 0, .Speed = 0.01f, .Widget = FieldWidget::Drag, .Help = "Mean free path of the subsurface scattering, held and exported"}},
    {&OpenPbr::SubsurfaceRadiusScale, {.Widget = FieldWidget::Color, .Help = "Per-channel multiplier on the subsurface radius, held and exported"}},
    {&OpenPbr::SubsurfaceAnisotropy, {.Min = -1, .Max = 1, .Help = "Forward or backward scattering of the subsurface, which splits a thin wall's light between reflection and transmission"}},
    {&OpenPbr::TransmissionScatter, {.Widget = FieldWidget::Color, .Help = "Scattering coefficient of the transmission volume, held and exported"}},
    {&OpenPbr::TransmissionScatterAnisotropy, {.Min = -1, .Max = 1, .Help = "Phase function anisotropy of the transmission volume, held and exported"}},
    {&OpenPbr::DispersionAbbe, {.Min = 1, .Max = 91, .Label = "Abbe number", .Help = "Abbe number of the transmission dispersion, which the dispersion scale divides"}},
};
#endif
