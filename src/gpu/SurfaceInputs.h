#pragma once

// Shared socket identity, shape and names in the three MaterialX surface interfaces.
// Empty names mark inputs absent from that model.
// C++ also binds the value, optional texture and enclosing PBRMaterial member. Tangents come from geometry.
// The runtime Metal loader expands each header once, so reuse this list for the enum and its width mask.
#define SURFACE_INPUTS(X)                                                                                                                                                 \
    X(BaseColor, Color3, "base_color", "base_color", "diffuseColor", &M::BaseColorFactor, &M::BaseColorTexture)                                                           \
    X(Metallic, Float, "metallic", "base_metalness", "metallic", &M::MetallicFactor, &M::MetallicTexture)                                                                 \
    X(Roughness, Float, "roughness", "specular_roughness", "roughness", &M::RoughnessFactor, &M::RoughnessTexture)                                                        \
    X(Normal, Normal3, "normal", "geometry_normal", "normal", &M::NormalScale, &M::NormalTexture)                                                                         \
    X(Occlusion, Float, "occlusion", "", "occlusion", &M::OcclusionStrength, &M::OcclusionTexture)                                                                        \
    X(Specular, Float, "specular", "specular_weight", "", &Specular::Factor, &Specular::Texture, &M::Specular)                                                            \
    X(SpecularColor, Color3, "specular_color", "specular_color", "specularColor", &Specular::ColorFactor, &Specular::ColorTexture, &M::Specular)                          \
    X(Alpha, Float, "alpha", "geometry_opacity", "opacity", &M::BaseColorFactor, &M::OpacityTexture)                                                                      \
    X(Iridescence, Float, "iridescence", "thin_film_weight", "", &Iridescence::Factor, &Iridescence::Texture, &M::Iridescence)                                            \
    X(IridescenceThickness, Float, "iridescence_thickness", "thin_film_thickness", "", &Iridescence::ThicknessMaximum, &Iridescence::ThicknessTexture, &M::Iridescence)   \
    X(SheenColor, Color3, "sheen_color", "fuzz_color", "", &Sheen::ColorFactor, &Sheen::ColorTexture, &M::Sheen)                                                          \
    X(SheenRoughness, Float, "sheen_roughness", "fuzz_roughness", "", &Sheen::RoughnessFactor, &Sheen::RoughnessTexture, &M::Sheen)                                       \
    X(Clearcoat, Float, "clearcoat", "coat_weight", "clearcoat", &Clearcoat::Factor, &Clearcoat::Texture, &M::Clearcoat)                                                  \
    X(ClearcoatRoughness, Float, "clearcoat_roughness", "coat_roughness", "clearcoatRoughness", &Clearcoat::RoughnessFactor, &Clearcoat::RoughnessTexture, &M::Clearcoat) \
    X(ClearcoatNormal, Normal3, "clearcoat_normal", "geometry_coat_normal", "", &Clearcoat::NormalScale, &Clearcoat::NormalTexture, &M::Clearcoat)                        \
    X(Emissive, Color3, "emissive", "emission_color", "emissiveColor", &M::EmissiveFactor, &M::EmissiveTexture)                                                           \
    X(Thickness, Float, "thickness", "", "", &Volume::ThicknessFactor, &Volume::ThicknessTexture, &M::Volume)                                                             \
    X(AnisotropyStrength, Float, "anisotropy_strength", "specular_roughness_anisotropy", "", &Anisotropy::Strength, &Anisotropy::Texture, &M::Anisotropy)                 \
    X(AnisotropyRotation, Float, "anisotropy_rotation", "", "", &Anisotropy::Rotation, nullptr, &M::Anisotropy)                                                           \
    X(SubsurfaceWeight, Float, "", "subsurface_weight", "", &OpenPbr::SubsurfaceWeight, nullptr, &M::OpenPbr)                                                             \
    X(SubsurfaceColor, Color3, "", "subsurface_color", "", &OpenPbr::SubsurfaceColor, nullptr, &M::OpenPbr)                                                               \
    X(CoatColor, Color3, "", "coat_color", "", &OpenPbr::CoatColor, nullptr, &M::OpenPbr)                                                                                 \
    X(Ior, Float, "ior", "specular_ior", "ior", &M::Ior)                                                                                                                  \
    X(Transmission, Float, "transmission", "transmission_weight", "", &Transmission::Factor, &Transmission::Texture, &M::Transmission)                                    \
    X(FilmIor, Float, "iridescence_ior", "thin_film_ior", "", &Iridescence::Ior, nullptr, &M::Iridescence)                                                                \
    X(EmissiveStrength, Float, "emissive_strength", "emission_luminance", "", &M::EmissiveStrength)                                                                       \
    X(Dispersion, Float, "dispersion", "transmission_dispersion_scale", "", &M::Dispersion)                                                                               \
    X(AttenuationColor, Color3, "attenuation_color", "transmission_color", "", &Volume::AttenuationColor, nullptr, &M::Volume)                                            \
    X(AttenuationDistance, Float, "attenuation_distance", "transmission_depth", "", &Volume::AttenuationDistance, nullptr, &M::Volume)                                    \
    X(Displacement, Float, "", "", "displacement", &M::Displacement)                                                                                                      \
    X(BaseWeight, Float, "", "base_weight", "", &OpenPbr::BaseWeight, nullptr, &M::OpenPbr)                                                                               \
    X(DiffuseRoughness, Float, "", "base_diffuse_roughness", "", &OpenPbr::DiffuseRoughness, nullptr, &M::OpenPbr)                                                        \
    X(CoatIor, Float, "", "coat_ior", "", &OpenPbr::CoatIor, nullptr, &M::OpenPbr)                                                                                        \
    X(CoatDarkening, Float, "", "coat_darkening", "", &OpenPbr::CoatDarkening, nullptr, &M::OpenPbr)                                                                      \
    X(CoatAnisotropy, Float, "", "coat_roughness_anisotropy", "", &OpenPbr::CoatAnisotropy, nullptr, &M::OpenPbr)                                                         \
    X(FuzzWeight, Float, "", "fuzz_weight", "", &OpenPbr::FuzzWeight, nullptr, &M::OpenPbr)                                                                               \
    X(SubsurfaceRadius, Float, "", "subsurface_radius", "", &OpenPbr::SubsurfaceRadius, nullptr, &M::OpenPbr)                                                             \
    X(SubsurfaceRadiusScale, Color3, "", "subsurface_radius_scale", "", &OpenPbr::SubsurfaceRadiusScale, nullptr, &M::OpenPbr)                                            \
    X(SubsurfaceAnisotropy, Float, "", "subsurface_scatter_anisotropy", "", &OpenPbr::SubsurfaceAnisotropy, nullptr, &M::OpenPbr)                                         \
    X(Scatter, Color3, "", "transmission_scatter", "", &OpenPbr::TransmissionScatter, nullptr, &M::OpenPbr)                                                               \
    X(ScatterAnisotropy, Float, "", "transmission_scatter_anisotropy", "", &OpenPbr::TransmissionScatterAnisotropy, nullptr, &M::OpenPbr)                                 \
    X(DispersionAbbe, Float, "", "transmission_dispersion_abbe_number", "", &OpenPbr::DispersionAbbe, nullptr, &M::OpenPbr)                                               \
    X(Tangent, Normal3, "tangent", "geometry_tangent", "", nullptr)                                                                                                       \
    X(CoatTangent, Normal3, "", "geometry_coat_tangent", "", nullptr)                                                                                                     \
    X(DiffuseTransmission, Float, "diffuse_transmission", "", "", &DiffuseTransmission::Factor, &DiffuseTransmission::Texture, &M::DiffuseTransmission)                   \
    X(DiffuseTransmissionColor, Color3, "diffuse_transmission_color", "", "", &DiffuseTransmission::ColorFactor, &DiffuseTransmission::ColorTexture, &M::DiffuseTransmission)
