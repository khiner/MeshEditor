#pragma once

#include "render/LightComponents.h"

namespace usd {
inline bool MeshLightSchema(std::string_view api) { return api == "MeshLightAPI" || api == "LightAPI"; }
void RemoveMeshLight(state::Registry &, state::Entity);
// An authored edit replaces any imported connection to this input.
void DisconnectLightInput(state::Registry &, state::Entity, uint32_t offset);

inline constexpr std::string_view SyncModes[]{"materialGlowTintsLight", "independent", "noMaterialResponse"};
// Intrinsic types only. A spot is a shaped sphere. The versioned dome is the last entry.
inline constexpr std::string_view LightTypes[]{"DistantLight", "SphereLight", "SphereLight", "RectLight", "DiskLight", "CylinderLight", "DomeLight", "DomeLight_1"};
inline constexpr std::string_view LightMaps[]{"automatic", "latlong", "mirroredBall", "angular", "cubeMapVerticalCross"};
// USD longitude zero points along +Z. The image sampler starts at +X.
inline constexpr mat3 DomeToImage{{0, 0, -1}, {0, 1, 0}, {1, 0, 0}};
inline constexpr std::string_view DomePoles[]{"scene", "Y", "Z"};

// Conversion factors map USD lengths, diameters and angles into native field units.
void LightFields(const SceneLight &light, double meters, auto &&visit) {
    using L = SceneLight;
    const auto type = light.Type;
    visit.template operator()<&L::Intensity>("inputs:intensity", type == LightType::Directional ? 50000.f : 1.f, 1.);
    visit.template operator()<&L::Exposure>("inputs:exposure", 0.f, 1.);
    visit.template operator()<&L::Color>("inputs:color", vec3{1, 1, 1}, 1.);
    visit.template operator()<&L::Normalize>("inputs:normalize", false, 1.);
    visit.template operator()<&L::UseTemperature>("inputs:enableColorTemperature", false, 1.);
    visit.template operator()<&L::Temperature>("inputs:colorTemperature", 6500.f, 1.);
    visit.template operator()<&L::Diffuse>("inputs:diffuse", 1.f, 1.);
    visit.template operator()<&L::Specular>("inputs:specular", 1.f, 1.);
    visit.template operator()<&L::Range>("mesheditor:range", 0.f, meters);
    visit.template operator()<&L::Shadows>("inputs:shadow:enable", true, 1.);
    visit.template operator()<&L::ShadowColor>("inputs:shadow:color", vec3{}, 1.);
    visit.template operator()<&L::ShadowDistance>("inputs:shadow:distance", -1.f, meters);
    visit.template operator()<&L::Falloff>("inputs:shadow:falloff", -1.f, meters);
    visit.template operator()<&L::FalloffGamma>("inputs:shadow:falloffGamma", 1.f, 1.);
    visit.template operator()<&L::Focus>("inputs:shaping:focus", 0.f, 1.);
    visit.template operator()<&L::FocusTint>("inputs:shaping:focusTint", vec3{}, 1.);
    visit.template operator()<&L::AngleScale>("inputs:shaping:ies:angleScale", 0.f, 1.);
    visit.template operator()<&L::NormalizeProfile>("inputs:shaping:ies:normalize", false, 1.);
    if (light.HasCone()) {
        visit.template operator()<&L::OuterConeAngle>("inputs:shaping:cone:angle", 90.f, std::numbers::pi / 180);
        if (light.SmoothCone) visit.template operator()<&L::Softness>("inputs:shaping:cone:softness", 0.f, 1.);
        else visit.template operator()<&L::InnerConeAngle>("mesheditor:innerAngle", 0.f, 1.);
    }
    if (type == LightType::Directional) visit.template operator()<&L::AngularDiameter>("inputs:angle", .53f, 1.);
    else if (light.UsesDimensions()) {
        const bool rect = type == LightType::Rectangle;
        visit.template operator()<&L::Width>(rect ? "inputs:width" : "inputs:radius", rect ? 1.f : .5f, rect ? meters : 2 * meters);
        visit.template operator()<&L::Height>(rect ? "inputs:height" : "mesheditor:height", 1.f, meters);
    } else if (type != LightType::Dome && type != LightType::Mesh) {
        visit.template operator()<&L::Radius>("inputs:radius", .5f, meters);
        if (type == LightType::Cylinder) {
            visit.template operator()<&L::Length>("inputs:length", 1.f, meters);
            visit.template operator()<&L::Ideal>("treatAsLine", false, 1.);
        } else if (type != LightType::Ellipse) visit.template operator()<&L::Ideal>("treatAsPoint", false, 1.);
    }
}
// Common inputs also belong to mesh lights. Shape-specific fields are mapped by prim type.
inline bool LightInput(std::string_view name) {
    if (!name.starts_with("inputs:")) return false;
    bool found = name == "inputs:shaping:ies:file";
    LightFields({.Type = LightType::Mesh, .Cone = 1, .SmoothCone = 1}, 1, [&]<auto>(std::string_view input, auto...) { found |= input == name; });
    return found;
}
} // namespace usd
