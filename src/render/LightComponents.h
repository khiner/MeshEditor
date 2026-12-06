#pragma once

#include "Field.h"
#include "gpu/LightType.h"
#include "render/RenderSchema.h"
#include "state/Entity.h"

#include <array>
#include <map>
#include <optional>
#include <variant>
#include <vector>

// Punctual intensities use glTF units; area lights use luminous flux in lumens.
// Range 0 is infinite, and cone angles are radians.
struct SceneLight {
    float Range{0.f};
    vec3 Color{1.f, 1.f, 1.f};
    float Intensity{1.f};
    float InnerConeAngle{0.f}, OuterConeAngle{0.f};
    LightType Type{LightType::Point};
    vec2 Size{1.f, 1.f};
    float Radius{0.f}, AngularDiameter{0.f};

    bool operator==(const SceneLight &) const = default;
};
template<> inline constexpr field::SpecTable<SceneLight> Specs<SceneLight>{
    {&SceneLight::Range, {.Min = 0, .Max = 1000, .Unit = FieldUnit::Meters, .Help = "Distance at which the light fades to zero. Zero is infinite."}},
    {&SceneLight::Color, {.Widget = FieldWidget::Color, .Help = "Color of the emitted light"}},
    {&SceneLight::Intensity, {.Min = 0, .Max = 1000, .Help = "Brightness in candela for point and spot lights, lux for directional lights, and lumens for area lights"}},
    {&SceneLight::InnerConeAngle, {.Unit = FieldUnit::Radians, .Help = "Angle from the spot axis where the falloff begins"}},
    {&SceneLight::OuterConeAngle, {.Unit = FieldUnit::Radians, .Help = "Angle from the spot axis where the light ends"}},
    {&SceneLight::Size, {.Min = 0, .Max = 1000, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Help = "Full local width and height of the emitter. Object scale also affects its size; total emitted flux stays constant."}},
    {&SceneLight::Radius, {.Min = 0, .Max = 1000, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Help = "Local radius of the point or spot emitter. The largest axis of object scale sets its world radius for ray-traced shadows."}},
    {&SceneLight::AngularDiameter, {.Min = 0, .Max = 360, .Speed = 0.1f, .Unit = FieldUnit::Degrees, .Help = "Apparent diameter of the directional emitter for ray-traced shadows"}},
    {&SceneLight::Type, {.Help = "Directional lights shine from infinitely far away, point lights in all directions, and spot lights in a cone; rectangles and ellipses emit from a finite surface"}},
};

// The objects a light's link collection holds.
// An object is in the collection by the rule of the nearest of itself and its ancestors that has one, or by IncludeRoot when none has.
struct LinkCollection {
    bool IncludeRoot{true};
    std::map<state::Entity, bool> Rules; // Whether each object and its descendants without a nearer rule are in the collection

    bool operator==(const LinkCollection &) const = default;
};
// The objects a light illuminates and the objects that cast its shadows.
// It is on a light object, or on a scene entity for the scene's image light.
struct LightLinks {
    LinkCollection Light, Shadow;

    bool operator==(const LightLinks &) const = default;
};

// Prefiltered cubemaps: the specular faces of each mip level, and the irradiance as spherical harmonics or else the last specular level.
struct PrefilteredImageLight {
    std::vector<std::array<state::Entity, 6>> SpecularImagesByMip; // Image nodes, mip-major, with faces +X, -X, +Y, -Y, +Z, -Z.
    std::optional<std::array<vec3, 9>> IrradianceCoefficients; // L00, L1-1, L10, L11, L2-2, L2-1, L20, L21, L22.
    uint32_t SpecularImageSize{0}; // Pixel dimension of the highest-resolution specular mip (0 = unspecified).
    std::string Name;

    bool operator==(const PrefilteredImageLight &) const = default;
};
// An equirectangular image node.
struct EquirectangularImageLight {
    state::Entity ImageEntity;
    std::string ColorSpace{}; // Empty uses the image decoder's default interpretation

    bool operator==(const EquirectangularImageLight &) const = default;
};
// The environment of an image light: prefiltered cubemaps, an equirectangular image, or one linear color in every direction.
using ImageLightSource = std::variant<PrefilteredImageLight, EquirectangularImageLight, vec3>;

// A scene's image-based light, on the scene entity.
// Rotation turns the environment, and Intensity and Tint scale it.
struct ImageLight {
    quat Rotation{1, 0, 0, 0};
    float Intensity{1.f};
    ImageLightSource Source;
    vec3 Tint{1, 1, 1}; // A linear color the environment's light is multiplied by

    bool operator==(const ImageLight &) const = default;
};
template<> inline constexpr field::SpecTable<ImageLight> Specs<ImageLight>{
    {&ImageLight::Intensity, {.Min = 0, .Max = 2, .Help = "Multiplier on the scene's image-based lighting"}},
    {&ImageLight::Tint, {.Widget = FieldWidget::Color, .Help = "Color the scene's image-based lighting is multiplied by"}},
};
