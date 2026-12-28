#pragma once

#include "Field.h"
#include "gpu/LightType.h"
#include "render/RenderSchema.h"

#include <cmath>
#include <map>
#include <numbers>
#include <variant>
#include <vector>

enum class DomePole : uint32_t { Scene,
                                 Y,
                                 Z };

// Keep independent authored coefficients. World area and angular size are evaluated at the rendered pose.
struct SceneLight {
    float Range{0.f};
    vec3 Color{1.f, 1.f, 1.f};
    float Intensity{1.f};
    float InnerConeAngle{0.f}, OuterConeAngle{std::numbers::pi_v<float> / 2};
    LightType Type{LightType::Point};
    float Width{1}, Height{1}, Length{1};
    float Radius{0.f}, AngularDiameter{0.f};

    float Exposure{}, Temperature{6500}, Diffuse{1}, Specular{1};
    uint32_t Normalize{1}, UseTemperature{}, Ideal{}, Shadows{1};
    vec3 ShadowColor{};
    float ShadowDistance{-1}, Falloff{-1}, FalloffGamma{1};
    uint32_t Cone{}, SmoothCone{}, NormalizeProfile{}, Circular{};
    float Softness{}, Focus{}, AngleScale{};
    vec3 FocusTint{};
    uint32_t Map{}, Profile{}, Mapping{};
    DomePole Pole{};
    bool VersionedDome{};
    MaterialSync Sync{MaterialSync::Independent};

    bool HasCone() const { return Type == LightType::Spot || Cone; }
    bool UsesImage() const { return Type == LightType::Dome || Type == LightType::Rectangle; }
    bool UsesDimensions() const { return Type == LightType::Rectangle || (Type == LightType::Ellipse && !Circular); }
    vec2 Dimensions() const { return Type == LightType::Ellipse && Circular ? vec2{2 * Radius, 2 * Radius} : vec2{Width, Height}; }
    float InnerAngle() const { return SmoothCone ? OuterConeAngle * (1 - Softness) : InnerConeAngle; }
    float Gain() const { return Intensity * std::exp2(Exposure); }
    vec3 Tint() const;

    bool operator==(const SceneLight &) const = default;
};
template<> inline constexpr field::SpecTable<SceneLight> Specs<SceneLight>{
    {&SceneLight::Sync, {.Label = "Material sync", .Help = "Tint illumination with the material emission color, keep lighting independent, or ignore the material and show only the light"}},
    {&SceneLight::Map, {.Help = "Image multiplying the light color. None emits the base color."}},
    {&SceneLight::Profile, {.Help = "Use an IES file to distribute light by outgoing direction."}},
    {&SceneLight::Mapping, {.Help = "Projection of the source image. Automatic recognizes vertical crosses and otherwise uses latitude and longitude."}},
    {&SceneLight::Pole, {.Label = "Pole axis", .Help = "Local up axis of the dome before applying its object transform."}},
    {&SceneLight::Range, {.Min = 0, .Speed = .05f, .Unit = FieldUnit::Meters, .Help = "Distance at which the light fades to zero. Zero is infinite."}},
    {&SceneLight::Color, {.Widget = FieldWidget::Color, .Help = "Color of the emitted light"}},
    {&SceneLight::Intensity, {.Min = 0, .Help = "Base light output before exposure, color and shaping"}},
    {&SceneLight::Exposure, {.Speed = .05f, .Unit = FieldUnit::Stops, .Help = "Each additional stop doubles the emitted light"}},
    {&SceneLight::Normalize, {.Widget = FieldWidget::Checkbox, .Help = "Divide emission by world area or angular size to keep nominal output constant as size changes"}},
    {&SceneLight::UseTemperature, {.Widget = FieldWidget::Checkbox, .Label = "Use temperature", .Help = "Multiply the light color by a temperature tint. 6500 K is white."}},
    {&SceneLight::Temperature, {.Min = 1000, .Max = 10000, .Format = "%.0f K", .Help = "White point of the light in kelvin"}},
    {&SceneLight::Diffuse, {.Min = 0, .Speed = .01f, .Help = "Multiplier for diffuse reflection and transmission"}},
    {&SceneLight::Specular, {.Min = 0, .Speed = .01f, .Help = "Multiplier for glossy reflection and transmission"}},
    {&SceneLight::Shadows, {.Widget = FieldWidget::Checkbox, .Help = "Cast shadows from this light. Disabling shadows preserves its caster list."}},
    {&SceneLight::ShadowColor, {.Widget = FieldWidget::Color, .Help = "Fraction of blocked light that remains in each color channel"}},
    {&SceneLight::ShadowDistance, {.Min = -1, .Speed = .05f, .Unit = FieldUnit::Meters, .Help = "Maximum receiver-to-blocker distance. Negative means unlimited."}},
    {&SceneLight::Falloff, {.Min = -1, .Speed = .05f, .Unit = FieldUnit::Meters, .Help = "Fade width inside the maximum distance. Zero or negative gives a hard edge."}},
    {&SceneLight::FalloffGamma, {.Min = .001, .Speed = .01f, .Help = "Exponent of the shadow strength inside the fade"}},
    {&SceneLight::Ideal, {.Widget = FieldWidget::Checkbox, .Help = "Ignore radius and emit as an ideal point or line. The intensity is then in candela."}},
    {&SceneLight::Circular, {.Widget = FieldWidget::Checkbox, .Help = "Drive both local dimensions with a single radius"}},
    {&SceneLight::Cone, {.Widget = FieldWidget::Checkbox, .Help = "Limit emission to a cone about the light axis"}},
    {&SceneLight::SmoothCone, {.Widget = FieldWidget::Checkbox, .Label = "Smooth angle", .Help = "Use angular softness. When off, use squared cosine attenuation with independent inner angle."}},
    {&SceneLight::Softness, {.Min = 0, .Max = 1, .Help = "Fraction of the cone half angle over which light fades out"}},
    {&SceneLight::Focus, {.Min = 0, .Speed = .05f, .Help = "Concentrate light along the emission axis"}},
    {&SceneLight::FocusTint, {.Widget = FieldWidget::Color, .Help = "Tint away from the axis as focus increases"}},
    {&SceneLight::AngleScale, {.Speed = .01f, .Help = "Scale profile angles from the forward pole when positive or the opposite pole when negative. Zero leaves angles unchanged."}},
    {&SceneLight::NormalizeProfile, {.Widget = FieldWidget::Checkbox, .Help = "Divide measured intensities by the mean over the sphere"}},
    {&SceneLight::InnerConeAngle, {.Unit = FieldUnit::Radians, .Help = "Angle from the spot axis where the falloff begins"}},
    {&SceneLight::OuterConeAngle, {.Unit = FieldUnit::Radians, .Help = "Angle from the spot axis where the light ends"}},
    {&SceneLight::Width, {.Min = 0, .Speed = .01f, .Unit = FieldUnit::Meters, .Help = "Local width along X"}},
    {&SceneLight::Height, {.Min = 0, .Speed = .01f, .Unit = FieldUnit::Meters, .Help = "Local height along Y"}},
    {&SceneLight::Length, {.Min = 0, .Speed = .01f, .Unit = FieldUnit::Meters, .Help = "Tube length along X, excluding the non-emitting caps"}},
    {&SceneLight::Radius, {.Min = 0, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Help = "Local radius before the object transform"}},
    {&SceneLight::AngularDiameter, {.Min = 0, .Max = 360, .Speed = 0.1f, .Unit = FieldUnit::Degrees, .Help = "Apparent diameter of the directional emitter, which softens its shadows"}},
    {&SceneLight::Type, {.Help = "Directional lights shine from infinitely far away, point lights in all directions, and spot lights in a cone; rectangles and ellipses emit from a finite surface"}},
};

struct LightTexture {
    state::Entity ImageEntity;
    std::string ColorSpace;
    uint32_t Mapping{};

    auto operator<=>(const LightTexture &) const = default;
};

struct LightAssets {
    std::vector<LightTexture> Images;
    std::vector<std::string> Profiles;
    // Animation keys use stable, one-based indices. Zero selects no asset.
    template<class T, class Projection = std::identity>
    static uint32_t Index(std::vector<T> &items, const T &value, Projection key = {}) {
        const auto it = std::ranges::find(items, std::invoke(key, value), key);
        if (it != items.end()) return uint32_t(it - items.begin()) + 1;
        items.push_back(value);
        return uint32_t(items.size());
    }
    bool operator==(const LightAssets &) const = default;
};

// A route starts with a document object and descends through zero or more instances.
template<class T> struct LightCollection {
    bool IncludeRoot{true};
    std::map<std::vector<T>, bool> Rules;
    std::string Expression;
    bool ExplicitOnly{};

    bool operator==(const LightCollection &) const = default;
};
using LinkCollection = LightCollection<state::Entity>;
struct LightLinks {
    LinkCollection Light, Shadow;

    bool operator==(const LightLinks &) const = default;
};

// Prefiltered cubemaps: the specular faces of each mip level, and the irradiance as spherical harmonics.
struct PrefilteredImageLight {
    std::vector<std::array<state::Entity, 6>> SpecularImagesByMip; // Image nodes, mip-major, with faces +X, -X, +Y, -Y, +Z, -Z.
    std::array<vec3, 9> IrradianceCoefficients; // L00, L1-1, L10, L11, L2-2, L2-1, L20, L21, L22.
    uint32_t SpecularImageSize{0}; // Pixel dimension of the highest-resolution specular mip (0 = unspecified).
    std::string Name;

    bool operator==(const PrefilteredImageLight &) const = default;
};
// Without an image, Tint and Intensity alone define the uniform world.
using ImageLightSource = std::variant<PrefilteredImageLight, LightTexture, std::monostate>;

// Rotation turns the environment, and Intensity and Tint scale it.
struct ImageLight {
    quat Rotation{1, 0, 0, 0};
    float Intensity{1.f};
    ImageLightSource Source{std::monostate{}};
    vec3 Tint{1, 1, 1};

    bool operator==(const ImageLight &) const = default;
};
template<> inline constexpr field::SpecTable<ImageLight> Specs<ImageLight>{
    {&ImageLight::Intensity, {.Min = 0, .Max = 2, .Help = "Multiplier on the scene's image-based lighting"}},
    {&ImageLight::Tint, {.Widget = FieldWidget::Color, .Help = "Color the scene's image-based lighting is multiplied by"}},
};
