#pragma once

#include "Field.h"
#include "numeric/uvec2.h"
#include "numeric/vec2.h"
#include "numeric/vec4.h"
#include "scene/SceneSchema.h"
#include <map>
#include <string>
#include <vector>

#include <algorithm>
#include <cmath>
#include <optional>
#include <variant>

using numeric::vec2;

inline constexpr float DefaultAspectRatio{16.f / 9.f};
inline constexpr float DefaultPerspectiveNearClip{0.1f}, DefaultPerspectiveFarClip{1000.f};
inline constexpr float MinNearClip{1e-6f}, MaxNearClip{10.f}, MaxFarClip{DefaultPerspectiveFarClip}, MinNearFarDelta{0.01f};
inline constexpr float ViewNearClip{1e-5f};

// Angular cameras interpolate the vertical angle and aspect directly. Physical cameras interpolate length and half-width.
struct CameraOptics {
    bool Angular{};
    uint32_t Parallel{};
    float Lens{.05f}, Horizontal{.018f}, HalfHeight{.012f};
    float ShiftX{}, ShiftY{};
    float NearClip{DefaultPerspectiveNearClip}, FarClip{DefaultPerspectiveFarClip};
    float FocusDistance{}, FStop{};
    float Exposure{}, ISO{100}, ExposureTime{1}, ExposureFStop{1}, Responsivity{1};
    double Open{}, Close{};
    state::Entity FocusTarget{state::Null};

    float FocalLength() const { return Angular ? HalfHeight / std::tan(Lens * .5f) : Lens; }
    float Angle() const { return Angular ? Lens : float(2 * std::atan(double(HalfHeight) / Lens)); }
    float HalfWidth(float aspect = DefaultAspectRatio) const { return Horizontal == 0 ? HalfHeight * aspect : Angular ? HalfHeight * Horizontal :
                                                                                                                        Horizontal; }
    float Gain() const { return std::exp2(Exposure) * (ISO / 100.f) * ExposureTime * Responsivity / (ExposureFStop * ExposureFStop); }
    bool operator==(const CameraOptics &) const = default;
};
struct CameraPlanes {
    using List = std::vector<numeric::vec4>;
    List Default;
    std::map<double, List> Keys;
    struct Sample {
        const List &A, &B;
        float Alpha{};
        numeric::vec4 operator[](size_t i) const {
            if (!Alpha) return A[i];
            const auto &a = A[i], &b = B[i];
            return {std::lerp(a.x, b.x, Alpha), std::lerp(a.y, b.y, Alpha), std::lerp(a.z, b.z, Alpha), std::lerp(a.w, b.w, Alpha)};
        }
    };
    Sample At(double t) const {
        if (Keys.empty()) return {Default, Default};
        const auto hi = Keys.upper_bound(t);
        if (hi == Keys.begin()) return {hi->second, hi->second};
        const auto &[start, a] = *std::prev(hi);
        if (hi == Keys.end() || a.size() != hi->second.size()) return {a, a};
        return {a, hi->second, float((t - start) / (hi->first - start))};
    }
    List &Key(double time) {
        if (auto it = Keys.find(time); it != Keys.end()) return it->second;
        const auto sample = At(time);
        auto &values = Keys[time];
        values.reserve(sample.A.size());
        for (size_t j = 0; j < sample.A.size(); ++j) values.push_back(sample[j]);
        return values;
    }
    bool operator==(const CameraPlanes &) const = default;
};
enum class Conform : uint8_t { Expand,
                               Crop,
                               Width,
                               Height,
                               PixelAspect };
inline constexpr std::array<std::string_view, 5> ConformNames{"expandAperture", "cropAperture", "adjustApertureWidth", "adjustApertureHeight", "adjustPixelAspectRatio"};
enum class ShutterMode : uint8_t { Camera,
                                   Current,
                                   Open };
struct OutputFields {
    state::Entity Camera{state::Null};
    std::optional<std::array<int, 2>> Resolution;
    std::optional<float> PixelAspect;
    std::optional<Conform> Policy;
    std::optional<numeric::vec4> Window;
    std::optional<ShutterMode> Shutter;
    std::optional<bool> DisableDof;
    bool operator==(const OutputFields &) const = default;
};
struct OutputFrame {
    OutputFields Fields;
    numeric::uvec2 Extent{};
    vec2 Origin{};
    bool Valid{}, Exact{};
    bool operator==(const OutputFrame &) const = default;
};
struct OutputDefinition {
    OutputFields Fields;
    std::vector<std::string> Products, ForwardedProducts;
    std::string CameraPath, ForwardedCamera;
    struct Block {
        std::string Name, Type;
        bool operator==(const Block &) const = default;
    };
    std::vector<Block> Blocks;
    bool operator==(const OutputDefinition &) const = default;
};
struct OutputChoice {
    std::string Settings, Product;
    bool Exact{}, OverrideCamera{};
    bool operator==(const OutputChoice &) const = default;
};
struct RenderOutputs {
    std::string Active;
    std::map<std::string, OutputDefinition> Settings, Products;
    bool operator==(const RenderOutputs &) const = default;
};

template<> inline constexpr field::SpecTable<CameraOptics> Specs<CameraOptics>{
    {&CameraOptics::Parallel, {.Label = "Projection", .Help = "Switch between perspective and parallel rays"}},
    {&CameraOptics::Lens, {.Label = "Lens", .Help = "Focal length or vertical angle before output framing"}},
    {&CameraOptics::Horizontal, {.Label = "Horizontal aperture", .Help = "Gate width or the width to height ratio"}},
    {&CameraOptics::HalfHeight, {.Label = "Vertical aperture", .Help = "Gate height before output framing"}},
    {&CameraOptics::ShiftX, {.Help = "Horizontal offset of the image from the optical axis"}},
    {&CameraOptics::ShiftY, {.Help = "Vertical offset of the image from the optical axis"}},
    {&CameraOptics::NearClip, {.Unit = FieldUnit::Meters, .Help = "Nearest visible camera depth"}},
    {&CameraOptics::FarClip, {.Unit = FieldUnit::Meters, .Help = "Farthest visible camera depth"}},
    {&CameraOptics::FocusDistance, {.Min = 0, .Unit = FieldUnit::Meters, .Help = "Depth of the sharp plane along the viewing direction"}},
    {&CameraOptics::FStop, {.Min = 0, .Label = "Optical f-stop", .Help = "Smaller values widen the aperture. Zero turns off depth of field."}},
    {&CameraOptics::Exposure, {.Unit = FieldUnit::Stops, .Help = "Each stop doubles the recorded light"}},
    {&CameraOptics::ISO, {.Min = 0, .Help = "Sensor sensitivity relative to ISO 100"}},
    {&CameraOptics::ExposureTime, {.Min = 0, .Speed = .001f, .Unit = FieldUnit::Seconds, .Help = "Light integration time independent of motion blur"}},
    {&CameraOptics::ExposureFStop, {.Min = .0001, .Label = "Exposure f-stop", .Help = "Controls brightness independently of focus blur"}},
    {&CameraOptics::Responsivity, {.Min = 0, .Help = "Linear light response of the sensor"}},
    {&CameraOptics::Open, {.Speed = .001f, .Digits = 6, .Unit = FieldUnit::Seconds, .Help = "Start of motion integration relative to the frame"}},
    {&CameraOptics::Close, {.Speed = .001f, .Digits = 6, .Unit = FieldUnit::Seconds, .Help = "End of motion integration relative to the frame"}},
};
// View projections store offsets in slopes for perspective and meters for orthographic.
struct Orthographic {
    vec2 Mag; // World-space half-extents of the view volume.
    // Infinity selects a far plane a fixed number of view heights behind the view target, with no near plane.
    float FarClip;
    float NearClip;

    vec2 Offset{};
    bool HasFarClip() const { return std::isfinite(FarClip); }
    bool operator==(const Orthographic &) const = default;
};

struct Perspective {
    float FieldOfViewRad;
    float FarClip;
    float NearClip;
    float AspectRatio{0};

    vec2 Offset{};
    bool HasFarClip() const { return std::isfinite(FarClip); }
    bool HasAspectRatio() const { return AspectRatio > 0; }
    bool operator==(const Perspective &) const = default;
};

using CameraLens = std::variant<Perspective, Orthographic>;

inline constexpr float MinFieldOfViewRad{0.0174533f}, MaxFieldOfViewRad{3.12414f}; // 1 and 179 degrees.
template<> inline constexpr field::SpecTable<Perspective> Specs<Perspective>{
    {&Perspective::FieldOfViewRad, {.Min = MinFieldOfViewRad, .Max = MaxFieldOfViewRad, .Unit = FieldUnit::Radians, .Label = "Field of view", .Help = "Vertical view angle"}},
    {&Perspective::NearClip, {.Min = MinNearClip, .Max = MaxNearClip, .Unit = FieldUnit::Meters, .Scale = FieldScale::Logarithmic, .Format = "%.4g", .Help = "Distance to the near clipping plane"}},
    {&Perspective::FarClip, {.Min = MinNearClip, .Unit = FieldUnit::Meters, .Scale = FieldScale::Logarithmic, .Format = "%.4g", .Help = "Distance to the far clipping plane. Infinity selects an infinite projection."}},
    {&Perspective::AspectRatio, {.Min = 0, .Max = 5, .Help = "Width over height of the view. Zero uses the viewport aspect ratio."}},
};
template<> inline constexpr field::SpecTable<Orthographic> Specs<Orthographic>{
    {&Orthographic::Mag, {.Min = 0.01, .Max = 100, .Unit = FieldUnit::Meters, .Help = "Half the view volume's width and height"}},
    {&Orthographic::FarClip, {.Min = MinNearClip, .Max = MaxFarClip, .Unit = FieldUnit::Meters, .Scale = FieldScale::Logarithmic, .Format = "%.4g", .Help = "Distance to the far clipping plane"}},
    {&Orthographic::NearClip, {.Min = MinNearClip, .Max = MaxNearClip, .Unit = FieldUnit::Meters, .Scale = FieldScale::Logarithmic, .Format = "%.4g", .Help = "Distance to the near clipping plane"}},
};
