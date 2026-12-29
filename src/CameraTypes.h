#pragma once

#include "Field.h"
#include "gpu/RenderVar.h"
#include "numeric/uvec2.h"
#include "numeric/vec2.h"
#include "numeric/vec4.h"
#include "scene/SceneSchema.h"
#include <algorithm>
#include <map>
#include <vector>

#include <cmath>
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
enum class OutputKind : uint8_t { Settings,
                                  Product,
                                  Variable,
                                  Pass };
inline constexpr std::string_view OutputTypes[]{"RenderSettings", "RenderProduct", "RenderVar", "RenderPass"};
inline std::optional<AttributeType> OutputAttributeType(std::string_view type) {
    if (type == "float" || type == "half" || type == "double") return AttributeType::Float;
    if (type == "float2" || type == "texCoord2f" || type == "half2") return AttributeType::Vec2;
    if (type == "float3" || type == "color3f" || type == "point3f" || type == "vector3f" || type == "normal3f" || type == "half3") return AttributeType::Vec3;
    if (type == "float4" || type == "color4f" || type == "half4") return AttributeType::Vec4;
    if (type == "int") return AttributeType::Int;
    if (type == "bool") return AttributeType::Bool;
    return {};
}
struct OutputField {
    OutputChannel Source{OutputChannel::Count};
    AttributeType Type{};
    std::string Name; // Attribute column for UVs and named primvars
    explicit operator bool() const { return Source != OutputChannel::Count; }
    uint64_t Mask() const { return *this ? OutputBit(Source) : 0; }
    bool operator==(const OutputField &) const = default;
};
struct OutputDefinition {
    std::string Path;
    OutputKind Kind{};
    OutputFields Fields;
    // Direct relationship opinions. A missing opinion differs from an explicit empty list.
    using Relationship = std::optional<std::vector<std::string>>;
    Relationship Links, Camera, Source;
    std::optional<bool> Instantaneous;
    std::optional<std::string> ProductType, ProductName, SourceType, SourceName, DataType, PassType, File;
    std::optional<std::vector<std::string>> Command;
    struct Key {
        double Time{};
        std::optional<std::string> Value;
        bool operator==(const Key &) const = default;
    };
    std::vector<Key> Names; // Held keys in seconds.
    std::string NameAt(double seconds) const {
        if (Names.empty()) return ProductName.value_or("");
        auto it = std::ranges::upper_bound(Names, seconds, {}, &Key::Time);
        return (it == Names.begin() ? it : std::prev(it))->Value.value_or("");
    }
    const char *LinkName() const {
        constexpr const char *names[]{"products", "orderedVars", nullptr, "inputPasses"};
        return names[size_t(Kind)];
    }
    bool External() const { return (Command && !Command->empty()) || (File && !File->empty()); }
    std::string_view TypeName() const { return DataType ? *DataType : std::string_view{"color3f"}; }
    OutputField Field() const {
        if (!SourceName || SourceName->empty()) return {};
        const auto type = TypeName();
        if (SourceType == "primvar") {
            auto name = std::string_view{*SourceName};
            if (name.starts_with("primvars:")) name.remove_prefix(9);
            if (auto storage = OutputAttributeType(type)) return {OutputChannel::Primvar, *storage, std::string{name}};
        } else if (!SourceType || *SourceType == "raw") {
            for (unsigned i = 0; i < std::size(RenderVarPresets); ++i) {
                const auto &info = RenderVarPresets[i];
                const auto source = OutputChannel(i);
                if (source == OutputChannel::Primvar || *SourceName != info.Source || type != info.Type) continue;
                return {source, info.Storage, source == OutputChannel::Uv ? "st" : source == OutputChannel::Uv1 ? "st1" :
                                                                                                                  ""};
            }
        }
        return {};
    }
    struct Block {
        std::string Name, Type;
        bool operator==(const Block &) const = default;
    };
    std::vector<Block> Blocks;
    bool operator==(const OutputDefinition &) const = default;
};
struct OutputChoice {
    state::Entity Settings{state::Null}, Product{state::Null}, Pass{state::Null}, Variable{state::Null};
    bool Exact{}, OverrideCamera{};
    float Near{}, Far{100};
    bool operator==(const OutputChoice &) const = default;
};
struct RenderOutputs {
    std::string Active;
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
