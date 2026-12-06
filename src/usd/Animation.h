#pragma once

#include "usd/Stage.h"

#include <span>
#include <vector>

// Time-varying values of a stage, sampled into keys of MeshEditor's seconds.
namespace usd {
// The value a channel animates, with its components per key.
enum class ChannelField : uint8_t {
    Translation, // 3, in meters
    Rotation, // 4, a unit quaternion as x, y, z, w
    Scale, // 3
    Visible, // 1, held between keys
    FieldOfView, // 1, vertical, in radians
    AspectRatio, // 1
    NearClip, // 1, in meters
    FarClip, // 1, in meters
    Magnification, // 2, an orthographic camera's half extents in meters
    Color, // 3
    Intensity, // 1
    InnerConeAngle, // 1, in radians
    OuterConeAngle, // 1, in radians
    LightRadius, // 1, in meters
    LightAngularDiameter, // 1, in degrees
    Weights, // One per blend shape
};
// Keys of a scene node's value, of a skeleton's joint, or of a mesh's blend shape weights.
struct Channel {
    uint32_t Owner;
    ChannelField Field;
    std::vector<float> Times; // Seconds from the stage's start
    std::vector<float> Values;
    bool RestRelative{false}; // A joint's values relative to its rest transform, which MeshEditor's attributes hold
};

// The time code of zero seconds: the start time code of a range that ends after it, and zero for any other range.
constexpr double ZeroSecondsCode(double start, double end) { return end > start ? start : 0; }

// The stage's time codes and their seconds, which start at the stage's start time code.
struct StageTime {
    double Start, End, TimeCodesPerSecond, FramesPerSecond;

    float Seconds(double time) const { return float((time - Start) / TimeCodesPerSecond); }
};
StageTime TimeOf(const Stage &);

// Whether the attribute has time samples or varies through a spline over the stage range.
bool HasTimeSamplesOrSpline(Attribute, const StageTime &);

// The union of the attributes' sample times, with each frame of the stage's range for a spline-valued one, which sets `resampled`.
std::vector<double> SampleTimes(std::span<const std::optional<Attribute>>, const StageTime &, bool &resampled);
// The attributes of the prim's transform operations.
std::vector<std::optional<Attribute>> TransformAttributes(Prim);

// A channel of the field with a key at each time, absent when every key equals the rest value and the channel is not kept.
std::optional<Channel> MakeChannel(uint32_t owner, ChannelField, std::span<const double> times, const StageTime &, std::vector<float> values, std::span<const float> rest, bool keep = false);
} // namespace usd
