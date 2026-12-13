#pragma once

#include "usd/Stage.h"

#include <span>
#include <vector>

namespace usd {
// Components per key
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
// Target a scene node, a joint or mesh blend weights.
struct Channel {
    uint32_t Owner;
    ChannelField Field;
    std::vector<float> Times; // Seconds from the stage's start
    std::vector<float> Values;
    bool RestRelative{false}; // Joint values relative to rest transform.
};

// Use the start time code for a positive duration and zero otherwise.
constexpr double ZeroSecondsCode(double start, double end) { return end > start ? start : 0; }

struct StageTime {
    double Start, End, TimeCodesPerSecond, FramesPerSecond;

    float Seconds(double time) const { return float((time - Start) / TimeCodesPerSecond); }
};
StageTime TimeOf(const Stage &);

// Include splines varying over the stage range.
bool HasTimeSamplesOrSpline(Attribute, const StageTime &);

// Merge sample times and include each stage frame for splines, setting resampled.
std::vector<double> SampleTimes(std::span<const std::optional<Attribute>>, const StageTime &, bool &resampled);
std::vector<std::optional<Attribute>> TransformAttributes(Prim);

// Omit unretained channels when all keys match rest.
std::optional<Channel> MakeChannel(uint32_t owner, ChannelField, std::span<const double> times, const StageTime &, std::vector<float> values, std::span<const float> rest, bool keep = false);
} // namespace usd
