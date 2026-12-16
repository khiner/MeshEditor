#include "usd/Animation.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace usd {
namespace {
bool SplineValued(Attribute attribute) {
    return usd_has_spline(attribute.Owner->Handle.get(), attribute.Index);
}
} // namespace

StageTime TimeOf(const Stage &stage) {
    double range[2]{};
    const bool has_range = usd_time_bounds(stage.Handle.get(), range);
    const auto tcps = TimeCodesPerSecond(stage);
    double fps = 24;
    if (const auto value = Metadata(Root(stage), "framesPerSecond"); value && value->Type == UsdStorageDouble && value->Bytes.size() == sizeof(double)) std::memcpy(&fps, value->Bytes.data(), sizeof fps);
    // A stage with no time range starts at time code zero.
    return {.Start = range[0], .End = range[1], .TimeCodesPerSecond = tcps > 0 ? tcps : 24, .FramesPerSecond = fps > 0 ? fps : 24, .HasRange = has_range};
}

bool HasTimeSamplesOrSpline(Attribute attribute) {
    return !TimeSamples(attribute).empty() || SplineValued(attribute);
}

std::vector<double> SampleTimes(std::span<const std::optional<Attribute>> attributes, const StageTime &time, bool &resampled) {
    std::vector<double> times;
    for (const auto &attribute : attributes) {
        if (!attribute) continue;
        if (const auto samples = TimeSamples(*attribute); !samples.empty()) times.append_range(samples);
        else if (SplineValued(*attribute)) {
            resampled = true;
            const auto step = time.TimeCodesPerSecond / time.FramesPerSecond;
            for (double t = time.Start; t < time.End - step * 1e-6; t += step) times.push_back(t);
            times.push_back(time.End);
        }
    }
    std::ranges::sort(times);
    times.erase(std::ranges::unique(times).begin(), times.end());
    return times;
}

std::vector<std::optional<Attribute>> TransformAttributes(Prim prim) {
    std::vector<std::optional<Attribute>> attributes;
    if (const auto ops = GetArray<Token>(prim, "xformOpOrder"))
        for (const auto &op : EffectiveOrder(*ops)) attributes.push_back(AttributeOf(prim, OpProperty(op)));
    return attributes;
}

std::optional<Channel> MakeChannel(uint32_t owner, ChannelField field, std::span<const double> times, const StageTime &time, std::vector<float> values, std::span<const float> rest, bool keep) {
    if (times.empty()) return {};
    const auto n = values.size() / times.size();
    bool constant = !keep && n == rest.size();
    for (size_t i = 0; constant && i < values.size(); ++i) constant = values[i] == rest[i % n];
    if (constant) return {};
    Channel channel{.Owner = owner, .Field = field, .Values = std::move(values)};
    channel.Times.reserve(times.size());
    for (const auto t : times) channel.Times.push_back(time.Seconds(t));
    return channel;
}
} // namespace usd
