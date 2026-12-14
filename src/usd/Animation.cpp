#include "usd/Animation.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace usd {
namespace {
std::optional<double> Number(Attribute attribute, Time time) {
    if (const auto value = Get<double>(attribute, time)) return *value;
    if (const auto value = Get<float>(attribute, time)) return *value;
    if (const auto value = Get<Half>(attribute, time)) return double(*value);
    return {};
}
bool SplineValued(Attribute attribute, const StageTime &time) {
    if (time.End <= time.Start || !IsAuthored(attribute)) return false;
    const auto type = TypeOf(attribute);
    if (type.IsArray || (type.Type != UsdStorageDouble && type.Type != UsdStorageFloat && type.Type != UsdStorageHalf)) return false;
    const auto first = Number(attribute, time.Start);
    return first != Number(attribute, (time.Start + time.End) / 2) || first != Number(attribute, time.End);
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

bool HasTimeSamplesOrSpline(Attribute attribute, const StageTime &time) {
    return !TimeSamples(attribute).empty() || SplineValued(attribute, time);
}

std::vector<double> SampleTimes(std::span<const std::optional<Attribute>> attributes, const StageTime &time, bool &resampled) {
    std::vector<double> times;
    for (const auto &attribute : attributes) {
        if (!attribute) continue;
        if (const auto samples = TimeSamples(*attribute); !samples.empty()) times.append_range(samples);
        else if (SplineValued(*attribute, time)) {
            resampled = true;
            const auto step = time.TimeCodesPerSecond / time.FramesPerSecond;
            for (double t = time.Start; t <= time.End + step * 1e-6; t += step) times.push_back(t);
        }
    }
    std::ranges::sort(times);
    times.erase(std::ranges::unique(times).begin(), times.end());
    return times;
}

std::vector<std::optional<Attribute>> TransformAttributes(Prim prim) {
    std::vector<std::optional<Attribute>> attributes;
    const auto order = AttributeOf(prim, "xformOpOrder");
    const auto ops = order ? GetArray<Token>(*order) : std::nullopt;
    if (!ops) return attributes;
    for (const auto &op : *ops) {
        constexpr std::string_view Invert{"!invert!"};
        const std::string_view name{op.Text};
        if (name.starts_with('!') && !name.starts_with(Invert)) continue;
        attributes.push_back(AttributeOf(prim, name.starts_with(Invert) ? name.substr(Invert.size()) : name));
    }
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
