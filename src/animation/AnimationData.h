#pragma once

#include "animation/AnimationSchema.h"
#include "animation/Curve.h"
#include "numeric/quat.h"
#include "render/ImageRead.h"
#include <variant>

#include <algorithm>
#include <span>
#include <vector>

using numeric::quat;

// Linear mode uses slerp for quaternions and booleans always change in discrete steps.
enum class ValueKind : uint8_t {
    Float,
    Quaternion,
    Bool,
    Choice,
    Double,
    Integer,
    Text,
    Image,
};

enum class AnimationInterpolation : uint8_t {
    Step,
    Linear,
    CubicSpline
};

// PosedLocal targets use an object-local operation ID. The fixed translation, orientation and scale IDs are their Transform offsets.
// Graph inputs use an operator socket or the stable ID of a subgraph port.
// Other targets address Count values at a byte offset in the component, material buffer or morph weights.
// Use each field's native units and byte layout, including quaternion storage.
struct ChannelTarget {
    state::TypeKey Component;
    uint32_t Offset{0};
    uint16_t Count{0};
    ValueKind Kind{ValueKind::Float};

    bool Discrete() const { return Kind == ValueKind::Text || Kind == ValueKind::Image; }
    bool Held() const { return Discrete() || Kind == ValueKind::Bool || Kind == ValueKind::Choice || Kind == ValueKind::Integer; }
    bool WideScalar() const { return Kind == ValueKind::Double || Kind == ValueKind::Integer; }
    bool operator==(const ChannelTarget &) const = default;
};

static_assert(std::is_trivially_copyable_v<quat>);
inline quat LoadQuat(const float *v) {
    quat q;
    std::memcpy(&q, v, sizeof q);
    return q;
}
inline void StoreQuat(float *v, quat q) { std::memcpy(v, &q, sizeof q); }

// Store key times in seconds and Count values per key, with incoming and outgoing tangents around each cubic value.
// Restore the initial field value when animation stops driving it.
using InputChoice = std::variant<std::string, ImageRead>;
struct AnimationChannel {
    ChannelTarget Target;
    AnimationInterpolation Interp{AnimationInterpolation::Linear};
    ChannelDefault Default{};
    bool Token{};
    std::vector<double> Times;
    // Choices start with their default. Numeric keys use the precision of the authored samples.
    std::variant<std::vector<float>, std::vector<double>, std::vector<InputChoice>, usd::Curve> Keys;
    std::vector<float> Rest;
    std::vector<uint32_t> Blocks; // Indices of keys without resolved values.
    double WideRest{};
    double CurveFallback{}; // A value-block segment uses the input declaration, independent of the keyed field's rest value.

    auto &Values(this auto &self) { return std::get<std::vector<float>>(self.Keys); }
    auto *Wide(this auto &self) { return std::get_if<std::vector<double>>(&self.Keys); }
    auto &Choices(this auto &self) { return std::get<std::vector<InputChoice>>(self.Keys); }
    const usd::Curve *Curve() const { return std::get_if<usd::Curve>(&Keys); }
    // Held values extend to the left of the first key.
    size_t KeyIndex(double seconds) const {
        const size_t end = std::ranges::upper_bound(Times, seconds) - Times.begin();
        return end ? end - 1 : 0;
    }
    const InputChoice &Choice(std::optional<double> seconds) const { return Choices()[seconds && !Times.empty() ? 1 + KeyIndex(*seconds) : 0]; }
    void SetCurve(usd::Curve curve) {
        if (!curve) return;
        Times = usd::CurveTimes(curve);
        Keys = std::move(curve);
        Blocks.clear();
        Interp = AnimationInterpolation::Linear;
    }
    bool Blocked(size_t i) const { return std::ranges::binary_search(Blocks, uint32_t(i)); }
    size_t ValueOffset(size_t i) const { return (Interp == AnimationInterpolation::CubicSpline ? 3 * i + 1 : i) * Target.Count; }
    std::span<const double> Key(size_t i, std::span<double> scratch) const {
        if (auto *curve = Curve()) {
            if (!usd::SampleCurve(*curve, Times[i], scratch[0])) scratch[0] = CurveFallback;
            return scratch.first(1);
        }
        if (auto *wide = Wide()) return std::span{*wide}.subspan(ValueOffset(i), Target.Count);
        std::copy_n(Values().data() + ValueOffset(i), Target.Count, scratch.begin());
        return scratch.first(Target.Count);
    }

    bool operator==(const AnimationChannel &) const = default;
};

struct AnimationClip {
    uint32_t Animation;
    std::vector<AnimationChannel> Channels;

    auto *Find(this auto &self, const ChannelTarget &target) {
        const auto it = std::ranges::find(self.Channels, target, &AnimationChannel::Target);
        return it != self.Channels.end() ? &*it : nullptr;
    }

    bool operator==(const AnimationClip &) const = default;
};

inline std::span<const AnimationChannel> ChannelsOf(const AnimationClip *clip) {
    return clip ? std::span{clip->Channels} : std::span<const AnimationChannel>{};
}

struct AnimationClips {
    std::vector<AnimationClip> Clips;

    auto *Find(this auto &self, uint32_t animation) {
        const auto it = std::ranges::find(self.Clips, animation, &AnimationClip::Animation);
        return it != self.Clips.end() ? &*it : nullptr;
    }
    AnimationClip &Ensure(uint32_t animation) {
        if (auto *clip = Find(animation)) return *clip;
        return Clips.emplace_back(AnimationClip{.Animation = animation});
    }
};

// Active selects the animation for evaluation and recording.
// With Record enabled, commit a key for each changed animated property.
struct Animations {
    std::vector<std::string> Names;
    uint32_t Active{0};
    bool Record{false};
};
