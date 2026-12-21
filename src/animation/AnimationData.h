#pragma once

#include "animation/AnimationSchema.h"
#include "numeric/quat.h"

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

    bool Held() const { return Kind == ValueKind::Bool || Kind == ValueKind::Choice || Kind == ValueKind::Integer; }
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
struct AnimationChannel {
    ChannelTarget Target;
    AnimationInterpolation Interp{AnimationInterpolation::Linear};
    std::vector<double> Times;
    std::vector<float> Values;
    std::vector<float> Rest;
    // Double fields, signed integers and double operations use Wide instead of Values. Blocks holds the indices of keys without resolved values.
    std::vector<double> Wide;
    std::vector<uint32_t> Blocks;
    double WideRest{};
    bool NoDefault{}; // Numeric samples can exist without a default-time value.

    bool Blocked(size_t i) const { return std::ranges::binary_search(Blocks, uint32_t(i)); }
    size_t ValueOffset(size_t i) const { return (Interp == AnimationInterpolation::CubicSpline ? 3 * i + 1 : i) * Target.Count; }
    std::span<const double> Key(size_t i, std::span<double> scratch) const {
        if (!Wide.empty()) return std::span{Wide}.subspan(ValueOffset(i), Target.Count);
        std::copy_n(Values.data() + ValueOffset(i), Target.Count, scratch.begin());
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
