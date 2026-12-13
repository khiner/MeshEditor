#pragma once

#include "animation/AnimationSchema.h"
#include "numeric/quat.h"

#include <algorithm>
#include <vector>

using numeric::quat;

// Linear mode uses slerp for quaternions and booleans always change in discrete steps.
enum class ValueKind : uint8_t {
    Float,
    Quaternion,
    Bool,
};

enum class AnimationInterpolation : uint8_t {
    Step,
    Linear,
    CubicSpline
};

// Address Count floats at byte Offset in the clip entity's component, material buffer record or morph weights.
// Use each field's native units and byte layout, including quaternion storage.
struct ChannelTarget {
    state::TypeKey Component;
    uint16_t Offset{0};
    uint16_t Count{0};
    ValueKind Kind{ValueKind::Float};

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
    std::vector<float> Times;
    std::vector<float> Values;
    std::vector<float> Rest;

    bool operator==(const AnimationChannel &) const = default;
};

struct AnimationClip {
    uint32_t Animation;
    std::vector<AnimationChannel> Channels;

    bool operator==(const AnimationClip &) const = default;
};

struct AnimationClips {
    std::vector<AnimationClip> Clips;

    auto *Find(this auto &self, uint32_t animation) {
        const auto it = std::ranges::find(self.Clips, animation, &AnimationClip::Animation);
        return it != self.Clips.end() ? &*it : nullptr;
    }
};

// Active selects the animation for evaluation and recording.
// With Record enabled, commit a key for each changed animated property.
struct Animations {
    std::vector<std::string> Names;
    uint32_t Active{0};
    bool Record{false};
};
