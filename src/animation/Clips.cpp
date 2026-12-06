#include "animation/Clips.h"
#include "TransformMath.h"

#include "animation/Fields.h"
#include "scene/Entity.h"
#include "scene/Instance.h"

#include <set>

namespace animation {
namespace {
// The left endpoint of the keyframe interval containing `t`.
uint32_t FindKeyframe(std::span<const float> times, float t) {
    if (times.size() <= 1 || t <= times.front()) return 0;
    if (t >= times.back()) return times.size() - 2;
    return std::distance(times.begin(), std::ranges::upper_bound(times, t)) - 1;
}

// Orders independent material fields and merges only repeated identical writes, preserving overlapping writes.
void CanonicalizeImportedMaterialChannels(AnimationClip &clip) {
    auto &channels = clip.Channels;
    if (std::ranges::any_of(channels, [](const auto &channel) {
            const auto &t = channel.Target;
            return t.Component != StoreOf<PBRMaterial>() || t.Count == 0 || t.Offset % sizeof(float) != 0 || t.Offset + t.Count * sizeof(float) > sizeof(PBRMaterial);
        })) return;
    std::array<int32_t, sizeof(PBRMaterial) / sizeof(float)> last_write;
    last_write.fill(-1);
    uint32_t kept = 0u;
    bool overlaps = false;
    for (uint32_t i = 0u; i < channels.size(); ++i) {
        const auto &channel = channels[i];
        const auto words = std::span{last_write}.subspan(channel.Target.Offset / sizeof(float), channel.Target.Count);
        const auto previous = words.front();
        if (previous >= 0 && channels[previous] == channel && std::ranges::all_of(words, [previous](int32_t n) { return n == previous; })) continue;
        overlaps |= std::ranges::any_of(words, [](int32_t n) { return n >= 0; });
        std::ranges::fill(words, int32_t(kept));
        if (kept != i) channels[kept] = std::move(channels[i]);
        ++kept;
    }
    channels.resize(kept);
    if (!overlaps) std::ranges::sort(channels, {}, [](const auto &channel) { return channel.Target.Offset; });
}
} // namespace

const AnimationClips *ClipsOf(const state::Registry &r, state::Entity e) {
    return r.try_get<const AnimationClips>(SourceOfCopy(r, e));
}
void InstallImportedChannels(state::Registry &r, uint32_t animation, std::span<std::pair<state::Entity, AnimationChannel>> channels) {
    std::set<state::Entity> material_owners;
    for (auto &[entity, channel] : channels) {
        auto &clips = r.get_or_emplace<AnimationClips>(entity);
        auto *clip = clips.Find(animation);
        if (!clip) clip = &clips.Clips.emplace_back(AnimationClip{.Animation = animation});
        if (channel.Target.Component == StoreOf<PBRMaterial>()) material_owners.insert(entity);
        clip->Channels.push_back(std::move(channel));
    }
    for (const auto entity : material_owners) CanonicalizeImportedMaterialChannels(*r.edit<AnimationClips>(entity).Find(animation));
}

std::vector<state::Entity> AnimatedEntities(const state::Registry &r) {
    auto entities = SortedEntities(r.view<const AnimationClips>());
    for (const auto e : r.view<const CopyOf>())
        if (ClipsOf(r, e)) entities.push_back(e);
    std::ranges::sort(entities);
    return entities;
}

const AnimationClip *ActiveClip(const state::Registry &r, const AnimationClips &clips) {
    return clips.Find(r.get<const Animations>(state::Document).Active);
}

void EvaluateChannel(const AnimationChannel &channel, float seconds, std::span<float> out) {
    const uint32_t n = channel.Target.Count;
    if (n == 0 || n != out.size() || channel.Times.empty()) return;
    const bool rotation = channel.Target.Kind == ValueKind::Quaternion && n == 4;
    const auto k = FindKeyframe(channel.Times, seconds);
    const auto k1 = std::min<uint32_t>(k + 1, channel.Times.size() - 1);
    const float t0 = channel.Times[k], t1 = channel.Times[k1];
    const float dt = t1 - t0;
    const float alpha = dt > 0 ? std::clamp((seconds - t0) / dt, 0.f, 1.f) : 0.f;
    if (channel.Interp == AnimationInterpolation::Step || channel.Target.Kind == ValueKind::Bool || dt <= 0) {
        const auto stride = channel.Interp == AnimationInterpolation::CubicSpline ? 3 * n : n;
        const auto offset = channel.Interp == AnimationInterpolation::CubicSpline ? n : 0;
        std::copy_n(channel.Values.data() + (alpha >= 1.f ? k1 : k) * stride + offset, n, out.begin());
        return;
    }
    if (channel.Interp == AnimationInterpolation::Linear) {
        const float *v0 = channel.Values.data() + k * n, *v1 = channel.Values.data() + k1 * n;
        if (rotation) return StoreQuat(out.data(), Slerp(LoadQuat(v0), LoadQuat(v1), alpha));
        for (uint32_t i = 0; i < n; ++i) out[i] = v0[i] + (v1[i] - v0[i]) * alpha;
        return;
    }
    // Cubic keys store the in tangent, value, and out tangent per component.
    const float a2 = alpha * alpha, a3 = a2 * alpha;
    const float h00 = 2 * a3 - 3 * a2 + 1, h10 = (a3 - 2 * a2 + alpha) * dt, h01 = -2 * a3 + 3 * a2, h11 = (a3 - a2) * dt;
    const float *kf0 = channel.Values.data() + k * 3 * n, *kf1 = channel.Values.data() + k1 * 3 * n;
    for (uint32_t i = 0; i < n; ++i) out[i] = h00 * kf0[n + i] + h10 * kf0[2 * n + i] + h01 * kf1[n + i] + h11 * kf1[i];
    if (rotation) StoreQuat(out.data(), Normalize(LoadQuat(out.data())));
}

float LastKeySeconds(const state::Registry &r, std::optional<uint32_t> animation) {
    float end = 0;
    for (const auto [_, clips] : r.view<const AnimationClips>().each()) {
        for (const auto &clip : clips.Clips) {
            if (animation && clip.Animation != *animation) continue;
            for (const auto &channel : clip.Channels) {
                if (!channel.Times.empty()) end = std::max(end, channel.Times.back());
            }
        }
    }
    return end;
}

uint8_t PosedTransformComponents(const state::Registry &r, state::Entity e) {
    const auto *clips = r.all_of<Animations>(state::Document) ? ClipsOf(r, e) : nullptr;
    const auto *clip = clips ? ActiveClip(r, *clips) : nullptr;
    if (!clip) return 0;
    uint8_t mask = 0;
    for (const auto &channel : clip->Channels) {
        if (channel.Target.Component != state::Key<PosedLocal>()) continue;
        if (channel.Target.Offset == offsetof(Transform, P)) mask |= TranslationBit;
        else if (channel.Target.Offset == offsetof(Transform, R)) mask |= RotationBit;
        else if (channel.Target.Offset == offsetof(Transform, S)) mask |= ScaleBit;
    }
    return mask;
}
} // namespace animation
