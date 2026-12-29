#include "animation/Clips.h"
#include "TransformMath.h"

#include "animation/Fields.h"
#include "gpu/MaterialPattern.h"
#include "graph/GraphSchema.h"
#include "render/ObjectGeometry.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"

#include <set>

namespace animation {
namespace {
// Sort independent material writes and merge identical repeats while preserving overlapping writes.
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
    if (overlaps) return;
    std::ranges::sort(channels, {}, [](const auto &channel) { return channel.Target.Offset; });
    // glTF and the material inspector edit RGBA as one field. USD authors RGB and alpha separately.
    auto *rgb = clip.Find(SurfaceTarget(PbrInput::BaseColor));
    const auto *alpha = clip.Find(SurfaceTarget(PbrInput::Alpha));
    if (!rgb || !alpha || alpha->Curve() || rgb->Times != alpha->Times || rgb->Interp != alpha->Interp || rgb->Blocks != alpha->Blocks || rgb->Default != alpha->Default) return;
    const size_t n = alpha->Values().size();
    rgb->Target.Count = 4;
    rgb->Rest.append_range(alpha->Rest);
    rgb->Values().resize(4 * n);
    for (size_t i = n; i-- > 0;) {
        std::memmove(rgb->Values().data() + 4 * i, rgb->Values().data() + 3 * i, 3 * sizeof(float));
        rgb->Values()[4 * i + 3] = alpha->Values()[i];
    }
    channels.erase(channels.begin() + (alpha - channels.data()));
}
} // namespace

void InstallImportedChannels(state::Registry &r, uint32_t animation, std::span<std::pair<state::Entity, AnimationChannel>> channels) {
    std::set<state::Entity> material_owners;
    for (auto &[entity, channel] : channels) {
        if (channel.Target.Component == StoreOf<PBRMaterial>()) material_owners.insert(entity);
        // A visible default still needs a target before playback, including in inactive clips.
        if (channel.Target.Component == state::Key<Visibility>()) r.get_or_emplace<Visibility>(entity);
        r.get_or_emplace<AnimationClips>(entity).Ensure(animation).Channels.push_back(std::move(channel));
    }
    for (const auto entity : material_owners) CanonicalizeImportedMaterialChannels(*r.edit<AnimationClips>(entity).Find(animation));
}

const AnimationClip *ActiveClip(const state::Registry &r, const AnimationClips &clips) {
    return clips.Find(r.get<const Animations>(state::Document).Active);
}

const AnimationClip *ActiveClip(const state::Registry &r, state::Entity e) {
    const auto *clips = r.try_get<const AnimationClips>(e);
    return clips ? ActiveClip(r, *clips) : nullptr;
}
const AnimationChannel *ActiveChannel(const state::Registry &r, state::Entity e, const ChannelTarget &target) {
    const auto *clip = ActiveClip(r, e);
    return clip ? clip->Find(target) : nullptr;
}

namespace {
template<class T, class U>
bool SampleKeys(const AnimationChannel &ch, double time, const std::vector<T> &data, std::span<U> out) {
    const size_t n = ch.Target.Count;
    if (!n || n != out.size() || ch.Times.empty() || data.empty()) return false;
    const size_t i = ch.KeyIndex(time), j = i + 1;
    // Readers store the declaration fallback in blocked samples. Transform operations instead have no value.
    const bool blocked = ch.Blocked(i);
    if (blocked && ch.Target.Component == state::Key<PosedLocal>()) return false;
    const bool cubic = ch.Interp == AnimationInterpolation::CubicSpline;
    const auto ptr = [&](size_t k) { return data.data() + ch.ValueOffset(k); };
    if (time <= ch.Times[i] || j == ch.Times.size() || blocked || ch.Blocked(j) || ch.Interp == AnimationInterpolation::Step || ch.Target.Held()) {
        std::copy_n(ptr(i), n, out.begin());
        return true;
    }
    const auto a = ptr(i), b = ptr(j);
    const double dt = ch.Times[j] - ch.Times[i];
    const T t = T((time - ch.Times[i]) / dt);
    const bool rotation = ch.Target.Kind == ValueKind::Quaternion && n == 4;
    if (cubic) {
        const T t2 = t * t, t3 = t2 * t;
        const T h00 = 2 * t3 - 3 * t2 + 1, h10 = (t3 - 2 * t2 + t) * dt, h01 = -2 * t3 + 3 * t2, h11 = (t3 - t2) * dt;
        for (size_t c = 0; c < n; ++c) out[c] = h00 * a[c] + h10 * a[n + c] + h01 * b[c] + h11 * b[ptrdiff_t(c) - ptrdiff_t(n)];
        if (rotation) {
            double d = 0;
            for (auto x : out) d += x * x;
            if (d > 0)
                for (auto &x : out) x /= std::sqrt(d);
        }
    } else if (rotation) {
        if constexpr (std::same_as<T, float> && std::same_as<U, float>) {
            StoreQuat(out.data(), Slerp(LoadQuat(a), LoadQuat(b), t));
            return true;
        }
        double dot = 0;
        for (int c = 0; c < 4; ++c) dot += a[c] * b[c];
        double u = 1 - t, v = t;
        if (std::abs(dot) < 1 - 1.e-5) {
            const double angle = std::acos(std::abs(dot)), den = std::sin(angle);
            u = std::sin(u * angle) / den;
            v = std::sin(v * angle) / den;
        }
        if (dot < 0) v = -v;
        for (int c = 0; c < 4; ++c) out[c] = T(u * a[c] + v * b[c]);
    } else
        for (size_t c = 0; c < n; ++c) out[c] = a[c] + (b[c] - a[c]) * t;
    return true;
}
template<class T> bool Sample(const AnimationChannel &ch, double seconds, std::span<T> out) {
    if (auto *curve = ch.Curve()) {
        double value;
        if (out.size() != 1) return false;
        if (!usd::SampleCurve(*curve, seconds, value)) {
            if (ch.Target.Component == state::Key<PosedLocal>()) return false;
            value = ch.CurveFallback;
        }
        out.front() = T(value);
        return true;
    }
    if (auto *wide = ch.Wide()) return SampleKeys(ch, seconds, *wide, out);
    return SampleKeys(ch, seconds, ch.Values(), out);
}
} // namespace
void EvaluateChannel(const AnimationChannel &ch, double seconds, std::span<float> out) {
    if (!Sample(ch, seconds, out) && ch.Rest.size() == out.size()) std::ranges::copy(ch.Rest, out.begin());
}
bool SampleOperation(const AnimationChannel &ch, double seconds, std::span<double> out) { return Sample(ch, seconds, out); }

double LastKeySeconds(const state::Registry &r, std::optional<uint32_t> animation) {
    double end = 0;
    for (const auto [_, clips] : r.view<const AnimationClips>(state::Stored).each()) {
        for (const auto &clip : clips.Clips) {
            if (animation && clip.Animation != *animation) continue;
            for (const auto &channel : clip.Channels) {
                if (!channel.Times.empty()) end = std::max(end, channel.Times.back());
            }
        }
    }
    return end;
}

void EndTimelineAt(state::Registry &r, double seconds) {
    // glTF stores key times as 32-bit floats, which can fall slightly after their frame.
    constexpr double Tolerance{1e-3};
    r.patch<TimelineRange>(state::Document, [&](auto &range) { range.EndFrame = std::max(range.StartFrame, 1 + int(std::ceil(seconds * range.Fps - Tolerance))); });
}
} // namespace animation
