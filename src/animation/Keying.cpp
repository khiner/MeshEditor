#include "animation/Keying.h"
#include "animation/MorphWeights.h"

#include "animation/Clips.h"
#include "animation/Fields.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"
#include "usd/LightFields.h"

namespace animation {
void PublishClips(state::Registry &r, state::Entity e, AnimationClips &clips) {
    std::erase_if(clips.Clips, [](const auto &clip) { return clip.Channels.empty(); });
    if (clips.Clips.empty()) r.remove<AnimationClips>(e);
    else r.patch<AnimationClips>(e);
}

namespace {
// Keys closer than this in seconds replace each other.
constexpr double KeyEpsilon{1e-10};

// Return the key index at `seconds`, or the insertion index with false when no key exists.
std::pair<size_t, bool> FindKey(std::span<const double> times, double seconds) {
    const size_t i = std::ranges::lower_bound(times, seconds) - times.begin();
    if (i < times.size() && times[i] == seconds) return {i, true};
    if (i && seconds - times[i - 1] <= KeyEpsilon && (i == times.size() || seconds - times[i - 1] < times[i] - seconds)) return {i - 1, true};
    return {i, i < times.size() && times[i] - seconds <= KeyEpsilon};
}

void SplitWeights(AnimationClip &clip, std::optional<double> at = {}) {
    for (auto &channel : clip.Channels) {
        if (channel.Target.Component != state::Key<MorphWeightRange>() || channel.Target.Count <= 1) continue;
        if (at && !FindKey(channel.Times, *at).second) return;
        auto packed = std::move(channel);
        channel = WeightComponent(packed, 0);
        for (uint32_t i = 1; i < packed.Target.Count; ++i) clip.Channels.push_back(WeightComponent(packed, i));
        return;
    }
}

// Missing fields count as unchanged.
bool FieldChanged(const state::Registry &r, state::Entity e, const AnimationChannel &channel, double seconds, std::vector<float> &scratch) {
    if (channel.Target.Discrete()) return ReadChoice(r, e, channel.Target) != channel.Choice(seconds);
    if (StackChannel(channel.Target)) {
        auto *pending = r.try_get<const UnkeyedPose>(e);
        if (!pending) return false;
        const auto *edit = pending->Find(channel.Target.Offset);
        if (!edit) return false;
        std::array<double, 16> sample;
        const auto *op = r.get<const TransformStack>(e).Find(edit->Id);
        return !std::ranges::equal(op->Sample(channel, seconds, sample), edit->Value);
    }
    if (channel.Target.WideScalar()) {
        const auto *field = FieldData(r, e, channel.Target);
        return field && SampleDouble(channel, seconds) != WideField(channel.Target, field);
    }
    scratch.resize(2 * channel.Target.Count);
    const auto current = std::span{scratch}.first(channel.Target.Count), animated = std::span{scratch}.last(channel.Target.Count);
    if (!ReadField(r, e, channel.Target, current)) return false;
    EvaluateChannel(channel, seconds, animated);
    return !SameValue(channel.Target, current, animated);
}

// Visit active channels that differ from their evaluated values at seconds until fn returns true.
void ForEachChanged(const state::Registry &r, double seconds, auto &&fn) {
    std::vector<float> scratch;
    for (const auto [entity, clips] : r.view<const AnimationClips>(state::Stored).each()) {
        for (const auto &channel : ChannelsOf(ActiveClip(r, clips))) {
            if (!FieldChanged(r, entity, channel, seconds, scratch)) continue;
            const auto &target = channel.Target;
            if (target.Component != state::Key<MorphWeightRange>() || target.Count == 1) {
                if (fn(KeyTarget{entity, target})) return;
                continue;
            }
            // FieldChanged leaves the current and sampled values side by side. Auto-key only the edited weights.
            for (uint32_t i = 0; i < target.Count; ++i) {
                const auto scalar = WeightTarget(target.Offset / sizeof(float) + i);
                if (!SameValue(scalar, {&scratch[i], 1}, {&scratch[target.Count + i], 1}) && fn(KeyTarget{entity, scalar})) return;
            }
        }
    }
}
} // namespace

void ResizeWeightChannels(state::Registry &r, state::Entity object, std::optional<uint32_t> removed) {
    auto *clips = r.try_edit<AnimationClips>(object);
    if (!clips) return;
    for (auto &clip : clips->Clips) {
        SplitWeights(clip);
        if (!removed) continue;
        std::erase_if(clip.Channels, [&](const auto &ch) { return ch.Target == WeightTarget(*removed); });
        for (auto &ch : clip.Channels)
            if (ch.Target.Component == state::Key<MorphWeightRange>() && ch.Target.Offset > *removed * sizeof(float)) ch.Target.Offset -= sizeof(float);
    }
    PublishClips(r, object, *clips);
}

uint32_t EnsureActiveAnimation(state::Registry &r) {
    if (const auto &a = r.get<const Animations>(state::Document); !a.Names.empty()) return a.Active;
    auto &animations = r.edit<Animations>(state::Document);
    animations.Names.emplace_back("Animation");
    animations.Active = 0;
    return animations.Active;
}

double CurrentSeconds(const state::Registry &r) {
    return FrameSeconds(r, r.get<const TimelinePlayback>(state::Document).CurrentFrame);
}
double FrameSeconds(const state::Registry &r, double frame) {
    return (frame - 1.) / r.get<const TimelineRange>(state::Document).Fps;
}

ChannelState QueryChannel(const state::Registry &r, const KeyTarget &key, double seconds) {
    const auto *channel = ActiveChannel(r, key.Entity, key.Target);
    if (!channel) return {};
    std::vector<float> scratch;
    return {.HasChannel = true, .KeyAtFrame = FindKey(channel->Times, seconds).second, .Changed = FieldChanged(r, key.Entity, *channel, seconds, scratch)};
}

std::vector<ChannelState> WeightChannels(const state::Registry &r, state::Entity e, std::span<const float> values) {
    std::vector<ChannelState> result(values.size());
    const auto seconds = CurrentSeconds(r);
    std::vector<float> sample;
    for (const auto &channel : ChannelsOf(ActiveClip(r, e))) {
        if (channel.Target.Component != state::Key<MorphWeightRange>()) continue;
        const auto first = channel.Target.Offset / sizeof(float);
        if (first + channel.Target.Count > values.size()) continue;
        sample.resize(channel.Target.Count);
        EvaluateChannel(channel, seconds, sample);
        const bool keyed = FindKey(channel.Times, seconds).second;
        for (uint32_t i = 0; i < sample.size(); ++i) result[first + i] = {true, keyed, !SameValue(WeightTarget(first + i), values.subspan(first + i, 1), {&sample[i], 1})};
    }
    return result;
}

void InsertKeys(state::Registry &r, std::span<const KeyTarget> keys, double seconds) {
    std::vector<float> value;
    state::Entity owner = state::Null;
    AnimationClip *clip = nullptr;
    for (const auto &key : keys) {
        const TransformOp *op = nullptr;
        std::vector<double> sample;
        if (StackChannel(key.Target)) {
            const auto *stack = r.try_get<const TransformStack>(key.Entity);
            op = stack ? stack->Find(key.Target.Offset) : nullptr;
            if (!op || OpTarget(*op) != key.Target) continue;
            sample = OpValue(r, key.Entity, *op, seconds);
            if (sample.empty()) continue;
        } else if (key.Target.WideScalar()) {
            const auto *field = FieldData(r, key.Entity, key.Target);
            if (!field) continue;
            sample = {WideField(key.Target, field)};
        } else if (!key.Target.Discrete()) {
            value.resize(key.Target.Count);
            if (value.empty() || !ReadField(r, key.Entity, key.Target, value)) continue;
        }
        if (owner != key.Entity) {
            if (owner != state::Null) r.patch<AnimationClips>(owner);
            owner = key.Entity;
            const auto animation = EnsureActiveAnimation(r);
            clip = &r.get_or_emplace<AnimationClips>(owner).Ensure(animation);
        }
        const auto insert = [&](const ChannelTarget &target, std::span<const float> fields) {
            auto *channel = clip->Find(target);
            if (!channel) {
                channel = &clip->Channels.emplace_back(AnimationChannel{.Target = target});
                if (target.Discrete()) channel->Keys = std::vector<InputChoice>{ReadChoice(r, owner, target)};
                else if (target.WideScalar() || (op && op->Precision == OpPrecision::Double)) {
                    channel->Keys.emplace<std::vector<double>>();
                    if (target.WideScalar()) channel->WideRest = sample.front();
                } else if (target.Component != state::Key<PosedLocal>()) channel->Rest.assign_range(fields);
            }
            auto &ch = *channel;
            const auto [i, replace] = FindKey(ch.Times, seconds);
            if (auto *curve = ch.Curve()) {
                ch.SetCurve(usd::KeyCurve(*curve, replace ? ch.Times[i] : seconds, sample.empty() ? fields.front() : sample.front()));
                return;
            }
            if (!replace) {
                ch.Times.insert(ch.Times.begin() + i, seconds);
                for (auto &k : ch.Blocks)
                    if (k >= i) ++k;
            } else std::erase(ch.Blocks, i);
            if (target.Discrete()) {
                if (!replace) ch.Choices().emplace(ch.Choices().begin() + i + 1);
                ch.Choices()[i + 1] = ReadChoice(r, owner, target);
                return;
            }
            const auto store = [&](auto &data) {
                const auto stride = target.Count * (ch.Interp == AnimationInterpolation::CubicSpline ? 3 : 1);
                if (!replace) data.insert(data.begin() + i * stride, stride, 0);
                const auto dest = data.begin() + ch.ValueOffset(i);
                if (sample.empty()) std::ranges::copy(fields, dest);
                else std::ranges::copy(sample, dest);
            };
            if (auto *wide = ch.Wide()) store(*wide);
            else store(ch.Values());
        };
        const bool weights = key.Target.Component == state::Key<MorphWeightRange>();
        if (weights && key.Target.Count == 1) SplitWeights(*clip);
        if (weights && key.Target.Count > 1 && std::ranges::any_of(clip->Channels, [&](const auto &ch) { return ch.Target.Component == key.Target.Component && ch.Target.Count == 1; })) {
            for (uint32_t i = 0; i < key.Target.Count; ++i) insert(WeightTarget(key.Target.Offset / sizeof(float) + i), {&value[i], 1});
        } else insert(key.Target, value);
        if (key.Target.Component == state::Key<SceneLight>()) usd::DisconnectLightInput(r, key.Entity, key.Target.Offset);
        if (key.Target.Component == state::Key<PosedLocal>()) ClearOpEdit(r, key.Entity, key.Target.Offset);
    }
    if (owner != state::Null) r.patch<AnimationClips>(owner);
}

void DeleteKeys(state::Registry &r, state::Entity entity, const std::optional<ChannelTarget> &target, double seconds) {
    auto *clips = r.try_edit<AnimationClips>(entity);
    auto *clip = clips ? clips->Find(r.get<const Animations>(state::Document).Active) : nullptr;
    if (!clip) return;
    const bool weights = target && target->Component == state::Key<MorphWeightRange>();
    if (weights && target->Count == 1) SplitWeights(*clip, seconds);
    bool changed = false;
    for (auto &ch : clip->Channels) {
        if (target && ch.Target != *target && !(weights && target->Count > 1 && ch.Target.Component == target->Component && ch.Target.Offset / sizeof(float) < target->Count)) continue;
        const auto [i, found] = FindKey(ch.Times, seconds);
        if (!found) continue;
        const auto erase = [&](auto &data) {
            const auto stride = data.size() / ch.Times.size();
            data.erase(data.begin() + i * stride, data.begin() + (i + 1) * stride);
        };
        if (auto *curve = ch.Curve()) ch.Keys = usd::ChangeKnot(*curve, ch.Times[i], nullptr);
        else if (ch.Target.Discrete()) ch.Choices().erase(ch.Choices().begin() + 1 + i);
        else if (auto *wide = ch.Wide()) erase(*wide);
        else erase(ch.Values());
        std::erase(ch.Blocks, i);
        for (auto &k : ch.Blocks)
            if (k > i) --k;
        ch.Times.erase(ch.Times.begin() + i);
        if (ch.Target.Component == state::Key<PosedLocal>()) ClearOpEdit(r, entity, ch.Target.Offset);
        if (ch.Times.empty()) WriteField(r, entity, ch);
        changed = true;
    }
    if (changed) EraseChannels(r, entity, *clips, [](const auto &ch) { return ch.Times.empty(); });
}

void RemoveLightChannels(state::Registry &r, state::Entity e) {
    if (auto *clips = r.try_edit<AnimationClips>(e))
        EraseChannels(r, e, *clips, [](const auto &ch) { return ch.Target.Component == state::Key<SceneLight>(); });
}

void RemoveTransformChannels(state::Registry &r, state::Entity e, std::optional<uint32_t> id) {
    if (auto *clips = r.try_edit<AnimationClips>(e))
        EraseChannels(r, e, *clips, [&](auto &ch) { return ch.Target.Component == state::Key<PosedLocal>() && (!id || ch.Target.Offset == *id); });
}

bool AnyChanged(const state::Registry &r, double seconds) {
    bool any = false;
    ForEachChanged(r, seconds, [&](const KeyTarget &) { return any = true; });
    return any;
}

void RestoreRest(state::Registry &r, uint32_t from, uint32_t to) {
    for (const auto [entity, clips] : r.view<const AnimationClips>(state::Stored).each()) {
        const auto *leaving = clips.Find(from);
        if (!leaving) continue;
        const auto *entering = clips.Find(to);
        for (const auto &channel : leaving->Channels) {
            if (!entering || !entering->Find(channel.Target)) WriteField(r, entity, channel);
        }
    }
}

void RecordChanged(state::Registry &r, double seconds) {
    std::vector<KeyTarget> changed;
    ForEachChanged(r, seconds, [&](const KeyTarget &key) {
        changed.emplace_back(key);
        return false;
    });
    InsertKeys(r, changed, seconds);
}
} // namespace animation
