#include "animation/Evaluate.h"

#include "TransformMath.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "scene/Entity.h"
#include "scene/SceneChanges.h"
#include "state/Registry.h"

namespace animation {
std::optional<Transform> EvaluatePose(const Transform *rest, std::span<const AnimationChannel> channels, double seconds, const UnkeyedPose *pending) {
    std::optional<Transform> pose;
    if (!rest) return pose;
    for (const auto &channel : channels) {
        const auto &target = channel.Target;
        if (target.Component != state::Key<PosedLocal>() || target.Offset >= sizeof(Transform)) continue;
        if (!pose) pose = *rest;
        float value[4];
        if (auto *edit = pending ? pending->Find(target.Offset) : nullptr) std::ranges::copy(edit->Value, value);
        else EvaluateChannel(channel, seconds, std::span{value}.first(target.Count));
        std::memcpy(reinterpret_cast<std::byte *>(&*pose) + target.Offset, value, target.Count * sizeof(float));
    }
    return pose;
}

void EvaluateOwners(state::Registry &r, double seconds, bool all, bool fields) {
    std::vector<float> value;
    const auto evaluate = [&](state::Entity entity) {
        const auto channels = ChannelsOf(ActiveClip(r, entity));
        const auto *transform = r.try_get<const Transform>(entity);
        const auto *pending = r.try_get<const UnkeyedPose>(entity);
        const auto pose = EvaluatePose(transform, channels, seconds, pending);
        if (fields && !state::IsDerived(entity))
            for (const auto &channel : channels) {
                if (channel.Target.Component == state::Key<PosedLocal>()) continue;
                value.resize(channel.Target.Count);
                EvaluateChannel(channel, seconds, value);
                WriteField(r, entity, channel.Target, value);
            }
        if (auto *stack = state::IsDerived(entity) ? nullptr : r.try_get<const TransformStack>(entity))
            r.replace_if_changed(entity, EvaluateStack(*stack, channels, seconds, pending));
        else r.remove<StackPose>(entity);
        if (pose) r.replace_if_changed(entity, PosedLocal{*pose});
        else if (transform) r.remove<PosedLocal>(entity);
    };

    // These sets are disjoint. Poses and animated fields never write the input set.
    const auto &inputs = r.Resources.get<const SceneChanges>().PoseInputs;
    if (all)
        for (auto e : r.view<const AnimationClips>(state::Stored)) evaluate(e);
    for (auto e : inputs.Documents()) {
        if (r.all_of<AnimationClips>(e) ? !all : r.any_of<TransformStack, StackPose, PosedLocal>(e)) evaluate(e);
    }
    if (r.Blocks.empty()) return;
    const auto overrides = r.view<const Transform>(state::Placements);
    if (!all) state::ForEachMarked(overrides, inputs, evaluate);
    else
        for (auto e : overrides)
            if (!r.stores<AnimationClips>(e) && (inputs.contains(e) || r.all_of<AnimationClips>(e))) evaluate(e);
}

} // namespace animation
