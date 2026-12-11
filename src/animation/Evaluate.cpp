#include "animation/Evaluate.h"

#include "TransformMath.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "scene/Entity.h"
#include "scene/Instance.h"

namespace animation {
void EvaluateFields(state::Registry &r, float seconds) {
    std::vector<float> value;
    for (const auto entity : SortedEntities(r.view<const AnimationClips>())) {
        const auto *clip = ActiveClip(r, r.get<const AnimationClips>(entity));
        if (!clip) continue;
        for (const auto &channel : clip->Channels) {
            if (channel.Target.Component == state::Key<PosedLocal>()) continue;
            value.resize(channel.Target.Count);
            EvaluateChannel(channel, seconds, value);
            WriteField(r, entity, channel.Target, value);
        }
    }
}

void EvaluatePoses(state::Registry &r, float seconds, std::span<const state::Entity> entities) {
    std::vector<float> value;
    for (const auto entity : entities) {
        const auto source = SourceOfCopy(r, entity);
        const auto *clips = r.try_get<const AnimationClips>(source);
        const auto *clip = clips ? ActiveClip(r, *clips) : nullptr;
        if (!clip) continue;
        // The node's pose, seeded from its Transform so unanimated components follow edits to it.
        std::optional<Transform> pose;
        for (const auto &channel : clip->Channels) {
            if (channel.Target.Component != state::Key<PosedLocal>()) continue;
            if (!pose) {
                const auto *transform = r.try_get<const Transform>(entity);
                if (!transform) break;
                pose = *transform;
            }
            value.resize(channel.Target.Count);
            EvaluateChannel(channel, seconds, value);
            std::memcpy(reinterpret_cast<std::byte *>(&*pose) + channel.Target.Offset, value.data(), value.size() * sizeof(float));
        }
        // Publish pose writes only on changes.
        if (!pose) continue;
        if (const auto *edited = r.try_get<const UnkeyedPose>(source)) {
            if (edited->Components & TranslationBit) pose->P = edited->Value.P;
            if (edited->Components & RotationBit) pose->R = edited->Value.R;
            if (edited->Components & ScaleBit) pose->S = edited->Value.S;
        }
        if (const auto *posed = r.try_get<const PosedLocal>(entity)) {
            if (posed->Value != *pose) r.replace<PosedLocal>(entity, *pose);
        } else {
            r.emplace<PosedLocal>(entity, *pose);
        }
    }
}

void EvaluatePoses(state::Registry &r, float seconds) {
    std::vector<state::Entity> stale;
    for (const auto entity : r.view<const PosedLocal, const Transform>()) {
        if (!PosedTransformComponents(r, entity)) stale.emplace_back(entity);
    }
    for (const auto entity : stale) r.remove<PosedLocal>(entity);
    EvaluatePoses(r, seconds, AnimatedEntities(r));
}
} // namespace animation
