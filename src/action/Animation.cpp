#include "action/Animation.h"

#include "action/ScopeResolve.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "timeline/Timeline.h"
#include "viewport/InteractionComponents.h"

#include <cmath>

namespace action::animation {
namespace {
using ::animation::KeyTarget;

void ForEachKeyOwner(const state::Registry &r, const Target &target, auto &&fn) {
    if (r.get<const Interaction>(state::Document).Mode == InteractionMode::Pose) {
        ForEachTarget(target, [&] { return FindActiveBone(r); }, [&](auto &&visit) { for (auto e : r.view<const BoneSelection>()) visit(e); }, fn);
    } else {
        ForEachTarget(target, [&] { return FindActiveEntity(r); }, [&](auto &&visit) { ForEachSelectedWith<Transform>(r, visit); }, fn);
    }
}

std::vector<KeyTarget> Targets(const state::Registry &r, const KeyScope &keys) {
    std::vector<KeyTarget> targets;
    ForEachKeyOwner(r, keys.Target, [&](state::Entity e) {
        if (keys.Channel) targets.emplace_back(e, *keys.Channel);
        else {
            if (auto *stack = r.try_get<const TransformStack>(e))
                for (auto &op : stack->Values) targets.emplace_back(e, OpTarget(op));
            for (const auto &target : ::animation::TransformTargets(r, e)) targets.emplace_back(e, target);
        }
    });
    return targets;
}

} // namespace

void Apply(state::Registry &r, const Action &action) {
    std::visit(
        overloaded{
            [&](const InsertKey &a) { ::animation::InsertKeys(r, Targets(r, a.Keys), ::animation::CurrentSeconds(r)); },
            [&](const DeleteKey &a) {
                const double seconds = ::animation::CurrentSeconds(r);
                ForEachKeyOwner(r, a.Keys.Target, [&](auto e) { ::animation::DeleteKeys(r, e, a.Keys.Channel, seconds); });
            },
            [&](RecordChanged) { ::animation::RecordChanged(r, ::animation::CurrentSeconds(r)); },
            [&](const AddAnimation &a) {
                r.patch<Animations>(state::Document, [&](auto &animations) {
                    animations.Names.emplace_back(a.Name);
                    animations.Active = uint32_t(animations.Names.size() - 1);
                });
            },
            [&](const RenameAnimation &a) {
                r.patch<Animations>(state::Document, [&](auto &animations) {
                    if (a.Index < animations.Names.size()) animations.Names[a.Index] = a.Name;
                });
            },
            [&](const SelectAnimation &a) {
                const auto &animations = r.get<const Animations>(state::Document);
                if (a.Index >= animations.Names.size()) return;
                if (a.Index != animations.Active) ::animation::RestoreRest(r, animations.Active, a.Index);
                r.patch<Animations>(state::Document, [&](auto &animations) { animations.Active = a.Index; });
                const double end = ::animation::LastKeySeconds(r, a.Index);
                r.patch<TimelineRange>(state::Document, [&](auto &range) { range.EndFrame = std::max(range.StartFrame, int(std::ceil(end * range.Fps))); });
                JumpToStartFrame(r);
            },
        },
        action
    );
}
} // namespace action::animation
