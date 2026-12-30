#include "action/Timeline.h"
#include "Panel.h"
#include "Variant.h"
#include "animation/Keying.h"
#include "audio/ScenePlayback.h"
#include "render/LightComponents.h"
#include "render/SceneUpdates.h"
#include "scene/Entity.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionState.h"
#include "usd/Kept.h"
#include "viewport/ViewportEvents.h"

#include <numeric>

namespace action::timeline {
namespace {
int WrapFrame(int frame, const TimelineRange &range) {
    if (frame >= range.StartFrame && frame <= range.EndFrame) return frame;
    const int size = range.EndFrame - range.StartFrame + 1;
    if (size <= 0) return frame;
    return range.StartFrame + ((frame - range.StartFrame) % size + size) % size;
}
} // namespace

void Apply(state::Registry &r, const Action &action) {
    // Present the scene next frame with authored lighting when available.
    const auto enter_presentation = [&](EnterPresentation request) {
        const auto scene = FrameScene(r);
        const auto &range = r.get<const TimelineRange>(state::Document);
        const auto start = ::animation::FrameSeconds(r, range.StartFrame), end = ::animation::FrameSeconds(r, range.EndFrame);
        bool explicit_ibl = r.all_of<ImageLight>(scene), scene_lights = false;
        for (const auto &[e, light] : r.view<const SceneLight>().each()) {
            if (!InScene(r, e, scene) || (!request.ExplicitShading && !VisibleDuring(r, e, start, end))) continue;
            if (light.Type == LightType::Dome) {
                explicit_ibl = true;
                break;
            }
            scene_lights = true;
        }
        const auto lighting = explicit_ibl ? PresentationLighting::SceneImageLight :
            scene_lights                   ? PresentationLighting::SceneLights :
                                             PresentationLighting::MaterialPreview;
        r.get_or_emplace<PendingViewSetup>(state::Document).Presentation = lighting;
    };
    const auto set_frame = [&](double frame) {
        if (auto *audio = r.Resources.find<AudioSamples>()) audio->Reposition = true;
        r.patch<TimelinePlayback>(state::Document, [&](auto &p) { p.CurrentFrame = frame; });
        r.edit<PlaybackFrame>(state::Document).Value = frame;
    };
    const auto step_frame = [&](int delta) {
        const auto current = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
        const int frame = int(delta < 0 ? std::ceil(current) : std::floor(current)) + delta;
        set_frame(r.get<const TimelineNavigation>(state::Document).Wrap ? WrapFrame(frame, r.get<const TimelineRange>(state::Document)) : frame);
    };
    std::visit(
        overloaded{
            enter_presentation,
            [&](const TogglePlay &a) {
                r.patch<TimelinePlayback>(state::Document, [&](auto &p) {
                    p.Playing = !p.Playing;
                    if (p.Playing) {
                        p.Reverse = a.Reverse;
                        p.PlayStartFrame = a.Frame;
                    }
                    p.CurrentFrame = a.Frame;
                });
                r.edit<PlaybackFrame>(state::Document).Value = a.Frame;
            },
            [&](CancelPlay) {
                if (!r.get<const TimelinePlayback>(state::Document).Playing) return;
                r.patch<TimelinePlayback>(state::Document, [](auto &p) { p.Playing = false; p.CurrentFrame = p.PlayStartFrame; });
                r.edit<PlaybackFrame>(state::Document).Value = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
            },
            [&](const SetFrame &a) { set_frame(a.Frame); },
            [&](const SetStartFrame &a) { r.patch<TimelineRange>(state::Document, [&](auto &range) { range.StartFrame = a.Frame; }); },
            [&](const SetEndFrame &a) { r.patch<TimelineRange>(state::Document, [&](auto &range) { range.EndFrame = a.Frame; }); },
            [&](JumpToStart) { JumpToStartFrame(r); },
            [&](JumpToEnd) { set_frame(r.get<const TimelineRange>(state::Document).EndFrame); },
            [&](const OffsetFrame &a) { step_frame(a.Delta); },
            [&](const JumpTime &a) {
                const auto &nav = r.get<const TimelineNavigation>(state::Document);
                const float frames = nav.JumpInSeconds ? nav.JumpDelta * r.get<const TimelineRange>(state::Document).Fps : nav.JumpDelta;
                step_frame(int(std::lround(a.Backward ? -frames : frames)));
            },
            [&](const JumpKeyframe &a) {
                const auto &keys = r.get<const SelectedKeyframes>(state::Document).Frames;
                const double current = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
                const auto &range = r.get<const TimelineRange>(state::Document);
                const bool wrap = r.get<const TimelineNavigation>(state::Document).Wrap;
                // Wrap to the opposite end of the range and ignore keys outside it.
                const auto in_range = [&](double key) { return !wrap || (key >= range.StartFrame && key <= range.EndFrame); };
                const auto first_past = [&](auto &&ordered, auto &&past) -> std::optional<double> {
                    for (double key : ordered)
                        if (in_range(key) && past(key)) return key;
                    if (wrap)
                        for (double key : ordered)
                            if (in_range(key)) return key;
                    return std::nullopt;
                };
                const auto target = a.Next ? first_past(keys, [&](double frame) { return frame > current; }) : first_past(std::views::reverse(keys), [&](double frame) { return frame < current; });
                if (target) set_frame(*target);
            },
            [&](const ShowEditor &a) {
                if (a.Owner != state::Null && !r.valid(a.Owner)) return;
                auto &panels = r.Resources.get<PanelsState>();
                panels.Curve = {};
                panels.Clips = {};
                if (a.Owner == state::Null) return;
                panels.Timeline.Visible = true;
                if (const auto *curve = std::get_if<ChannelTarget>(&a.Target)) panels.Curve = {a.Owner, *curve};
                else panels.Clips = {.Owner = a.Owner, .Set = std::get<size_t>(a.Target), .Fit = true};
            },
            [&](SelectPoint a) {
                auto &panels = r.Resources.get<PanelsState>();
                if (panels.Curve.Owner != state::Null) panels.Curve.Selected = a.Index;
                else {
                    panels.Clips.Timing = a.Timing;
                    panels.Clips.Index = a.Index;
                }
            },
            [&](FitEditor) {
                auto &panels = r.Resources.get<PanelsState>();
                if (panels.Curve.Owner != state::Null) {
                    panels.Curve.Top = panels.Curve.Bottom = 0;
                    panels.Curve.Samples.clear();
                } else panels.Clips.Fit = true;
            },
            [&](ScrollView a) {
                auto view = r.get<const TimelineView>(state::Document);
                const auto at = view.Frame(a.AnchorPx - a.PanPx, 0);
                view.PixelsPerFrame = TimelineView::Zoom(view.PixelsPerFrame * std::pow(1.1f, a.ZoomSteps));
                view.ViewCenterFrame = float(at - a.AnchorPx / view.PixelsPerFrame);
                r.replace<TimelineView>(state::Document, view);
            },
            [&](FrameClips a) {
                const auto *clips = r.try_get<const usd::ValueClips>(a.Owner);
                if (!clips || a.Set >= clips->Sets.size()) return;
                const auto &set = clips->Sets[a.Set];
                const auto &range = r.get<const TimelineRange>(state::Document);
                const auto left = std::min<double>(range.StartFrame, clips->Frame(set.First(), range.Fps));
                const auto right = std::max<double>(range.EndFrame, clips->Frame(set.Last(), range.Fps));
                r.replace<TimelineView>(state::Document, TimelineView{TimelineView::Zoom(float(a.Width / std::max(1., right - left))), float(std::midpoint(left, right))});
            },
        },
        action
    );
}
} // namespace action::timeline
