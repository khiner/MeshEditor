#pragma once

#include "action/Emit.h"
#include "animation/AnimationData.h"
#include "timeline/Timeline.h"

namespace action::timeline {
// Automatic presentation chooses lighting from the capture range.
struct EnterPresentation {
    bool ExplicitShading{};
};

// Record Frame to reproduce the stop position and use Reverse only at playback start.
struct TogglePlay {
    double Frame;
    bool Reverse{false};
};
struct CancelPlay {};
struct SetFrame {
    double Frame;
};
struct SetStartFrame {
    int Frame;
};
struct SetEndFrame {
    int Frame;
};
struct JumpToStart {};
struct JumpToEnd {};
struct OffsetFrame {
    int Delta;
};
struct JumpTime {
    bool Backward;
};
// Navigate among keyframes of selected objects.
struct JumpKeyframe {
    bool Next;
};
struct ScrollView {
    float PanPx, ZoomSteps, AnchorPx;
};
struct FrameClips {
    state::Entity Owner;
    uint32_t Set;
    float Width;
};

// A null owner closes the editor and shows the keyframe summary.
struct ShowEditor {
    state::Entity Owner{state::Null};
    std::variant<size_t, ChannelTarget> Target;
};
struct SelectPoint {
    size_t Index;
    bool Timing{};
};
struct FitEditor {};

using Action = std::variant<TogglePlay, CancelPlay, SetFrame, SetStartFrame, SetEndFrame, JumpToStart, JumpToEnd, OffsetFrame, JumpTime, JumpKeyframe, ScrollView, EnterPresentation, ShowEditor, SelectPoint, FitEditor, FrameClips>;

void Apply(state::Registry &, const Action &);
} // namespace action::timeline
namespace action {
void Append(Destination, timeline::Action);
}
