#pragma once

#include "action/Emit.h"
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
struct SetView {
    float PixelsPerFrame, ViewCenterFrame;
};

using Action = std::variant<TogglePlay, CancelPlay, SetFrame, SetStartFrame, SetEndFrame, JumpToStart, JumpToEnd, OffsetFrame, JumpTime, JumpKeyframe, SetView, EnterPresentation>;

void Apply(state::Registry &, const Action &);
} // namespace action::timeline
namespace action {
void Append(Destination, timeline::Action);
}
