#pragma once

#include "action/Timeline.h"

void RenderTimeline(state::Registry &, bool &scrubbing, bool interactive);
void DrawTimelineStyle(state::Registry &);

// Left and Right step a frame, Shift jumps to an endpoint and Ctrl uses the navigation delta.
// Up and Down select adjacent keys and Escape cancels playback.
// Text input and keyboard widget navigation take priority.
void HandleTimelineShortcuts(const TimelinePlayback &);

struct ImVec2;
namespace usd {
struct ValueClips;
}
namespace ui {
double SnapFrame(double frame);
void ValueClipProperties(state::Registry &, state::Entity, bool interactive = true);
const usd::ValueClips *ClipToolbar(state::Registry &, const TimelineRange &, double frame, bool interactive);
void ClipRows(state::Registry &, const usd::ValueClips &, double fps, const TimelineView &, ImVec2 min, ImVec2 max, bool interactive);
} // namespace ui
