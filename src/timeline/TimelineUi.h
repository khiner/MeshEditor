#pragma once

#include "action/Timeline.h"
#include "animation/AnimationData.h"

struct TimelineIcons;
struct InterfaceTheme;
struct TimelineTheme;

// Supply sorted keyframes for the summary row and enable interactive to emit actions.
// Scrubbing lasts while the marker is pressed.
void RenderTimeline(const TimelineRange &, const TimelinePlayback &, const TimelineView &, state::Registry &, const Animations &, std::span<const double> keyframes, const TimelineIcons &, const InterfaceTheme &, const TimelineTheme &, bool &scrubbing, bool interactive);
void DrawTimelineStyle(state::Registry &);

// Left and Right step a frame, Shift jumps to an endpoint and Ctrl uses the navigation delta.
// Up and Down select adjacent keys and Escape cancels playback.
// Text input and keyboard widget navigation take priority.
std::optional<action::timeline::Action> HandleTimelineShortcuts(const TimelinePlayback &);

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
