#pragma once

#include "action/Timeline.h"
#include "animation/AnimationData.h"

#include <optional>
#include <span>

struct TimelineIcons;
struct InterfaceTheme;
struct TimelineTheme;

// Supply sorted keyframes for the summary row and enable interactive to emit actions.
// Scrubbing lasts while the marker is pressed.
void RenderTimeline(const TimelineRange &, const TimelinePlayback &, const TimelineView &, state::Registry &, const Animations &, std::span<const float> keyframes, const TimelineIcons &, const InterfaceTheme &, const TimelineTheme &, bool &scrubbing, bool interactive);
void DrawTimelineStyle(state::Registry &);

// Left and Right step a frame, Shift jumps to an endpoint and Ctrl uses the navigation delta.
// Up and Down select adjacent keys and Escape cancels playback.
// Text input and keyboard widget navigation take priority.
std::optional<action::timeline::Action> HandleTimelineShortcuts(const TimelinePlayback &);
