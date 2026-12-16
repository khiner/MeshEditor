#pragma once

#include "state/Entity.h"

struct FrameState;
struct rect;
rect ViewportImageRect(const state::Registry &, state::Entity viewport);

void Interact(state::Registry &, FrameState &Frame);
// Accept panel input only in the document's active viewport.
void InteractOverlay(state::Registry &, FrameState &Frame, state::Entity viewport, bool active);
// Show gesture guides only above the active viewport image.
void DrawOverlay(state::Registry &, FrameState &Frame, state::Entity viewport, bool active);
