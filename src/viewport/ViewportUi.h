#pragma once

#include "state/Entity.h"

namespace ui {
struct PointerInput;
}
struct rect;
rect ViewportImageRect(const state::Registry &, state::Entity viewport);

void Interact(state::Registry &, ui::PointerInput &);
// Accept panel input only in the document's active viewport.
void InteractOverlay(state::Registry &, ui::PointerInput &, state::Entity viewport, bool active);
// Show gesture guides only above the active viewport image.
void DrawOverlay(state::Registry &, ui::PointerInput &, state::Entity viewport, bool active);
