#pragma once

#include "state/Entity.h"

#include <string>

// Alt applies active object edits to the viewport selection.
void RenderEntityControls(state::Registry &, state::Entity object);
void DrawObjectMenu(state::Registry &);
void RenderControls(state::Registry &);
void RenderDocumentControls(state::Registry &);
void DrawViewportStyle(state::Registry &);
// Use Scene N from the source index for unnamed scenes.
std::string SceneLabel(const state::Registry &, state::Entity scene);
