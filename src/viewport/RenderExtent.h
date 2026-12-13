#pragma once

#include "numeric/uvec2.h"
#include "state/Entity.h"

using numeric::uvec2;

uvec2 RenderExtentPx(const state::Registry &, state::Entity viewport);
// Return 1 for an empty extent.
float AspectRatio(uvec2);
