#pragma once

#include "numeric/uvec2.h"
#include "state/Entity.h"

using numeric::uvec2;

struct OutputFrame;
uvec2 RenderExtentPx(const state::Registry &, state::Entity viewport);
uvec2 RenderExtentPx(const state::Registry &, state::Entity viewport, const OutputFrame &);
// Return 1 for an empty extent.
float AspectRatio(uvec2);
