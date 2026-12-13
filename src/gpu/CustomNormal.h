#pragma once

#include "gpu/Types.h"

// Polar/azimuth angles in a canonical polygon-corner frame.
// Negative polar is absent.
// Zero polar remains valid with the +Z fallback for a zero derived normal.
struct CustomNormal {
    vec2 Offset DEFAULT(vec2{-1.f, 0.f});
};
