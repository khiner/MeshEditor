#pragma once

#include "Range.h"
#include "animation/AnimationSchema.h"

// One float per target in the shared morph weight buffer.
struct MorphWeightRange {
    Range Weights;
};
