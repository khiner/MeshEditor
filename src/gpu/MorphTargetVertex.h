#pragma once

#include "gpu/SlotOffset.h"

struct MorphTargetVertex {
    vec3 PositionDelta DEFAULT();
    vec3 NormalDelta DEFAULT();
};

struct ShapeDestination {
    SlotOffset Morph DEFAULT();
    uint32_t Layer DEFAULT(), Count DEFAULT();
};
