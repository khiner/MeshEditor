#pragma once

#include "gpu/Types.h"

// Store conservative bounds in mesh space.
// Contained member spheres and monotonic error produce a crack-free projected-error cut.
struct ClusterGroup {
    vec3 Center DEFAULT();
    float Radius DEFAULT();
    float Error DEFAULT();
};
