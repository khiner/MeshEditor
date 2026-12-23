#pragma once

#include "gpu/Types.h"

// Summarizes 64 consecutive meshlet handles or 64 nodes of a mesh's traversal tree.
struct LodNode {
    // Encloses every meshlet below and the group each one simplifies into.
    vec3 Center DEFAULT();
    float Radius DEFAULT();
    // The largest error of those groups, infinite above a meshlet without a group.
    float Error DEFAULT();
    uint32_t Finest DEFAULT(); // Nonzero above original geometry
    uvec2 Live DEFAULT(); // One bit per child that holds a meshlet
};
