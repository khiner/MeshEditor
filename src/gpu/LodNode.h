#pragma once

#include "gpu/Types.h"

// Conservative bounds and maximum group error over a subtree.
// Leaves list MeshletCount consecutive handles from Members, or InvalidOffset for an empty list.
// Internal nodes list child handles from ChildOffset.
// Use FirstMeshlet only during construction.
struct LodNode {
    vec3 Center DEFAULT();
    float Radius DEFAULT();
    float Error DEFAULT();
    uint32_t FirstMeshlet DEFAULT();
    uint32_t MeshletCount DEFAULT();
    uint32_t ChildOffset DEFAULT();
    uint32_t ChildCount DEFAULT();
    uint32_t Members DEFAULT(InvalidOffset);
};
