#pragma once

#include "gpu/Types.h"

// A tree in heap order whose node n has children 64n + 1 through 64n + 64.
// Its items follow the last level of nodes and are that level's children.
GPU_CONSTANT uint32_t TreeWidth = 64u;

inline uint32_t TreeFirstChild(uint32_t node) { return node * TreeWidth + 1u; }
inline uint32_t TreeParent(uint32_t child) { return (child - 1u) / TreeWidth; }
// Return the position of item zero in a tree of `nodes` nodes.
inline uint32_t TreeFirstItem(uint32_t nodes) {
    uint32_t first = 1u;
    while (first < nodes) first = TreeFirstChild(first);
    return first;
}
// Return the number of nodes above `items` items.
inline uint32_t TreeNodeCount(uint32_t items) {
    uint32_t first = 1u;
    while (TreeFirstChild(first) - first < items) first = TreeFirstChild(first);
    return items != 0u ? TreeParent(first + items - 1u) + 1u : 0u;
}
// Return the number of levels of nodes.
inline uint32_t TreeDepth(uint32_t nodes) {
    uint32_t depth = 1u;
    for (uint32_t first = 1u; first < nodes; first = TreeFirstChild(first)) ++depth;
    return depth;
}
