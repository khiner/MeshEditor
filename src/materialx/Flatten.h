#pragma once

#include "materialx/Library.h"

namespace mx {
struct FlatNode {
    uint32_t Declaration;
    std::vector<Source> Inputs; // By declaration input index
};

// Inline graph definitions in dependency order with interface inputs indexed by declaration.
// Replace unconnected geometric inputs with property nodes.
struct FlatGraph {
    std::vector<FlatNode> Nodes;
    std::vector<Source> Outputs; // By declaration output index
};

FlatGraph Flatten(const Library &, uint32_t declaration);
} // namespace mx
