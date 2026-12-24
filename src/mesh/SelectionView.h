#pragma once

#include "mesh/SelectionIndex.h"

struct SelectionView {
    std::span<const uint32_t> Bits; // The mesh's mask words, by handle
    SelectionTree Tree;
    uint32_t SelectionAggregate::*Marked{&SelectionAggregate::Selected};

    uint32_t Count() const { return Tree.Nodes.empty() ? 0u : Tree.Nodes[0].*Marked; }
    bool Contains(uint32_t handle) const { return handle / 32u < Bits.size() && (Bits[handle / 32u] & (1u << (handle % 32u))) != 0u; }
    // Visit marked blocks in ascending order with their exclusive marked counts and return the total.
    uint32_t ForEachBlock(auto &&visit) const {
        uint32_t before = 0u;
        Tree.Visit([&](const SelectionAggregate &totals) { return totals.*Marked != 0u; }, [&](uint32_t block) {
            visit(block, before);
            before += Tree.Leaves[block].*Marked; });
        return before;
    }
    void ForEach(auto &&visit) const {
        ForEachBlock([&](uint32_t block, uint32_t) {
            for (auto w = block * MeshElementBlockWords; w < (block + 1u) * MeshElementBlockWords; ++w) {
                for (auto bits = Bits[w]; bits; bits &= bits - 1u) visit(w * 32u + uint32_t(std::countr_zero(bits)));
            }
        });
    }
};
