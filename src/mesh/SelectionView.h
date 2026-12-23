#pragma once

#include "mesh/SelectionIndex.h"

struct SelectionView {
    std::span<const uint32_t> Bits; // The domain's mask words, by arena address
    std::span<const MeshElementBlock> Membership;
    std::span<const uint32_t> Table;
    SelectionTree Tree;
    uint32_t SelectionAggregate::*Marked{&SelectionAggregate::Selected};

    uint32_t Count() const { return Tree.Nodes.empty() ? 0u : Tree.Nodes[0].*Marked; }
    bool Contains(uint32_t handle) const {
        if (handle / MeshElementBlockSize >= Table.size() || Table[handle / MeshElementBlockSize] == InvalidOffset) return false;
        const auto address = Resolve<MeshElementBlockSize>(Table, ElementHandle{handle}).Value();
        return address / 32u < Bits.size() && (Bits[address / 32u] & (1u << (address % 32u))) != 0u;
    }
    // Visit marked blocks in local order with their exclusive marked counts and return the total.
    uint32_t ForEachBlock(auto &&visit) const {
        uint32_t before = 0u;
        Tree.Visit([&](const SelectionAggregate &totals) { return totals.*Marked != 0u; }, [&](uint32_t block) {
            visit(block, before);
            before += Tree.Leaves[block].*Marked; });
        return before;
    }
    void ForEach(auto &&visit) const {
        ForEachBlock([&](uint32_t block, uint32_t) {
            const auto base = Membership[block].Local * MeshElementBlockSize;
            for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) {
                for (auto bits = Bits[block * MeshElementBlockWords + w]; bits; bits &= bits - 1u) {
                    visit(base + w * 32u + uint32_t(std::countr_zero(bits)));
                }
            }
        });
    }
};
