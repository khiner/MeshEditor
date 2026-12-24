#pragma once

#include "gpu/SelectionAggregate.h"
#include "gpu/WideTree.h"
#include "metal/BufferArena.h"

// Totals over one mesh's blocks of a domain, in block order.
struct SelectionTree {
    std::span<const SelectionAggregate> Nodes, Leaves; // One leaf per block

    // Pass each child's index, block and totals. Nodes have no block.
    void ForEachChild(uint32_t node, auto &&visit) const {
        const auto first = TreeFirstItem(uint32_t(Nodes.size()));
        for (auto child = TreeFirstChild(node); child < TreeFirstChild(node + 1u); ++child) {
            if (child < Nodes.size()) visit(child, InvalidOffset, Nodes[child]);
            else if (child >= first && child - first < Leaves.size()) visit(child, child - first, Leaves[child - first]);
        }
    }
    // Visit blocks whose own totals and every ancestor's pass `enter` and return the number of nodes read.
    uint32_t Visit(auto &&enter, auto &&visit) const {
        uint32_t read = 0u;
        const auto walk = [&](auto &&self, uint32_t node) -> void {
            ++read;
            ForEachChild(node, [&](uint32_t child, uint32_t block, const SelectionAggregate &totals) {
                if (!enter(totals)) return;
                if (block == InvalidOffset) self(self, child);
                else visit(block);
            });
        };
        if (!Nodes.empty()) walk(walk, 0u);
        return read;
    }
};

// Hold one tree per mesh and selectable domain, indexed by 3 × mesh + domain.
struct SelectionIndex {
    explicit SelectionIndex(mtl::BufferContext &ctx) : Nodes{ctx} {}
    // Read the tree over the mesh's leaves at its last update.
    SelectionTree Read(uint32_t tree, std::span<const SelectionAggregate> leaves = {}) const {
        if (tree >= Trees.size()) return {};
        return {Nodes.Get(Trees[tree].Nodes), leaves.first(std::min<size_t>(leaves.size(), Trees[tree].Leaves))};
    }
    const SelectionAggregate &Get(uint32_t tree) const {
        static const SelectionAggregate empty{};
        const auto nodes = Read(tree).Nodes;
        return nodes.empty() ? empty : nodes[0];
    }
    uint32_t LeafCount(uint32_t tree) const { return tree < Trees.size() ? Trees[tree].Leaves : 0u; }
    SlotOffset Ref(uint32_t tree) const { return Read(tree).Nodes.empty() ? SlotOffset{} : SlotOffset{Nodes.Buffer.Slot, Trees[tree].Nodes.Offset}; }
    // Match the leaf count and recompute the ancestors of added, removed and `changed` blocks.
    void Update(uint32_t tree, std::span<const uint32_t> changed, std::span<const SelectionAggregate> leaves);
    void Release(std::span<const uint32_t> meshes);
    void Reset() {
        Nodes.Reset();
        Trees.clear();
    }

    struct Tree {
        Range Nodes;
        uint32_t Leaves; // The leaf count at the last update
    };
    BufferArena<SelectionAggregate> Nodes;
    std::vector<Tree> Trees;
};
