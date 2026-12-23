#include "mesh/SelectionIndex.h"

#include "Profile.h"
#include "numeric/VectorMath.h"

void SelectionIndex::Update(uint32_t id, std::span<const uint32_t> table, std::span<const uint32_t> changed, std::span<const MeshElementBlock> membership, std::span<const SelectionAggregate> leaves) {
    if (Trees.size() <= id) Trees.resize(size_t(id) + 1u);
    auto &tree = Trees[id];
    const auto count = TreeNodeCount(uint32_t(table.size())), first = TreeFirstItem(count);
    const bool resized = count != tree.Nodes.Count;
    if (resized) {
        Nodes.Release(tree.Nodes);
        tree.Nodes = Nodes.Allocate(count);
    }
    std::vector<bool> dirty(count, resized);
    if (!resized) {
        const auto at = [](std::span<const uint32_t> blocks, size_t i) { return i < blocks.size() ? blocks[i] : InvalidOffset; };
        for (uint32_t i = 0u; i < std::max(table.size(), tree.Blocks.size()); ++i) {
            if (at(table, i) != at(tree.Blocks, i)) dirty[TreeParent(first + i)] = true;
        }
        for (const auto block : changed) {
            const auto local = block < membership.size() ? membership[block].Local : InvalidOffset;
            if (at(table, local) == block) dirty[TreeParent(first + local)] = true;
        }
    }
    tree.Blocks.assign(table.begin(), table.end());
    // Children follow their parents.
    // Sum in table order to avoid cumulative rounding differences through edits, undo and redo.
    const auto nodes = Nodes.GetMutable(tree.Nodes);
    const auto view = Read(id, leaves);
    for (auto node = count; node-- > 0u;) {
        if (!dirty[node]) continue;
        SelectionAggregate sum{};
        view.ForEachChild(node, [&](uint32_t, uint32_t, const SelectionAggregate &value) {
            sum.PositionSum += value.PositionSum;
            sum.Bounds.Min = Min(sum.Bounds.Min, value.Bounds.Min);
            sum.Bounds.Max = Max(sum.Bounds.Max, value.Bounds.Max);
            sum.Selected += value.Selected;
            sum.Hidden += value.Hidden;
            sum.LiveCount += value.LiveCount;
            sum.Flags |= value.Flags;
        });
        nodes[node] = sum;
        if (node) dirty[TreeParent(node)] = true;
    }
    profile::RecordCounter("SelectionIndexNodes", std::ranges::count(dirty, true));
}

void SelectionIndex::Release(std::span<const uint32_t> meshes) {
    std::vector<Range> nodes;
    for (const auto mesh : meshes) {
        for (auto tree = 3u * mesh; tree < std::min<size_t>(3u * mesh + 3u, Trees.size()); ++tree) nodes.push_back(std::exchange(Trees[tree], {}).Nodes);
    }
    Nodes.Release(std::move(nodes));
}
