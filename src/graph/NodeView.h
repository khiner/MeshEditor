#pragma once

#include "graph/Graph.h"

struct NodesPanel;

namespace graph {
inline constexpr auto KindTitles{[]<typename... Ks>(TypeList<Ks...>) { return std::array{field::TypeLabel<Ks>.c_str()...}; }(NodeKinds{})};

// KindCount denotes a scene node.
struct EditorNode {
    state::Entity Item;
    std::string Title;
    const char *Type{};
    uint16_t Kind{KindCount};
    bool operator==(const EditorNode &) const = default;
};
// Order sockets by direction with inputs first and retain authored links by input slot.
struct NodeView {
    state::Entity Graph;
    const state::Registry *Authored{}; // Null on scene pages
    std::vector<EditorNode> Nodes;
    std::vector<uint32_t> ByItem; // Node indices by item, then index
    std::vector<uint32_t> InputFirst, SocketFirst; // Input and socket offsets with terminal totals
    std::vector<Socket> Sockets;
    std::vector<uint16_t> SocketIds; // Socket or port ID on geometry pages
    std::vector<std::string> Labels;
    std::vector<DataTypes> ShownTypes; // Resolved types for ops
    std::vector<std::optional<uint32_t>> Declarations;
    std::vector<PortBinding> Bindings; // Scene reference per socket
    std::vector<NodeLink> Wires; // By input slot
    uint32_t DisplayNode{NoNode};
    bool operator==(const NodeView &) const = default;
};
inline const state::Registry &AuthoredOf(const state::Registry &r, const NodeView &view) { return view.Authored ? *view.Authored : r; }
inline std::span<const Socket> NodeSockets(const NodeView &view, uint32_t node) { return std::span{view.Sockets}.subspan(view.SocketFirst[node], view.SocketFirst[node + 1] - view.SocketFirst[node]); }
// Append one slot per extra multi-input link.
inline uint16_t SlotsOf(const NodeView &view, uint32_t node) { return uint16_t(view.InputFirst[node + 1] - view.InputFirst[node]); }
inline uint16_t InputsOf(const NodeView &view, uint32_t node) {
    const auto kind = view.Nodes[node].Kind;
    return kind < KindCount && MultiInput[kind] != NoSocket ? InputCount[kind] : SlotsOf(view, node);
}
inline uint16_t SlotSocket(const NodeView &view, uint32_t node, uint16_t slot) { return slot < InputsOf(view, node) ? slot : MultiInput[view.Nodes[node].Kind]; }
inline uint16_t SlotIndex(const NodeView &view, uint32_t node, uint16_t slot) { return slot < InputsOf(view, node) ? 0u : uint16_t(slot - InputsOf(view, node) + 1u); }
inline uint16_t SlotOf(const NodeView &view, uint32_t node, uint16_t socket, uint16_t index) { return index == 0u ? socket : uint16_t(InputsOf(view, node) + index - 1u); }
inline uint16_t LinksInto(const NodeView &view, uint32_t node, uint16_t socket) {
    if (view.Wires[view.InputFirst[node] + socket].FromNode == NoNode) return 0u;
    return NodeSockets(view, node)[socket].Multi ? uint16_t(1u + SlotsOf(view, node) - InputsOf(view, node)) : 1u;
}
inline bool InTray(const NodeView &view, uint32_t node, uint16_t socket) { return view.Nodes[node].Kind < KindCount && InTray(view.Nodes[node].Kind, socket); }
inline uint16_t SocketId(const NodeView &view, uint32_t node, uint16_t socket) { return view.SocketIds[view.SocketFirst[node] + socket]; }
inline const PortBinding &BindingOf(const NodeView &view, uint32_t node, uint16_t socket) { return view.Bindings[view.SocketFirst[node] + socket]; }
// Return the first boundary for a subgraph represented twice.
inline uint32_t NodeOf(const NodeView &view, state::Entity item) {
    const auto at = std::ranges::lower_bound(view.ByItem, item, {}, [&](uint32_t n) { return view.Nodes[n].Item; });
    return at != view.ByItem.end() && view.Nodes[*at].Item == item ? *at : NoNode;
}
inline bool OutputBoundary(const NodeView &view, uint32_t node) { return view.Authored && view.Nodes[node].Item == view.Graph && SlotsOf(view, node) > 0u; }
// Represent subgraph inputs as outputs on the first boundary and outputs as inputs on the last.
// Mark the node containing `shown` and omit titles, labels and resolved types.
NodeView ProjectGraph(const state::Registry &, state::Entity graph, std::span<const state::Entity> shown);
// Require compatible unlinked main sockets and an acyclic result.
inline bool Inserts(const NodeView &view, uint32_t node, uint32_t to_node, uint16_t to_slot) {
    const auto link = view.Wires[view.InputFirst[to_node] + to_slot];
    const auto kind = view.Nodes[node].Kind;
    const auto input = MainSocket(kind, SocketDirection::In), output = MainSocket(kind, SocketDirection::Out);
    if (link.FromNode == NoNode || link.FromNode == node || to_node == node || !input || !output) return false;
    if (view.Wires[view.InputFirst[node] + *input].FromNode != NoNode || std::ranges::contains(view.Wires, NodeLink{node, *output})) return false;
    if (!Links(NodeSockets(view, node)[*output], NodeSockets(view, to_node)[SlotSocket(view, to_node, to_slot)]) || !Links(NodeSockets(view, link.FromNode)[link.FromSocket], NodeSockets(view, node)[*input])) return false;
    const auto all = [](uint32_t) { return true; };
    return !Upstream(view.InputFirst, std::span{view.Wires}, node, all)[to_node] && !Upstream(view.InputFirst, std::span{view.Wires}, link.FromNode, all)[node];
}
// Count both subgraph nodes and scene instances.
struct UseCounts {
    std::vector<std::pair<state::Entity, uint32_t>> User; // By user subgraph
    std::array<uint32_t, BuiltinSubgraphCount> ByBuiltinSubgraph{}; // By BuiltinSubgraphId
    std::vector<state::Entity> Used; // Sorted referenced user subgraphs
};
UseCounts CountSubgraphUses(const state::Registry &);
uint32_t UseCount(const UseCounts &, SubgraphId);
// Block deletion while any node uses the subgraph.
bool SubgraphUsed(const UseCounts &, state::Entity subgraph);
NodeView ProjectItemGraph(const state::Registry &, state::Entity graph);
const char *ItemLabel(const state::Registry &, state::Entity);
void DrawSceneAddMenu(const state::Registry &, state::Entity graph);
void DrawSceneNodeMenu(const state::Registry &, NodesPanel &, state::Entity);
void DrawReferenceMenu(const state::Registry &, SceneReference);
} // namespace graph
