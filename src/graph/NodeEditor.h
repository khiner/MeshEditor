#pragma once

#include "Panel.h"
#include "action/Nodes.h"

namespace state {
struct Registry;
} // namespace state

namespace graph {
struct SceneReference;
struct SubgraphRef;
struct SubgraphPort;
struct NodeTarget {
    state::Entity Graph{state::Null}, Object{state::Null};
    bool Nested{};
};
NodeTarget ChildGraph(const state::Registry &, state::Entity item);
state::Entity EditorGraph(const state::Registry &, const NodesPanel &);
// Follow `path` from the root graph to the innermost page.
void EnterGraph(NodesPanel &, state::Entity graph, state::Entity object = state::Null, std::vector<state::Entity> path = {});
// Follow the active node and switch geometry pages when the active object changes.
void FollowActiveNode(const state::Registry &, NodesPanel &);
void DrawGraphNavigation(const state::Registry &, NodesPanel &);
std::string UsesText(uint32_t uses);
// Retain displayed textures through UI frame completion.
void HoldShownImage(const state::Registry &, NodesPanel::ShownImage &, std::vector<std::shared_ptr<const void>> hold);
// Show the material or the output at `path` and report unavailable previews.
void DrawSequence(const state::Registry &, state::Entity, bool interactive, state::Entity owner, uint16_t socket);
void DrawUdim(const state::Registry &, state::Entity, bool interactive);
void DrawSurfaceInputs(state::Registry &, state::Entity material);
void DrawMaterialPreview(state::Registry &, state::Entity material, std::span<const state::Entity> path);
// Refresh subgraph usage counts on graph revision changes.
const UseCounts &UsesOf(const state::Registry &, NodesPanel &);
void DrawPromotedField(const state::Registry &, const SubgraphPort &, state::Entity entity, bool interactive, state::Entity instance = state::Null);
// Show built-in subgraph ports read-only.
void DrawSubgraphInterface(state::Registry &, SubgraphRef, bool interactive);
void Reveal(const state::Registry &, state::Entity target);
void DrawNodesPanel(state::Registry &, NodesPanel &, bool interactive);
// Report node boxes, lanes and wires from the last drawn page in cells relative to the canvas origin.
struct CanvasGeometry {
    struct Rect {
        numeric::vec2 Min, Max;
    };
    // Store the start followed by two controls and one endpoint per cubic.
    struct Wire {
        uint32_t From, To;
        std::vector<numeric::vec2> Path;
    };
    std::vector<Rect> Nodes, Lanes;
    std::vector<Wire> Wires;
};
CanvasGeometry DrawnGeometry(const state::Registry &, const NodesPanel &);
std::string NodeTitle(const state::Registry &, state::Entity node);
struct SocketTitle {
    uint16_t Id;
    std::string Label;
};
// Return empty for entities without sockets or ports.
std::vector<SocketTitle> SocketTitles(const state::Registry &, state::Entity node);
// Compute Make Links connections for the last drawn selection, replacing inputs only with `replace`.
std::vector<action::nodes::Link> MakeLinksOf(const state::Registry &, const NodesPanel &, bool replace);
// Return the geometry page's mesh entity or null for other pages.
state::Entity DrawNodeParameters(state::Registry &, NodesPanel &, bool interactive);
// Show the active geometry node only when it draws the page's mesh.
void DrawReferenceCombo(const state::Registry &, SceneReference, const char *label, state::Entity current);
void DrawInstance(state::Registry &, state::Entity);
void DrawPropertiesPanel(state::Registry &, NodesPanel &, Panel &, bool interactive);
void DrawNodeStyle(state::Registry &);
} // namespace graph
