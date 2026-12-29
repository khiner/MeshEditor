#pragma once

#include "action/Emit.h"
#include "graph/BuiltinSubgraphs.h"
#include "graph/InlineSelection.h"
#include "graph/ItemGraph.h"
#include "graph/PlacementEdit.h"
#include "render/Image.h"

#include <filesystem>

namespace mx {
enum class Type : uint8_t;
} // namespace mx

namespace action::nodes {
using numeric::uvec2;

// Graph identifies a mesh, user subgraph, material or the audio graph.
// Material graphs contain ops and one Surface node, and the audio graph contains audio nodes and one Audio Output node.

// Initialize Source with an empty record and subgraph nodes with an empty definition.
// Operation overrides the default.
struct KindNode {
    uint16_t Kind;
    std::optional<uint32_t> Operation{};
};
struct OpNode {
    std::string Node;
};
// Require a user subgraph that excludes the edited graph.
struct UserSubgraphNode {
    state::Entity SubgraphEntity;
};
struct BuiltinSubgraphNode {
    graph::BuiltinSubgraphId SubgraphId;
};
// Keep alternatives separate because a nested variant exceeds the action size limit.
using NodeSpec = std::variant<KindNode, OpNode, UserSubgraphNode, BuiltinSubgraphNode>;
// Add the unlinked node as the sole active selection.
struct AddNode {
    state::Entity Graph;
    NodeSpec Node;
};
// Append a subgraph after the displayed node, capture the drawn selection, display the result and publish its selection.
// Set value ports in order and update the same node in later preview steps.
struct AppendSubgraphNode {
    graph::SubgraphId SubgraphId;
    std::vector<std::array<uint32_t, 4>> Values{};
};
// Require graph::Links compatibility and replace the input link for single inputs.
// Insert or move multi-input links to Index or append by default.
struct Link {
    state::Entity Graph;
    state::Entity FromNode;
    uint16_t FromSocket;
    state::Entity ToNode;
    uint16_t ToSocket;
    uint16_t Index{UINT16_MAX};
};
struct Unlink {
    state::Entity Graph;
    state::Entity ToNode;
    uint16_t ToSocket;
    uint16_t Index{};
};
// Display the occurrence at Path or clear the result for a null Node.
struct SetDisplay {
    state::Entity MeshEntity;
    state::Entity Node{state::Null};
    std::optional<uint16_t> Port;
    std::vector<state::Entity> Path{};
};

// Replace geometry or material nodes with one subgraph node and retain scene or document membership when grouping items.
struct Collapse {
    state::Entity Graph;
    std::vector<state::Entity> Nodes;
};
// Expand subgraph nodes and instances as copies and scene or document subgraphs as their existing items.
// AllLevels recursively expands nested nodes and instances.
struct Expand {
    state::Entity Node;
    bool AllLevels{};
};
// Duplicate the definition for a subgraph node or replace an Instance with its own objects in a new scene subgraph.
struct MakeUnique {
    state::Entity Use;
};
struct DeleteSubgraph {
    state::Entity Subgraph;
};
struct ExposeSocket {
    state::Entity Subgraph;
    state::Entity Node;
    uint16_t Socket;
    std::string Name;
};
// Set an unlinked input override, definition default or promoted scene field according to Owner.
struct SetPortValue {
    state::Entity Owner;
    uint16_t Port;
    std::array<uint32_t, 4> Words;
};
// Override the text of each reader of a string input port.
struct SetPortText {
    state::Entity Node;
    uint16_t Port;
    std::string Text;
};
// Clear node overrides to restore subgraph defaults, readers' own texts or inline selections.
// Clear definition defaults to use the exposed socket's value.
struct ClearPortValue {
    state::Entity Owner;
    uint16_t Port;
};
struct RenamePort {
    state::Entity Subgraph;
    uint16_t Port;
    std::string Name;
};
struct MovePort {
    state::Entity Subgraph;
    uint16_t Port;
    uint16_t TargetPort;
};
struct RemovePort {
    state::Entity Subgraph;
    uint16_t Port;
};
void Apply(state::Registry &, const AppendSubgraphNode &);
void Apply(state::Registry &, const Collapse &);
void Apply(state::Registry &, const Expand &);
void Apply(state::Registry &, const MakeUnique &);
void Apply(state::Registry &, const DeleteSubgraph &);
void Apply(state::Registry &, const ExposeSocket &);
void Apply(state::Registry &, const SetPortValue &);
void Apply(state::Registry &, const SetPortText &);
void Apply(state::Registry &, const ClearPortValue &);
void Apply(state::Registry &, const RenamePort &);
void Apply(state::Registry &, const RemovePort &);
void Apply(state::Registry &, const MovePort &);
bool SubgraphUsed(const state::Registry &, state::Entity subgraph);
bool IsAudio(const NodeSpec &);
// Ops, subgraphs of ops and a new empty subgraph
bool IsOps(const state::Registry &, const NodeSpec &);

// Select the subgraph entity for boundary nodes and preserve the active node if unspecified.
struct SelectItems {
    state::Entity Graph;
    state::Entity Active;
    std::vector<state::Entity> Items;
};
struct ExposePort {
    state::Entity Subgraph;
    graph::PromotedField Field;
    std::unique_ptr<std::string> Name;
};
// A null source clears the reference according to graph::ReferenceAccepts.
struct AssignReference {
    graph::SceneReference Reference;
    state::Entity Source;
};
void Apply(state::Registry &, const ExposePort &);
void Apply(state::Registry &, const AssignReference &);
struct MoveItems {
    state::Entity Graph;
    state::Entity Destination;
    std::vector<state::Entity> Items;
};
// Rename objects, scenes, subgraphs, materials, textures and physics resources.
struct RenameItem {
    state::Entity Item;
    std::string Name;
};
// Delete contained items recursively, reset deleted material slots to defaults and clear references to deleted images.
// Retain documents, bones and referenced definitions and move instanced scene subgraphs into the document.
struct DeleteItems {
    std::vector<state::Entity> Items;
};
void Apply(state::Registry &, const DeleteItems &);
void CollapseItems(state::Registry &, const Collapse &);
void ExpandItems(state::Registry &, const Expand &);
void Apply(state::Registry &, const MoveItems &);
void Apply(state::Registry &, const RenameItem &);
// Output identifies the subgraph's output boundary.
struct NodePosition {
    state::Entity Node;
    uvec2 Position;
    bool Output{};
};
struct MoveNodes {
    state::Entity Graph;
    std::vector<NodePosition> Positions;
};
// Clear manual positions to restore connection-based layout.
struct AutoLayout {
    state::Entity Graph;
};
// Clear one manual position or the output boundary when Output is set.
struct UnplaceNode {
    state::Entity Graph;
    state::Entity Node;
    bool Output{};
};
struct SetBypass {
    state::Entity Node;
    bool Enabled;
};
// Edit the occurrence's inline selection on its input geometry.
// With Port, edit the subgraph node's override on its first geometry input.
struct EditSelection {
    state::Entity Node, Object;
    std::vector<state::Entity> Path{};
    std::optional<uint16_t> Port{};
};
struct FinishSelection {};
// Show the parameter handle at Path or hide it for a null node.
struct SetOperationHandle {
    state::Entity Node{state::Null}, Object{state::Null};
    graph::HandleParameter Parameter{};
    std::vector<state::Entity> Path{};
};
struct SetExtrudeOffset {
    state::Entity Node;
    vec3 Value;
};

struct CacheChange {
    enum class Operation : uint8_t { Link,
                                     Reload,
                                     Freeze,
                                     MakeStatic,
                                     EditPlacement,
                                     ResetPlacement };
    Operation Op{};
    std::string File, Prim;
    graph::PlacementEdit Placement;
};
struct EditCache {
    state::Entity Node;
    std::unique_ptr<CacheChange> Change;
};
void Apply(state::Registry &, const EditCache &);

struct SetInlineSelection {
    state::Entity Node;
    std::unique_ptr<graph::InlineSelection> Selection;
};
// Replace the graph with one displayed Source using the evaluated record.
struct FreezeGraph {
    state::Entity MeshEntity;
};
// Copy distinct nodes in list order with internal links and independent Source records.
// Select all copies and activate the former active node's copy or the last copy.
struct DuplicateNodes {
    state::Entity Graph;
    std::vector<state::Entity> Nodes;
};
// Reconnect removed chains through the sole type-compatible input with matching variation and disconnect ambiguous links.
// Use the first input if the display cannot reconnect and replace a removed active node with the display or last node.
struct DeleteNodes {
    state::Entity Graph;
    std::vector<state::Entity> Nodes;
};

// Insert at Index with both primary geometry sockets unlinked and shift the consumer and descendants right by Shift cells.
struct InsertNode {
    state::Entity Graph;
    state::Entity Node;
    state::Entity ToNode;
    uint16_t ToSocket;
    uint32_t Shift;
    uint16_t Index{};
};

// Store literal components in MaterialX file order.
struct OpLiteral {
    mx::Type Type;
    std::vector<uint32_t> Words;
};
// Use a literal, text or document image for unlinked inputs and null to clear images.
using OpInputValue = std::variant<OpLiteral, std::string, ImageRead>;
struct SetOpInput {
    state::Entity Node;
    std::string Input;
    std::unique_ptr<OpInputValue> Value;
};
// Specify the output type when inputs alone are ambiguous.
struct SetOpOutputType {
    state::Entity Node;
    mx::Type Type;
};
// Preserve links, literals and text on compatible same-name sockets when changing MaterialX nodes.
struct ChangeOp {
    state::Entity Node;
    std::string Op;
};
// Activate the new Surface node and use material values for unlinked inputs.
struct AddMaterialGraph {
    state::Entity Material;
};
// Link a new standard volume node to the material's volume input and add its node graph first if it has none.
struct AddMaterialVolume {
    state::Entity Material;
};
struct AddAudioGraph {};
// Field indexes a file path, string or attribute name field of the node's kind, and the project stores a path's file as an asset.
struct SetTextParameter {
    state::Entity Node;
    uint8_t Field;
    std::variant<std::string, std::filesystem::path> Value;
};
template<auto M> SetTextParameter TextParameterOf(state::Entity node, field::Type<M> value) { return {node, uint8_t(field::IndexOf<M>), std::move(value)}; }
void Apply(state::Registry &, const SetOpInput &);
void Apply(state::Registry &, const SetOpOutputType &);
void Apply(state::Registry &, const ChangeOp &);

// Node is an occurrence path, and Path a project asset.
struct ApplyModelResult {
    std::unique_ptr<std::vector<state::Entity>> Node;
    std::filesystem::path Path;
};
struct FailModelResult {
    std::unique_ptr<std::vector<state::Entity>> Node;
    std::string Result;
};
// At and inside the node's occurrence
struct RetryModelResults {
    std::vector<state::Entity> Node;
};
using Action = std::variant<AddNode, AppendSubgraphNode, Link, Unlink, SetDisplay, SetBypass, EditSelection, FinishSelection, SetOperationHandle, SetExtrudeOffset, MoveNodes, AutoLayout, UnplaceNode, SelectItems, DeleteItems, MoveItems, RenameItem, ExposePort, AssignReference, Collapse, Expand, ExposeSocket, SetPortValue, RenamePort, RemovePort, MovePort, SetInlineSelection, FreezeGraph, DuplicateNodes, DeleteNodes, InsertNode, SetOpInput, SetOpOutputType, ChangeOp, MakeUnique, DeleteSubgraph, ClearPortValue, AddMaterialGraph, AddMaterialVolume, EditCache, ApplyModelResult, FailModelResult, RetryModelResults, AddAudioGraph, SetTextParameter, SetPortText>;

void Apply(state::Registry &, const Action &);

// The mesh's selected elements, as graph::SetMeshSelection restores them. The default domain is the one that the mesh was last selected in.
graph::InlineSelection MeshSelection(const state::Registry &, state::Entity mesh_entity, std::optional<Element> domain = {});
void CaptureActiveSelection(state::Registry &, state::Entity mesh_entity);
// Copy `from` with fresh node entities and the cloned record `drawn`.
state::Entity CopyGraph(state::Registry &, state::Entity from, uint32_t drawn);
// Append after the displayed result, capture applicable selection and publish the displayed output's selection.
// Return the new entity or null on failure.
state::Entity AppendNode(state::Registry &, state::Entity mesh_entity, uint16_t kind);
// Return the graph AppendNode adds to.
state::Entity DisplayedGraph(state::Registry &, state::Entity mesh_entity);
// Return the displayed node only if this preview stage appended it with the specified kind.
state::Entity StagedResultNode(const state::Registry &, state::Entity mesh_entity, uint16_t kind);
// Visit displayed nodes with a selection in the current edit domain.
void ForEachResultNode(const state::Registry &, const std::function<void(state::Entity node)> &);
} // namespace action::nodes
namespace action {
void Append(Destination, nodes::Action);
}
