#pragma once

#include "graph/GraphSchema.h"
#include "numeric/uvec2.h"
#include "state/DirtySet.h"
#include <algorithm>
#include <optional>
#include <span>

namespace state {
struct Registry;
}

namespace graph {
struct SocketLink {
    state::Entity FromNode{state::Null};
    uint16_t FromSocket{};
    bool operator==(const SocketLink &) const = default;
};
enum class HandleParameter : uint8_t { Transform,
                                       ExtrudeOffset,
                                       ExtrudeScale,
                                       BevelWidth,
                                       InsetThickness,
                                       InsetDepth };
// Use each item's entity as its node identity.

// Sort geometry selections on the mesh and use entity tags for scene and document selections.
struct GraphActive {
    state::Entity Item{state::Null};
    std::vector<state::Entity> Selection;
    bool Contains(state::Entity node) const { return std::ranges::binary_search(Selection, node); }
};
// Output distinguishes the two boundary cells of one subgraph.
struct GraphCell {
    state::Entity Item;
    numeric::uvec2 Position;
    bool Output{};
};
// Sort user placements by item, input boundary first.
// Lay out remaining items by connection.
struct GraphLayout {
    std::vector<GraphCell> Cells;
};
struct PromotedField {
    state::Entity Entity{state::Null};
    state::TypeKey Component{};
    uint16_t Offset{};
    auto operator<=>(const PromotedField &) const = default;
};
enum class ReferenceKind : uint8_t {
    Parent,
    Geometry,
    Skin,
    Constraint,
    ColliderMesh,
    PhysicsMaterial,
    CollisionFilter,
    JointBody,
    JointDescription,
    TriggerFilter,
    TriggerMember,
    Material,
    Image,
    InstanceSubgraph,
    FilterSystem,
    FilterCollideSystem,
    ExcludedNode
};
struct SceneReference {
    state::Entity Owner{state::Null};
    ReferenceKind Kind{};
    uint32_t Index{};
    auto operator<=>(const SceneReference &) const = default;
};
using PortBinding = std::variant<SocketLink, PromotedField, SceneReference, state::Entity>;
// All drawing objects, sorted by geometry then object.
using GeometryDrawers = std::vector<std::pair<state::Entity, state::Entity>>;
const GeometryDrawers &DrawersOf(const state::Registry &);
std::span<const GeometryDrawers::value_type> GeometryUsers(const state::Registry &, state::Entity object);
// Geometry references resolve to the first other object drawing the same geometry.
// List references include an extra slot for appending.
state::Entity ReferenceValue(const state::Registry &, SceneReference);
std::string ReferenceLabel(const state::Registry &, SceneReference);
// Clearing geometry makes a private copy and clearing collider geometry restores the object's geometry.
// Clearing a material slot restores the default, clearing an instance makes it unique and clearing a list entry removes it.
// Other cleared references become empty.
bool ReferenceAccepts(const state::Registry &, SceneReference, state::Entity);
std::vector<state::Entity> ReferenceCandidates(const state::Registry &, SceneReference);
std::vector<SceneReference> ReferencesTo(const state::Registry &, state::Entity);
std::string ItemName(const state::Registry &, state::Entity);

struct ItemReference {
    ReferenceKind Kind{};
    uint32_t Index{};
    state::Entity Value{state::Null};
    bool operator==(const ItemReference &) const = default;
};
// Derive object references from components and share the geometry's material slots across its objects.
struct ItemNode {
    std::string Title;
    std::vector<ItemReference> References;
    bool operator==(const ItemNode &) const = default;
};
// List entity references before geometry materials or material textures.
void ShownReferences(const state::Registry &, state::Entity, const GeometryDrawers &, std::vector<ItemReference> &shown);
// Check that only eligible entities have nodes and that each node matches its components.
bool NodesSettled(const state::Registry &);
// Track changed nodes, page membership, placed cells and removed value fields separately.
// Advance Revision for changes to nodes, names, operations, page contents or material buffers.
// Track cell placement and geometry or user subgraph revisions independently.
struct GraphChanges {
    state::DirtySet Nodes, Pages, Cells, Fields;
    uint64_t Revision{}, CellsRevision{}, GraphRevision{};
    std::optional<GeometryDrawers> Drawers;
};
// Update derived nodes and remove obsolete cells, subgraph items and value ports.
void SettleItemGraphs(state::Registry &, bool restoring);
// Remove value ports whose items left their scene subgraph.
void DropUnreachablePorts(state::Registry &, state::Entity root);
// Persist sorted items and subgraphs independently of scene membership and transform parents.
// Reparent deleted scene subgraphs to the document while instances still use them.
struct SubgraphItems {
    state::Entity ParentEntity{state::Null};
    std::vector<state::Entity> Items;
};
state::Entity GraphRoot(const state::Registry &, state::Entity graph);
std::vector<state::Entity> GraphItems(const state::Registry &, state::Entity graph);
// Include geometry nodes and the subgraph's own boundary.
bool ShowsItem(const state::Registry &, state::Entity graph, state::Entity);
// The page that displays the item, following scene subgraphs from their root.
state::Entity ItemGraph(const state::Registry &, state::Entity target);
// The immediate child representing an item, or the item itself if it is outside this graph.
state::Entity GraphRepresentative(const state::Registry &, state::Entity graph, state::Entity item);
std::optional<numeric::uvec2> GraphPosition(const state::Registry &, state::Entity graph, state::Entity, bool output = false);
void SetGraphPosition(state::Registry &, state::Entity graph, state::Entity, numeric::uvec2, bool output = false);
void ClearGraphPosition(state::Registry &, state::Entity graph, state::Entity, bool output = false);
void PlaceInGraph(state::Registry &, state::Entity graph, state::Entity object);
// Create a subgraph with a unique name derived from the prefix.
state::Entity CreateSubgraphOfItems(state::Registry &, state::Entity graph, std::vector<state::Entity> items, SubgraphInterface, std::string_view name);
// Preserve items when deleting subgraphs.
void RemoveSubgraphs(state::Registry &, state::Entity root);
} // namespace graph
