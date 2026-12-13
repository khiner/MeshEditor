#pragma once
#include <optional>
#include <span>

#include "Range.h"
#include "gpu/Transform.h"
#include "graph/GraphSchema.h"
#include "graph/NumericValue.h"
#include "object/ObjectCreateInfo.h"
#include "scene/Entity.h"
#include "state/DirtySet.h"
#include "state/Registry.h"

// The use of a scene subgraph. Persistent, always on an object of type Empty.
// The object places the subgraph's objects at its transform, each as a Derived entity of the object's block.
// A placed entity shows each value of its source that it does not store.
// It stores each value whose references map to other entities of the same placement, the values the port values set, and the state the systems derive for it.
// It shares what its source refers to: the geometry it draws, its materials and its armature.
struct Instance {
    state::Entity SubgraphEntity{state::Null};
    std::vector<graph::PortValue> PortValues; // Its own value of each port that has one, sorted by port id
};

// One node of what a document object places: an object of a scene subgraph or a part of one, at any depth of the subgraphs its objects' Instances and graphs place, or a placement of an object's graph.
// A node with a mesh draws it in an instance slot of each of its entities, and a node without one only places the nodes below it.
struct PlacedNode {
    state::Entity Source; // The object or part, or the object whose graph's placement the node is
    state::Entity MeshEntity{state::Null}; // The mesh the node draws, or null
    uint32_t Parent{InvalidOffset}; // The node it composes under, or InvalidOffset for the frame of the placement it belongs to or for a part with no parent
    uint32_t At{InvalidOffset}; // The index of the source's graph placement the node is, OwnPlacement for an object's own placement, or InvalidOffset for the source itself
    uint32_t Placer{InvalidOffset}; // The node whose Instance or placement places the node's subgraph, or InvalidOffset for the subgraph the nodes start from
    bool operator==(const PlacedNode &) const = default;
};
// The At of the node of an object's own graph placement, whose index is the placement of the entity.
inline constexpr uint32_t OwnPlacement = InvalidOffset - 1u;
// Whether the node's entities compose under the block's object: it has no parent node, and it is a placement or an object.
inline bool UnderObject(const state::Registry &r, const PlacedNode &node) { return node.Parent == InvalidOffset && (node.At != InvalidOffset || r.all_of<ObjectKind>(node.Source)); }
// Derived on a document object that places entities: the first slot of its block, and the block's nodes, whose Parent and Placer index these nodes.
// The block holds the entity of node `k` at placement `p` at offset `k * Count + p`, so each node's entities are one run.
// A node's children are the nodes whose Parent it is, and a placement's roots are its entities of the nodes UnderObject gives.
struct PlacedEntities {
    uint32_t First;
    std::vector<PlacedNode> Nodes;
    std::vector<uint32_t> FirstChild{}, NextSibling{}; // Each node's first child and next sibling among its parent's children, or InvalidOffset
};
// Calls `fn` with each root of the object's block, by placement and then by node.
void ForEachPlacedRoot(const state::Registry &r, state::Entity object, auto &&fn) {
    const auto *placed = r.try_get<const PlacedEntities>(object);
    if (!placed) return;
    const auto &block = r.BlockAt(placed->First);
    for (uint32_t p = 0; p < block.Count; ++p) {
        for (uint32_t k = 0; k < placed->Nodes.size(); ++k) {
            if (UnderObject(r, placed->Nodes[k])) fn(r.BlockEntity(block, k, p));
        }
    }
}

// The changes publication reads, which it empties.
// Structure holds the entities whose parent, kind, geometry or references changed, and the objects whose Instance changed.
// Subgraphs holds the subgraphs whose items or interface changed.
// Ported holds the entities whose value of a type that a port value sets changed.
// Placements holds the meshes whose graphs' placements changed.
struct InstanceChanges {
    state::DirtySet Structure, Subgraphs, Ported, Placements;
    std::vector<state::TypeId> PortedTypes; // The types Ported tracks, sorted
    std::vector<state::Entity> Made; // The objects whose publication made a block since their slots last allocated, sorted
    bool Uses{}; // Whether an Instance or an Instance on Points node changed since the last collection of unplaced subgraphs
};
void Reset(InstanceChanges &, state::Registry &);
void RegisterInstances(state::Registry &);
// Brings the block of each object that a change reached up to date, or of each placing object with `all`, and destroys each block whose object no longer places it.
void PublishSubgraphInstances(state::Registry &, bool all);
// Destroys the blocks the objects hold.
void DestroyBlocksOf(state::Registry &, std::span<const state::Entity> objects);
// Destroys each unplaced subgraph that no Instance and no Instance on Points node uses, with its items.
void CollectUnplacedSubgraphs(state::Registry &);

// The objects the scene subgraph holds, through its nested subgraphs, sorted.
std::vector<state::Entity> SubgraphObjects(const state::Registry &, state::Entity subgraph);
// The objects of the scene subgraph with their parts, sorted.
// An object's parts are its descendants that are no items of a scene's graph, and its armature's joints.
std::vector<state::Entity> SubgraphClosure(const state::Registry &, state::Entity subgraph);
// The objects with their parts, sorted.
std::vector<state::Entity> ObjectsWithParts(const state::Registry &, std::vector<state::Entity> objects);
// The object with its descendants and their parts, sorted.
std::vector<state::Entity> ObjectClosure(const state::Registry &, state::Entity object);
// The subgraph that holds the item, or null for an item of a scene's or the document's own graph.
state::Entity SubgraphHolding(const state::Registry &, state::Entity item);
// The scene subgraphs the object uses: an Instance's subgraph, and the subgraph of each Instance on Points node of the geometry it draws.
std::vector<state::Entity> UsedSubgraphs(const state::Registry &, state::Entity object);
// Whether an item of the holder that uses the subgraph would place itself.
// It would where the subgraph, through the subgraphs its items use at any depth, is the holder or a subgraph the holder is inside.
bool UseRecurses(const state::Registry &, state::Entity used, state::Entity holder);
// Whether a use of the subgraph places the object, at any depth of the subgraphs its objects use.
bool SubgraphPlaces(const state::Registry &, state::Entity subgraph, state::Entity object);
// Whether an Instance or an Instance on Points node uses the scene subgraph.
bool SubgraphInstanced(const state::Registry &, state::Entity subgraph);
// Whether the entity is a subgraph of a scene's graph, or one the document keeps for its Instances.
bool IsSceneSubgraph(const state::Registry &, state::Entity);

// The Instance's own value of the port, or null.
const graph::NumericValue *PortValueOf(const Instance &, uint16_t port_id);
// Sets the own value of the port on the object's Instance.
void SetInstancePortValue(state::Registry &, state::Entity object, uint16_t port_id, graph::NumericValue);
// Where a placed entity is: the object whose block holds it, its placement and its node in the object's PlacedEntities.
struct PlacedAt {
    state::Entity Owner;
    uint32_t Placement, Node;
    const PlacedEntities *Placed;
};
// Where the entity is placed, or nullopt for an entity no block holds.
std::optional<PlacedAt> PlacedAtOf(const state::Registry &, state::Entity);
// The source a placed entity shows, or the entity itself.
state::Entity PlacedSource(const state::Registry &, state::Entity);
// The entity of the object's block that stands for the source in the scope of the node `placer` at the placement, or the source itself where the block has none.
state::Entity PlacedFor(const state::Registry &, state::Entity object, state::Entity source, uint32_t placement = 0, uint32_t placer = InvalidOffset);
// Whether the parent is the child, is below it, or is at or below an object whose Instance places the child.
bool ParentCycle(const state::Registry &, state::Entity child, state::Entity parent);

// Adds an Empty with an Instance of the scene subgraph and the port values, and returns it.
state::Entity AddInstance(state::Registry &, state::Entity subgraph, const ObjectCreateInfo &, std::vector<graph::PortValue> = {});
// Makes objects of the object's own from the sources its Instance places, with its port values set, as the items of a new subgraph of the object's scene.
// It removes the Instance and returns the subgraph.
// Each new object takes its own copy of the resources it shared with its source.
// The new object for an object with an Instance has an Instance of the same subgraph with the same port values.
// It reports a failure and returns null for an object that has no Instance or is not placed in a scene.
state::Entity MakeInstanceUnique(state::Registry &, state::Entity object);
// A duplicate of each group's objects with their parts, as independent objects, in each group's order.
// A group's first object is its root, whose duplicate stands at the root's world transform, and each other object is below an object of the group, whose duplicate its own hangs below.
// A linked duplicate draws its source's geometry and poses its source's armature, and any other duplicate has its own.
std::vector<std::vector<state::Entity>> DuplicateObjects(state::Registry &, std::span<const std::vector<state::Entity>> groups, bool linked);
// Moves a scene subgraph to the document: its items leave their scenes and stay for the objects that place them.
void UnplaceSubgraph(state::Registry &, state::Entity subgraph);
// Whether each object's block holds exactly the nodes of what it places, at each of its placements, with the sources as bases.
// Each placed entity also stores each value with references as its source's value mapped to the entities of its placement, stores each value a port value sets with the port's value, and shows each other value of its source.
bool BlocksSettled(const state::Registry &);

// The placements of the graph of the object's geometry, or null.
const graph::GraphPlacements *PlacementsOf(const state::Registry &, state::Entity object);
// The document objects that draw one of the sorted meshes, in index order.
std::vector<state::Entity> ObjectsDrawing(const state::Registry &, std::span<const state::Entity> meshes);
// The nodes the scene subgraph places.
std::vector<PlacedNode> DeriveSubgraphNodes(const state::Registry &, state::Entity subgraph);
// The object an entity's selection follows, and the placement of that object it belongs to or InvalidOffset for the object itself.
// A placed entity follows the object whose block holds it, at its placement where that object's graph places it, and any other entity follows itself.
std::pair<state::Entity, uint32_t> SelectionOwner(const state::Registry &, state::Entity);
