#pragma once

#include "graph/GraphSchema.h"
#include "graph/NumericValue.h"
#include "object/ObjectCreateInfo.h"
#include "scene/Entity.h"
#include "scene/VariantSet.h"
#include "state/Registry.h"

struct InstanceBranch {
    state::Entity Subgraph{state::Null};
    std::vector<graph::PortValue> PortValues{}; // Local overrides sorted by port ID
};
using InstanceVariantSet = VariantSet<InstanceBranch>;

// An Empty places either its base subgraph or one branch per set. The first placement exposes the instance ports.
struct Instance {
    InstanceBranch Base{};
    std::vector<InstanceVariantSet> Sets{};

    auto &Primary(this auto &self) { return self.Sets.empty() ? self.Base : self.Sets.front().Selected(); }
    void ForEachPlacement(auto &&visit) const {
        if (Sets.empty()) visit(Base.Subgraph);
        for (const auto &set : Sets) visit(set.Selected().Subgraph);
    }
    void ForEachBranch(this auto &self, auto &&visit) {
        if (self.Sets.empty()) visit(self.Base);
        for (auto &set : self.Sets)
            for (auto &[_, branch] : set.Variants) visit(branch);
    }
};

// Include nested objects, parts and graph placements.
// Allocate one instance slot per entity only for nodes with a mesh.
struct PlacedNode {
    state::Entity Source; // Object, part or owner of the placement
    state::Entity MeshEntity{state::Null};
    uint32_t Parent{InvalidOffset}; // Parent index or InvalidOffset for the placement frame or an unparented part
    uint32_t At{InvalidOffset}; // Graph placement index, OwnPlacement for the object's placement or InvalidOffset for the source
    uint32_t Placer{InvalidOffset}; // Placing node or InvalidOffset for the outermost subgraph
    bool operator==(const PlacedNode &) const = default;
};
// Use the entity's placement index for OwnPlacement.
inline constexpr uint32_t OwnPlacement = InvalidOffset - 1u;
inline bool UnderObject(const state::Registry &r, const PlacedNode &node) { return node.Parent == InvalidOffset && (node.At != InvalidOffset || r.all_of<ObjectKind>(node.Source)); }
// Index node k at placement p by k * Count + p in the object's Derived block.
// Parent and Placer index nodes and UnderObject identifies placement roots.
struct PlacedEntities {
    uint32_t First;
    std::vector<PlacedNode> Nodes;
    std::vector<uint32_t> FirstChild{}, NextSibling{}; // InvalidOffset marks absent children or siblings
};
// Visit roots in placement order then node order.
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

// Consume changes at publication and track structural, subgraph, port value and placement updates separately.
struct InstanceChanges {
    state::DirtySet Structure, Subgraphs, Ported, Placements;
    std::vector<state::TypeId> PortedTypes; // Sorted component types tracked by Ported
    std::vector<state::Entity> Made; // Sorted owners of blocks created since slot allocation
    bool Uses{}; // Instance or Instance on Points changes since collecting unused subgraphs
};
void Reset(InstanceChanges &, state::Registry &);
void RegisterInstances(state::Registry &);
// Refresh affected blocks or all placing objects with `all` and remove obsolete blocks.
void PublishSubgraphInstances(state::Registry &, bool all);
void DestroyBlocksOf(state::Registry &, std::span<const state::Entity> objects);
// Delete unused unplaced subgraphs with their contents after checking both Instance and Instance on Points references.
void CollectUnplacedSubgraphs(state::Registry &);

// Return sorted objects including nested subgraphs.
std::vector<state::Entity> SubgraphObjects(const state::Registry &, state::Entity subgraph);
// Include non-item descendants and armature joints as parts in sorted order.
std::vector<state::Entity> SubgraphClosure(const state::Registry &, state::Entity subgraph);
// Include parts in sorted order.
std::vector<state::Entity> ObjectsWithParts(const state::Registry &, std::vector<state::Entity> objects);
// Include descendants and their parts in sorted order.
std::vector<state::Entity> ObjectClosure(const state::Registry &, state::Entity object);
// Return null for direct scene or document items.
state::Entity SubgraphHolding(const state::Registry &, state::Entity item);
// Include Instance and geometry graph Instance on Points references.
std::vector<state::Entity> UsedSubgraphs(const state::Registry &, state::Entity object);
// Check for direct or nested placement of the holder or any containing subgraph.
bool UseRecurses(const state::Registry &, state::Entity used, state::Entity holder);
// Include nested placements at any depth.
bool SubgraphPlaces(const state::Registry &, state::Entity subgraph, state::Entity object);
// Check both Instance and Instance on Points uses.
bool SubgraphInstanced(const state::Registry &, state::Entity subgraph);
// Include scene subgraphs retained by the document for instances.
bool IsSceneSubgraph(const state::Registry &, state::Entity);

const graph::NumericValue *PortValueOf(const Instance &, uint16_t port_id);
void SetInstancePortValue(state::Registry &, state::Entity object, uint16_t port_id, graph::NumericValue);
// Locate the owner, placement and node index within PlacedEntities.
struct PlacedAt {
    state::Entity Owner;
    uint32_t Placement, Node;
    const PlacedEntities *Placed;
};
std::optional<PlacedAt> PlacedAtOf(const state::Registry &, state::Entity);
// Match a drawing occurrence, its part owner or one of its placers, independently of the prototype.
bool MatchesPlacement(const state::Registry &r, state::Entity e, auto &&matches) {
    if (matches(e)) return true;
    if (auto at = PlacedAtOf(r, e)) {
        if (matches(at->Owner)) return true;
        const auto &nodes = at->Placed->Nodes;
        for (auto k = at->Node; k != InvalidOffset;) {
            // A point placement's parent is the instancer. Its Placer skips to the enclosing instance.
            k = nodes[k].At == InvalidOffset ? nodes[k].Placer : nodes[k].Parent;
            if (k != InvalidOffset && matches(r.BlockEntity(r.BlockAt(at->Placed->First), k, at->Placement))) return true;
        }
    }
    const auto *part = r.try_get<const SubElementOf>(e);
    return part && matches(part->Parent);
}
// Return the source or the entity itself outside a placement.
state::Entity PlacedSource(const state::Registry &, state::Entity);
// Resolve the source at the specified placement within `placer` or return the original source.
state::Entity PlacedFor(const state::Registry &, state::Entity object, state::Entity source, uint32_t placement = 0, uint32_t placer = InvalidOffset);
// Detect self-parenting and cycles through descendants or instancing ancestors.
bool ParentCycle(const state::Registry &, state::Entity child, state::Entity parent);

state::Entity AddInstance(state::Registry &, Instance, const ObjectCreateInfo &);
// Replace an in-scene Instance with a subgraph of independent copies with overrides applied.
// Preserve nested instances and their port values and report failure with null for invalid targets.
state::Entity MakeInstanceUnique(state::Registry &, state::Entity object);
// Duplicate groups in order with roots first, preserving root world transforms and descendant parenting.
// Share geometry and armatures only for linked duplicates.
std::vector<std::vector<state::Entity>> DuplicateObjects(state::Registry &, std::span<const std::vector<state::Entity>> groups, bool linked);
// Retain the subgraph and its items in the document outside scene membership for existing placements.
void UnplaceSubgraph(state::Registry &, state::Entity subgraph);
// Verify block nodes and placement counts against sources and check mapped references, overrides and inherited values.
bool BlocksSettled(const state::Registry &);

const graph::GraphPlacements *PlacementsOf(const state::Registry &, state::Entity object);
// Require sorted meshes and return drawing document objects in index order.
std::vector<state::Entity> ObjectsDrawing(const state::Registry &, std::span<const state::Entity> meshes);
std::vector<PlacedNode> DeriveSubgraphNodes(const state::Registry &, state::Entity subgraph);
// Resolve placed selections to the block owner and optional placement or use the original entity with InvalidOffset.
std::pair<state::Entity, uint32_t> SelectionOwner(const state::Registry &, state::Entity);
