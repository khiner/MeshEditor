#include "SortUnique.h"
#include "armature/ArmatureComponents.h"
#include "graph/Graph.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "usd/Kept.h"

namespace {
// Include sub-elements, bones and joints as parts.
bool IsPart(const state::Registry &r, state::Entity e) {
    return !r.all_of<ObjectKind>(e) || r.any_of<SubElementOf, BoneSubPartOf, BoneJoint>(e);
}
// Append parts and armature joints for each document entity and include all children with `descendants`.
void Close(const state::Registry &r, std::vector<state::Entity> &closure, bool descendants) {
    for (size_t i = 0; i < closure.size(); ++i) {
        const auto e = closure[i];
        if (!r.valid(e)) continue;
        for (const auto child : Children{&r, e}) {
            if (descendants || IsPart(r, child)) closure.push_back(child);
        }
        if (const auto *arm = r.try_get<const ArmatureObject>(e)) closure.push_back(arm->JointEntity);
        if (const auto *joints = r.try_get<const BoneJointEntities>(e)) {
            closure.push_back(joints->Head);
            closure.push_back(joints->Tail);
        }
    }
    std::erase_if(closure, [&](auto e) { return !r.valid(e); });
    SortUnique(closure);
}
} // namespace

const graph::NumericValue *PortValueOf(const Instance &instance, uint16_t port_id) {
    const auto &values = instance.Primary().PortValues;
    const auto found = std::ranges::find(values, port_id, &graph::PortValue::PortId);
    return found == values.end() ? nullptr : &found->Value;
}

void SetInstancePortValue(state::Registry &r, state::Entity object, uint16_t port_id, graph::NumericValue value) {
    r.patch<Instance>(object, [&](Instance &held) {
        auto &values = held.Primary().PortValues;
        const auto found = std::ranges::lower_bound(values, port_id, {}, &graph::PortValue::PortId);
        if (found == values.end() || found->PortId != port_id) values.insert(found, {port_id, value});
        else found->Value = value;
    });
}

std::optional<PlacedAt> PlacedAtOf(const state::Registry &r, state::Entity e) {
    const auto *block = r.BlockOf(e);
    const auto *placed = block && r.valid(e) ? r.try_get<const PlacedEntities>(block->Owner) : nullptr;
    if (!placed) return std::nullopt;
    const auto offset = state::EntitySlot(e) - block->First;
    return PlacedAt{block->Owner, offset % block->Count, offset / block->Count, placed};
}

state::Entity PlacedSource(const state::Registry &r, state::Entity e) {
    const auto base = r.BaseOf(e);
    return base != state::Null ? base : e;
}

state::Entity PlacedFor(const state::Registry &r, state::Entity object, state::Entity source, uint32_t placement, uint32_t placer) {
    const auto *placed = r.try_get<const PlacedEntities>(object);
    if (!placed) return source;
    const auto node = std::ranges::find_if(placed->Nodes, [&](const PlacedNode &n) { return n.Placer == placer && n.Source == source && n.At == InvalidOffset; });
    return node == placed->Nodes.end() ? source : r.BlockEntity(r.BlockAt(placed->First), uint32_t(node - placed->Nodes.begin()), placement);
}

std::vector<state::Entity> SubgraphObjects(const state::Registry &r, state::Entity subgraph) {
    std::vector<state::Entity> objects;
    const auto add = [&](this const auto &self, state::Entity held) -> void {
        for (const auto item : r.get<const graph::SubgraphItems>(held).Items) {
            if (!r.valid(item)) continue;
            if (r.all_of<graph::SubgraphItems>(item)) self(item);
            else if (r.all_of<ObjectKind>(item)) objects.push_back(item);
        }
    };
    add(subgraph);
    SortUnique(objects);
    return objects;
}

std::vector<state::Entity> ObjectsWithParts(const state::Registry &r, std::vector<state::Entity> objects) {
    Close(r, objects, false);
    return objects;
}

std::vector<state::Entity> SubgraphClosure(const state::Registry &r, state::Entity subgraph) { return ObjectsWithParts(r, SubgraphObjects(r, subgraph)); }

std::vector<state::Entity> ObjectClosure(const state::Registry &r, state::Entity object) {
    std::vector<state::Entity> closure{object};
    Close(r, closure, true);
    return closure;
}

state::Entity SubgraphHolding(const state::Registry &r, state::Entity item) {
    for (const auto [subgraph, held] : r.view<const graph::SubgraphItems>().each())
        if (std::ranges::binary_search(held.Items, item)) return subgraph;
    return state::Null;
}

std::vector<state::Entity> UsedSubgraphs(const state::Registry &r, state::Entity object) {
    std::vector<state::Entity> used;
    if (const auto *instance = r.try_get<const Instance>(object)) instance->ForEachBranch([&](const auto &branch) { used.push_back(branch.Subgraph); });
    const auto *drawn = r.try_get<const ObjectGeometry>(object);
    const auto *nodes = drawn ? r.try_get<const graph::GraphNodes>(drawn->Entity) : nullptr;
    for (auto node = nodes ? nodes->First : state::Null; node != state::Null; node = r.get<const graph::GraphNode>(node).Next) {
        if (const auto *points = r.try_get<const graph::InstanceOnPoints>(node); points && points->Subgraph != state::Null) used.push_back(points->Subgraph);
    }
    return used;
}

namespace {
// Visit nested subgraph uses as `found(subgraph, closure)` until true.
bool AnyUsed(const state::Registry &r, state::Entity subgraph, auto &&found) {
    std::vector<state::Entity> pending{subgraph}, visited;
    while (!pending.empty()) {
        const auto held = pending.back();
        pending.pop_back();
        if (!r.valid(held) || !r.all_of<graph::SubgraphItems>(held) || std::ranges::contains(visited, held)) continue;
        visited.push_back(held);
        const auto closure = SubgraphClosure(r, held);
        if (found(held, closure)) return true;
        for (const auto e : closure) pending.append_range(UsedSubgraphs(r, e));
    }
    return false;
}
} // namespace

bool UseRecurses(const state::Registry &r, state::Entity used, state::Entity holder) {
    std::vector<state::Entity> holders;
    for (; r.valid(holder) && r.all_of<graph::SubgraphItems>(holder); holder = r.get<const graph::SubgraphItems>(holder).ParentEntity) holders.push_back(holder);
    return !holders.empty() && AnyUsed(r, used, [&](state::Entity subgraph, const auto &) { return std::ranges::contains(holders, subgraph); });
}

bool SubgraphPlaces(const state::Registry &r, state::Entity subgraph, state::Entity object) {
    return AnyUsed(r, subgraph, [&](state::Entity, const auto &closure) { return std::ranges::binary_search(closure, object); });
}

bool SubgraphInstanced(const state::Registry &r, state::Entity subgraph) {
    bool used = false;
    for (const auto [_, instance] : r.view<const Instance>().each()) {
        instance.ForEachBranch([&](const auto &branch) { used |= branch.Subgraph == subgraph; });
        if (used) return true;
    }
    for (const auto [_, kept] : r.view<const usd::KeptPrims>().each()) {
        kept.ForEachBranch([&](const auto &, const auto &branch) { used |= branch.Prototype == subgraph || std::ranges::contains(branch.Subgraphs | std::views::values, subgraph); });
        if (used) return true;
    }
    for (const auto [_, points] : r.view<const graph::InstanceOnPoints>().each())
        if (points.Subgraph == subgraph) return true;
    return false;
}

const graph::GraphPlacements *PlacementsOf(const state::Registry &r, state::Entity object) {
    const auto *geometry = r.try_get<const ObjectGeometry>(object);
    return geometry ? r.try_get<const graph::GraphPlacements>(geometry->Entity) : nullptr;
}

namespace {
// Expand objects, parts and nested placements depth first.
struct NodeWalk {
    const state::Registry &R;
    std::vector<PlacedNode> Out{};
    std::vector<state::Entity> Walking{}; // Exclude subgraphs already on the traversal path

    uint32_t Push(PlacedNode node) {
        Out.push_back(node);
        return uint32_t(Out.size() - 1u);
    }
    void Subgraph(state::Entity subgraph, uint32_t placer) {
        if (!R.valid(subgraph) || !R.all_of<graph::SubgraphItems>(subgraph) || std::ranges::contains(Walking, subgraph)) return;
        Walking.push_back(subgraph);
        const auto objects = SubgraphObjects(R, subgraph);
        const auto closure = ObjectsWithParts(R, objects);
        for (const auto e : objects) {
            if (!std::ranges::binary_search(closure, ParentOrNull(R, e))) Placements(e, Part(e, placer, placer, objects), placer);
        }
        Walking.pop_back();
    }
    uint32_t Part(state::Entity e, uint32_t parent, uint32_t placer, std::span<const state::Entity> objects) {
        const auto *geometry = R.try_get<const ObjectGeometry>(e);
        const auto node = Push({.Source = e, .MeshEntity = geometry ? geometry->Entity : state::Null, .Parent = parent, .Placer = placer});
        for (const auto child : Children{&R, e}) {
            if (std::ranges::binary_search(objects, child)) Placements(child, Part(child, node, placer, objects), placer);
            else if (IsPart(R, child)) Part(child, node, placer, objects);
        }
        // Armature and bone joints have no parent.
        const auto *arm = R.try_get<const ArmatureObject>(e);
        const auto *joints = R.try_get<const BoneJointEntities>(e);
        for (const auto joint : {arm ? arm->JointEntity : state::Null, joints ? joints->Head : state::Null, joints ? joints->Tail : state::Null}) {
            if (R.valid(joint)) Part(joint, InvalidOffset, placer, objects);
        }
        return node;
    }
    // Use one node per geometry placement and include any Instance subgraph.
    void Placements(state::Entity e, uint32_t node, uint32_t placer) {
        if (const auto *instance = R.try_get<const Instance>(e)) instance->ForEachPlacement([&](auto graph) { Subgraph(graph, node); });
        const auto *placements = PlacementsOf(R, e);
        for (uint32_t i = 0; placements && i < placements->Transforms.size(); ++i) Subgraph(placements->Subgraph, Push({.Source = e, .MeshEntity = placements->MeshEntity, .Parent = node, .At = i, .Placer = placer}));
    }
};
} // namespace

std::vector<PlacedNode> DeriveSubgraphNodes(const state::Registry &r, state::Entity subgraph) {
    NodeWalk walk{r};
    walk.Subgraph(subgraph, InvalidOffset);
    return std::move(walk.Out);
}

std::pair<state::Entity, uint32_t> SelectionOwner(const state::Registry &r, state::Entity e) {
    if (const auto at = PlacedAtOf(r, e)) return {at->Owner, r.all_of<Instance>(at->Owner) ? InvalidOffset : at->Placement};
    return {e, InvalidOffset};
}

bool ParentCycle(const state::Registry &r, state::Entity child, state::Entity parent) {
    for (auto e = parent; e != state::Null; e = ParentOrNull(r, e)) {
        if (e == child) return true;
        // Prevent an object from becoming a descendant of an instance that places it.
        for (const auto graph : UsedSubgraphs(r, e))
            if (SubgraphPlaces(r, graph, child)) return true;
    }
    return false;
}

const MaterialSubsets &MaterialSubsetsOf(const state::Registry &r, state::Entity object) {
    static const MaterialSubsets empty;
    if (const auto *geometry = r.try_get<const ObjectGeometry>(object))
        if (const auto *subsets = r.try_get<const MaterialSubsets>(geometry->Entity)) return *subsets;
    return empty;
}

std::vector<state::Entity> BindingSubjects(const state::Registry &r, state::Entity owner) {
    std::vector<state::Entity> pending{owner}, result;
    state::IndexSet seen;
    for (size_t i = 0; i < pending.size(); ++i) {
        const auto e = pending[i];
        if (!r.valid(e) || seen.contains_index(state::Index(e))) continue;
        seen.emplace(e);
        if (r.all_of<ObjectGeometry>(e)) result.push_back(e);
        for (auto child : Children{&r, e}) pending.push_back(child);
        if (const auto *instance = r.try_get<const Instance>(e))
            instance->ForEachBranch([&](const auto &branch) {
                if (branch.Subgraph != state::Null) pending.append_range(SubgraphObjects(r, branch.Subgraph));
            });
    }
    return result;
}
