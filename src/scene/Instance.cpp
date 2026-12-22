#include "scene/Instance.h"
#include "CameraTypes.h"

#include "action/Errors.h"
#include "action/Nodes.h"
#include "animation/MorphWeights.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "audio/RealImpactComponents.h"
#include "graph/GeometryCache.h"
#include "graph/Graph.h"
#include "mesh/MeshClone.h"
#include "mesh/Primitives.h"
#include "object/ObjectOps.h"
#include "physics/PhysicsTypes.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/RenderStores.h"
#include "scene/SceneChanges.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "snapshot/SnapshotRoles.h"
#include "state/EntityReferences.h"
#include "usd/Kept.h"

namespace {
// Remap references within each placement and store collider shapes only when their references change.
// Placed bones and joint parts share display geometry and instance ranges with their source.
using References = TypeList<ArmatureObject, BoneJoint, BoneSubPartOf, BoneJointEntities, SubElementOf, ArmatureModifier, BoneConstraints, TriggerNodes, PhysicsJoint, CollisionExclusions, RealImpactActiveMicrophone>;
using MappedShown = TypeList<ColliderShape>;
using Mapped = decltype(Concat(References{}, MappedShown{}));
// Map duplicated bone geometry to the duplicate armature's display geometry.
using DuplicatedShown = TypeList<ObjectGeometry, ColliderShape, CameraOptics>;
static_assert([]<typename... Ts>(TypeList<Ts...>) { return !(state::Shown<Ts> || ...); }(References{}));
static_assert([]<typename... Ts>(TypeList<Ts...>) { return (state::Shown<Ts> && ...); }(DuplicatedShown{}));

template<typename... Ts> bool Lists(TypeList<Ts...>, state::TypeId type) { return ((type == state::Type<Ts>()) || ...); }
bool Remap(auto &value, auto &&map) {
    bool changed = false;
    state::ForEachEntity(value, [&](auto &reference) {
        const auto mapped = map(reference);
        changed |= mapped != reference;
        reference = mapped;
    });
    return changed;
}
// Remove missing components and inherit unchanged shown values after remapping references.
template<typename T> void Copy(state::Registry &r, state::Entity source, state::Entity e, auto &&map) {
    const auto *value = r.try_get<const T>(source);
    if (!value) return void(r.remove<T>(e));
    T copied = *value;
    const bool changed = Remap(copied, map);
    if constexpr (state::Shown<T>) {
        if (changed) r.store<T>(e, std::move(copied));
        else r.remove<T>(e);
    } else {
        if constexpr (std::same_as<T, ArmatureObject>) {
            if (const auto *prior = r.try_get<const ArmatureObject>(e); prior && (prior->Entity != copied.Entity || prior->BoneEntities.size() != copied.BoneEntities.size())) r.remove<ArmaturePoseState>(e);
        }
        r.emplace_or_replace<T>(e, std::move(copied));
    }
}

// Allocate separate display geometry for duplicated armatures and joints.
void CopyHelperGeometry(state::Registry &r, state::Entity source, state::Entity e) {
    if (!r.all_of<VertexStoreId>(source)) return;
    auto &meshes = r.Resources.get<MeshStore>();
    if (r.all_of<ArmatureObject>(source)) {
        const auto data = primitive::BoneOctahedron(1.f);
        r.emplace<VertexStoreId>(e, meshes.AllocateVertexBuffer(data.Mesh.Positions, data.Normals));
    } else if (r.all_of<BoneJoint>(source)) {
        const auto data = primitive::BoneSphereDisc();
        r.emplace<VertexStoreId>(e, meshes.AllocateVertexBuffer(data.Mesh.Positions, {}));
    }
}

// Visit instance overrides that promote updatable fields with the field and component type.
void ForEachPorted(const state::Registry &r, const Instance &instance, auto &&fn) {
    const auto &branch = instance.Primary();
    const auto *interface = branch.PortValues.empty() ? nullptr : r.try_get<const graph::SubgraphInterface>(branch.Subgraph);
    if (!interface) return;
    for (const auto &own : branch.PortValues) {
        const auto port = std::ranges::find(interface->Ports, own.PortId, &graph::SubgraphPort::Id);
        const auto *field = port != interface->Ports.end() ? std::get_if<graph::PromotedField>(&port->Binding) : nullptr;
        if (const auto type = field ? action::UpdatedType(field->Component) : std::nullopt) fn(own, *field, *type);
    }
}

struct SourceCopy {
    state::Entity SourceEntity, CopyEntity;
};
// Require pairs sorted by source and use the original source when no duplicate exists.
state::Entity CopyFor(std::span<const SourceCopy> copies, state::Entity source) {
    const auto at = std::ranges::lower_bound(copies, source, {}, &SourceCopy::SourceEntity);
    return at != copies.end() && at->SourceEntity == source ? at->CopyEntity : source;
}

// At scopes have no placing Instance.
const Instance *ScopeInstance(const state::Registry &r, std::span<const PlacedNode> nodes, uint32_t placer) {
    return nodes[placer].At == InvalidOffset ? r.try_get<const Instance>(nodes[placer].Source) : nullptr;
}

struct BlockShape {
    std::vector<PlacedNode> Nodes;
    uint32_t Count{0};
};

// Generate each referenced node list once per publication.
struct NodeCache {
    const state::Registry &R;
    std::unordered_map<state::Entity, std::vector<PlacedNode>> Derived{};
    const std::vector<PlacedNode> &operator()(state::Entity subgraph) {
        auto [at, added] = Derived.try_emplace(subgraph);
        if (added) at->second = DeriveSubgraphNodes(R, subgraph);
        return at->second;
    }
};

// Expand Instance subgraphs or use a placement node to draw bare geometry or place a subgraph.
BlockShape ShapeOf(const state::Registry &r, state::Entity object, NodeCache &cache) {
    const auto *instance = r.try_get<const Instance>(object);
    if (instance && instance->Sets.size() < 2) return {cache(instance->Primary().Subgraph), 1u};
    std::vector<PlacedNode> nodes;
    const auto append = [&](const std::vector<PlacedNode> &placed) {
        const auto offset = uint32_t(nodes.size());
        for (auto node : placed) {
            if (node.Parent != InvalidOffset) node.Parent += offset;
            else if (!instance && UnderObject(r, node)) node.Parent = 0u;
            if (node.Placer != InvalidOffset) node.Placer += offset;
            else if (!instance) node.Placer = 0u;
            nodes.push_back(node);
        }
    };
    if (instance) {
        instance->ForEachPlacement([&](auto graph) { append(cache(graph)); });
        return {std::move(nodes), 1u};
    }
    const auto *placements = PlacementsOf(r, object);
    if (!placements || placements->Transforms.empty()) return {};
    const auto &placed = cache(placements->Subgraph);
    nodes.reserve(placed.size() + 1u);
    nodes.push_back({.Source = object, .MeshEntity = placements->MeshEntity, .At = OwnPlacement});
    append(placed);
    return {std::move(nodes), uint32_t(placements->Transforms.size())};
}

void LinkNodes(PlacedEntities &placed) {
    const auto count = uint32_t(placed.Nodes.size());
    placed.FirstChild.assign(count, InvalidOffset);
    placed.NextSibling.assign(count, InvalidOffset);
    std::vector<uint32_t> last(count, InvalidOffset);
    for (uint32_t n = 0; n < count; ++n) {
        const auto parent = placed.Nodes[n].Parent;
        if (parent == InvalidOffset) continue;
        if (last[parent] == InvalidOffset) placed.FirstChild[parent] = n;
        else placed.NextSibling[last[parent]] = n;
        last[parent] = n;
    }
}

struct ScopeIndex {
    std::vector<std::tuple<uint32_t, state::Entity, uint32_t>> Entries; // Sort by placer and source

    explicit ScopeIndex(std::span<const PlacedNode> nodes) {
        for (uint32_t n = 0; n < nodes.size(); ++n) {
            if (nodes[n].At == InvalidOffset) Entries.emplace_back(nodes[n].Placer, nodes[n].Source, n);
        }
        std::ranges::sort(Entries);
    }
    uint32_t Find(uint32_t placer, state::Entity source) const {
        const auto at = std::ranges::lower_bound(Entries, std::tuple{placer, source, 0u});
        return at != Entries.end() && std::get<0>(*at) == placer && std::get<1>(*at) == source ? std::get<2>(*at) : InvalidOffset;
    }
    // Resolve references in the current scope, then the nearest enclosing placement and finally the original target.
    state::Entity Map(const state::Registry &r, const state::Block &block, std::span<const PlacedNode> nodes, uint32_t node, uint32_t placement, state::Entity target) const {
        for (auto placer = nodes[node].Placer;; placer = nodes[placer].Placer) {
            if (const auto found = Find(placer, target); found != InvalidOffset) return r.BlockEntity(block, found, placement);
            if (placer == InvalidOffset) return target;
        }
    }
};

// Visit applicable overrides in assignment order as `fn(node, own, field, type)`.
void ForEachScopePort(const state::Registry &r, state::Entity object, std::span<const PlacedNode> nodes, const ScopeIndex &index, auto &&fn) {
    const auto scope = [&](const Instance &instance, uint32_t placer) {
        ForEachPorted(r, instance, [&](const graph::PortValue &own, const graph::PromotedField &field, state::TypeId type) {
            if (const auto node = index.Find(placer, field.Entity); node != InvalidOffset) fn(node, own, field, type);
        });
    };
    if (const auto *instance = r.try_get<const Instance>(object)) scope(*instance, InvalidOffset);
    for (uint32_t k = 0; k < nodes.size(); ++k) {
        if (const auto *instance = ScopeInstance(r, nodes, k)) scope(*instance, k);
    }
}

// Skip unchanged nodes, remap references and ports or also remove obsolete overrides.
enum class Write : uint8_t { None,
                             Copy,
                             Revalue };

// Write marked nodes across all placements outside Apply because these blocks are derived.
void WriteValues(state::Registry &r, state::Entity object, std::span<const Write> write) {
    const auto &placed = r.get<const PlacedEntities>(object);
    const auto &block = r.BlockAt(placed.First);
    const auto nodes = std::span{placed.Nodes};
    const ScopeIndex index{nodes};
    for (uint32_t k = 0; k < nodes.size(); ++k) {
        if (write[k] == Write::None || nodes[k].At != InvalidOffset) continue;
        const auto run = block.First + block.Offset(k, 0);
        const auto copy = [&]<typename T>() {
            if (!r.try_get<const T>(nodes[k].Source) && !state::RunStores(r.storage<T>(), run, block.Count)) return;
            for (uint32_t p = 0; p < block.Count; ++p) {
                Copy<T>(r, nodes[k].Source, r.BlockEntity(block, k, p), [&](state::Entity target) { return index.Map(r, block, nodes, k, p, target); });
            }
        };
        [&]<typename... Ts>(TypeList<Ts...>) { (copy.template operator()<Ts>(), ...); }(Mapped{});
    }
    // Initialize each component from its source before applying the first override in scope.
    std::vector<std::pair<uint32_t, state::TypeId>> ported;
    ForEachScopePort(r, object, nodes, index, [&](uint32_t node, const graph::PortValue &own, const graph::PromotedField &field, state::TypeId type) {
        if (write[node] == Write::None) return;
        const std::pair at{node, type};
        const bool first = !std::ranges::contains(ported, at);
        for (uint32_t p = 0; p < block.Count; ++p) {
            const auto e = r.BlockEntity(block, node, p);
            action::StoreField(r, e, first && r.Tables[type].Shows ? field.Entity : e, field.Component, field.Offset, own.Value.Words);
        }
        if (first) ported.push_back(at);
    });
    for (uint32_t k = 0; k < nodes.size(); ++k) {
        if (write[k] != Write::Revalue || nodes[k].At != InvalidOffset) continue;
        const auto run = block.First + block.Offset(k, 0);
        for (const auto type : r.ShownTypes) {
            if (Lists(MappedShown{}, type) || std::ranges::contains(ported, std::pair{k, type}) || !state::RunStores(r.Tables[type], run, block.Count)) continue;
            for (uint32_t p = 0; p < block.Count; ++p) r.remove(type, r.BlockEntity(block, k, p));
        }
    }
}

void DestroyPlacedBlock(state::Registry &r, uint32_t first) {
    ReleaseBlockSlots(r, r.BlockAt(first));
    r.DestroyBlock(first);
}

// Return whether the block was recreated.
// Refresh changed sources or every source for `revalued` and remove overrides no longer supplied by the Instance.
bool Publish(state::Registry &r, state::Entity object, NodeCache &cache, std::span<const state::Entity> changed, bool revalued) {
    auto shape = ShapeOf(r, object, cache);
    const auto *current = r.try_get<const PlacedEntities>(object);
    if (current && current->Nodes == shape.Nodes && r.BlockAt(current->First).Count == shape.Count) {
        const auto &nodes = shape.Nodes;
        std::vector<Write> write(nodes.size(), revalued ? Write::Revalue : Write::None);
        for (uint32_t k = 0; k < nodes.size() && !revalued; ++k) {
            if (!std::ranges::binary_search(changed, nodes[k].Source)) continue;
            if (write[k] == Write::None) write[k] = Write::Copy;
            if (!ScopeInstance(r, nodes, k)) continue;
            for (uint32_t n = k + 1u; n < nodes.size(); ++n) {
                if (nodes[n].Placer == k) write[n] = Write::Revalue;
            }
        }
        if (std::ranges::any_of(write, [](Write w) { return w != Write::None; })) WriteValues(r, object, write);
        return false;
    }
    if (current) DestroyBlocksOf(r, std::array{object});
    if (shape.Nodes.empty()) return false;
    auto bases = shape.Nodes | std::views::transform([](const PlacedNode &node) { return node.At == InvalidOffset ? node.Source : state::Null; }) | std::ranges::to<std::vector>();
    PlacedEntities placed{.First = r.CreateBlock(object, std::move(bases), shape.Count), .Nodes = std::move(shape.Nodes)};
    LinkNodes(placed);
    const auto size = placed.Nodes.size();
    r.emplace<PlacedEntities>(object, std::move(placed));
    WriteValues(r, object, std::vector(size, Write::Copy));
    return true;
}

// Include direct and geometry graph uses of the sorted subgraphs.
std::vector<state::Entity> PlacingObjects(const state::Registry &r, std::span<const state::Entity> subgraphs) {
    std::vector<state::Entity> objects, meshes;
    if (subgraphs.empty()) return objects;
    for (const auto [object, instance] : r.view<const Instance>().each()) {
        instance.ForEachPlacement([&](auto graph) { if (std::ranges::binary_search(subgraphs, graph)) objects.push_back(object); });
    }
    for (const auto [mesh, placements] : r.view<const graph::GraphPlacements>().each()) {
        if (std::ranges::binary_search(subgraphs, placements.Subgraph)) meshes.push_back(mesh);
    }
    SortUnique(meshes);
    objects.append_range(ObjectsDrawing(r, meshes));
    SortUnique(objects);
    return objects;
}
bool PlacesEntities(const state::Registry &r, state::Entity object) {
    if (r.any_of<Instance, PlacedEntities>(object)) return true;
    const auto *placements = PlacementsOf(r, object);
    return placements && !placements->Transforms.empty();
}
std::vector<state::Entity> EveryPlacingObject(const state::Registry &r) {
    std::vector<state::Entity> objects{std::from_range, r.view<const Instance>()};
    for (const auto object : r.view<const ObjectGeometry>(state::Documents)) {
        if (PlacesEntities(r, object)) objects.push_back(object);
    }
    objects.append_range(r.view<const PlacedEntities>());
    SortUnique(objects);
    return objects;
}

void TrackPorted(state::Registry &r, InstanceChanges &changes) {
    std::vector<state::TypeId> types;
    for (const auto [_, instance] : r.view<const Instance>().each()) {
        ForEachPorted(r, instance, [&](const auto &, const auto &, state::TypeId type) { types.push_back(type); });
    }
    SortUnique(types);
    if (types == changes.PortedTypes) return;
    changes.Ported.Untrack();
    for (const auto type : types) {
        for (const auto event : {state::Event::Create, state::Event::Update, state::Event::Destroy}) changes.Ported.Track(type, event);
    }
    changes.PortedTypes = std::move(types);
}

void Used(state::Registry &r, state::Entity) {
    if (!r.Restoring) r.Resources.get<InstanceChanges>().Uses = true;
}
} // namespace

void Reset(InstanceChanges &changes, state::Registry &r) {
    for (auto *set : {&changes.Structure, &changes.Subgraphs, &changes.Ported, &changes.Placements}) set->clear();
    changes.Made.clear();
    changes.Uses = false;
    TrackPorted(r, changes);
}

bool IsSceneSubgraph(const state::Registry &r, state::Entity e) {
    if (!r.valid(e) || !r.all_of<graph::SubgraphItems>(e)) return false;
    const auto root = graph::GraphRoot(r, e);
    return r.valid(root) && (r.all_of<Scene>(root) || (root == state::Document && !SubgraphObjects(r, e).empty()));
}

state::Entity AddInstance(state::Registry &r, Instance instance, const ObjectCreateInfo &info) {
    const auto object = AddEmpty(r, info);
    r.emplace<Instance>(object, std::move(instance));
    return object;
}

std::vector<state::Entity> ObjectsDrawing(const state::Registry &r, std::span<const state::Entity> meshes) {
    std::vector<state::Entity> objects;
    if (meshes.empty()) return objects;
    for (const auto [e, geometry] : r.view<const ObjectGeometry>(state::Documents).each()) {
        if (std::ranges::binary_search(meshes, geometry.Entity)) objects.push_back(e);
    }
    return objects;
}

void DestroyBlocksOf(state::Registry &r, std::span<const state::Entity> objects) {
    for (const auto e : objects) {
        const auto *placed = r.valid(e) ? r.try_get<const PlacedEntities>(e) : nullptr;
        if (!placed) continue;
        DestroyPlacedBlock(r, placed->First);
        r.remove<PlacedEntities>(e);
    }
}

void PublishSubgraphInstances(state::Registry &r, bool all) {
    auto &changes = r.Resources.get<InstanceChanges>();
    if (!all && !state::AnyChanged(changes.Structure, changes.Subgraphs, changes.Ported, changes.Placements)) return;
    NodeCache cache{r};
    // Reapply all values after Instance, placement or subgraph changes.
    std::vector<state::Entity> changed, reached, revalued;
    if (all) {
        reached = EveryPlacingObject(r);
        revalued = reached;
    } else {
        // Include the entity's parent when propagating changes because children appear under the parent's nodes.
        const auto reach = [&](state::Entity e) {
            if (const auto *held = r.Places.at<const std::vector<state::Place>>(e)) {
                for (const auto &place : *held) reached.push_back(r.BlockAt(place.First).Owner);
            }
        };
        std::vector<state::Entity> parents;
        for (const auto *set : {&changes.Structure, &changes.Ported}) {
            for (const auto e : set->Documents()) {
                changed.push_back(e);
                reach(e);
                if (!r.valid(e)) continue;
                if (const auto parent = ParentOrNull(r, e); parent != state::Null) parents.push_back(parent);
                if (set != &changes.Ported && PlacesEntities(r, e)) {
                    reached.push_back(e);
                    revalued.push_back(e);
                }
            }
        }
        SortUnique(parents);
        for (const auto parent : parents) reach(parent);
        // Propagate subgraph changes through containing subgraphs and their placing objects.
        std::vector<state::Entity> holding;
        for (auto subgraph : changes.Subgraphs.Documents()) {
            for (; r.valid(subgraph) && r.all_of<graph::SubgraphItems>(subgraph); subgraph = r.get<const graph::SubgraphItems>(subgraph).ParentEntity) holding.push_back(subgraph);
        }
        SortUnique(holding);
        for (const auto object : PlacingObjects(r, holding)) {
            changed.push_back(object);
            reached.push_back(object);
            revalued.push_back(object);
            reach(object);
        }
        // Invalidate drawing objects and enclosing placements after mesh placement changes.
        std::vector<state::Entity> placed{std::from_range, changes.Placements.Documents()};
        SortUnique(placed);
        for (const auto object : ObjectsDrawing(r, placed)) {
            reached.push_back(object);
            reach(object);
        }
        // Republish blocks referencing destroyed bases.
        if (std::ranges::any_of(changed, [&](state::Entity e) { return !r.valid(e); })) {
            for (const auto &block : r.Blocks) {
                if (std::ranges::any_of(block.Bases, [&](state::Entity base) { return base != state::Null && !r.valid(base); })) reached.push_back(block.Owner);
            }
        }
        SortUnique(changed);
        SortUnique(reached);
        SortUnique(revalued);
    }
    for (auto *set : {&changes.Structure, &changes.Subgraphs, &changes.Ported, &changes.Placements}) set->clear();
    std::vector<uint32_t> orphaned;
    for (const auto &block : r.Blocks) {
        if (!r.valid(block.Owner) || !r.all_of<PlacedEntities>(block.Owner) || r.get<const PlacedEntities>(block.Owner).First != block.First) orphaned.push_back(block.First);
    }
    for (const auto first : orphaned) DestroyPlacedBlock(r, first);
    auto &scene = r.Resources.get<SceneChanges>();
    for (const auto object : reached) {
        if (!r.valid(object)) continue;
        const bool made = Publish(r, object, cache, changed, std::ranges::binary_search(revalued, object));
        const auto *placed = r.try_get<const PlacedEntities>(object);
        if (!placed) continue;
        // Compose poses and world transforms for new blocks and update placement transforms on retained blocks.
        const auto &block = r.BlockAt(placed->First);
        if (made) changes.Made.push_back(object);
        for (uint32_t k = 0; k < placed->Nodes.size(); ++k) {
            if (!made && placed->Nodes[k].At == InvalidOffset) continue;
            state::ForEachRunPage(block.First + block.Offset(k, 0), block.Count, [&](uint32_t page, uint32_t mask) {
                scene.TransformDirty.Mark(page, mask);
            });
        }
    }
    const auto holds_ports = [&](state::Entity object) { return r.valid(object) && r.all_of<Instance>(object) && !r.get<const Instance>(object).Primary().PortValues.empty(); };
    if (all || (!revalued.empty() && (!changes.PortedTypes.empty() || std::ranges::any_of(revalued, holds_ports)))) TrackPorted(r, changes);
}

void UnplaceSubgraph(state::Registry &r, state::Entity subgraph) {
    const auto closure = SubgraphClosure(r, subgraph);
    const auto held = [&](state::Entity e) { return std::ranges::binary_search(closure, e); };
    // Detach document objects across the subgraph boundary while retaining block-defined parentage.
    std::vector<state::Entity> detached;
    for (const auto e : closure) {
        if (const auto parent = ParentOrNull(r, e); parent != state::Null && !held(parent)) detached.push_back(e);
        for (const auto child : Children{&r, e}) {
            if (!held(child)) detached.push_back(child);
        }
    }
    for (const auto e : detached) SetParent(r, e, state::Null);
    for (const auto e : closure) r.remove<SceneMembership, Selected, Active>(e);
    const auto parent = r.get<const graph::SubgraphItems>(subgraph).ParentEntity;
    if (r.all_of<graph::SubgraphItems>(parent)) r.patch<graph::SubgraphItems>(parent, [&](auto &outer) { std::erase(outer.Items, subgraph); });
    graph::ClearGraphPosition(r, parent, subgraph);
    r.patch<graph::SubgraphItems>(subgraph, [](auto &moved) { moved.ParentEntity = state::Document; });
    r.remove<Selected, Active>(subgraph);
}

void CollectUnplacedSubgraphs(state::Registry &r) {
    if (!std::exchange(r.Resources.get<InstanceChanges>().Uses, false)) return;
    for (;;) {
        std::vector<state::Entity> objects, subgraphs;
        for (const auto [subgraph, held] : r.view<const graph::SubgraphItems>().each()) {
            if (held.ParentEntity != state::Document || SubgraphInstanced(r, subgraph)) continue;
            const auto closure = SubgraphClosure(r, subgraph);
            if (closure.empty()) continue;
            objects.append_range(closure);
            subgraphs.push_back(subgraph);
        }
        if (subgraphs.empty()) break;
        for (size_t i = 0; i < subgraphs.size(); ++i) {
            for (const auto item : r.get<const graph::SubgraphItems>(subgraphs[i]).Items)
                if (r.valid(item) && r.all_of<graph::SubgraphItems>(item)) subgraphs.push_back(item);
        }
        SortUnique(objects);
        Destroy(r, objects);
        SortUnique(subgraphs);
        r.destroy(subgraphs);
    }
}

void RegisterInstances(state::Registry &r) {
    auto &changes = r.Resources.emplace<InstanceChanges>();
    constexpr auto Every = state::On::Create | state::On::Update | state::On::Destroy;
    changes.Structure.bind(r, state::Clearing::Explicit).on<SceneParent>(Every).on<ObjectKind>(Every).on<ObjectGeometry>(Every).on<Instance>(Every);
    [&]<typename... Ts>(TypeList<Ts...>) { (changes.Structure.on<Ts>(Every), ...); }(Mapped{});
    changes.Subgraphs.bind(r, state::Clearing::Explicit).on<graph::SubgraphItems>(Every).on<graph::SubgraphInterface>(Every);
    changes.Ported.bind(r, state::Clearing::Explicit);
    changes.Placements.bind(r, state::Clearing::Explicit).on<graph::GraphPlacements>(Every);
    [&]<typename... Ts>(TypeList<Ts...>) {
        (r.on_construct<Ts, &Used>(), ...);
        (r.on_update<Ts, &Used>(), ...);
        (r.on_destroy<Ts, &Used>(), ...);
    }(TypeList<Instance, graph::InstanceOnPoints, usd::KeptPrims>{});
}

bool BlocksSettled(const state::Registry &r) {
    NodeCache cache{r};
    for (const auto object : EveryPlacingObject(r)) {
        const auto shape = ShapeOf(r, object, cache);
        const auto *placed = r.try_get<const PlacedEntities>(object);
        if (shape.Nodes.empty() != !placed) return false;
        if (!placed) continue;
        const auto &block = r.BlockAt(placed->First);
        if (placed->Nodes != shape.Nodes || block.Count != shape.Count || block.Owner != object) return false;
        const auto nodes = std::span{placed->Nodes};
        // Restrict stored Persistent and Workspace values to mapped or overridden source values.
        for (uint32_t k = 0; k < nodes.size(); ++k) {
            for (const auto role : {snapshot::Role::Persistent, snapshot::Role::Workspace}) {
                for (const auto type : snapshot::TypesOf(role)) {
                    const bool held = nodes[k].At == InvalidOffset && (r.Tables[type].Shows || Lists(Mapped{}, type));
                    if (!held && state::RunStores(r.Tables[type], block.First + block.Offset(k, 0), block.Count)) return false;
                }
            }
        }
        const ScopeIndex index{nodes};
        struct Ported {
            uint32_t Node;
            state::TypeId Type;
            graph::PromotedField Field;
            std::array<uint32_t, 4> Words;
        };
        std::vector<Ported> ported;
        ForEachScopePort(r, object, nodes, index, [&](uint32_t node, const graph::PortValue &own, const graph::PromotedField &field, state::TypeId type) { ported.push_back({node, type, field, own.Value.Words}); });
        std::vector<const Ported *> ports;
        for (uint32_t k = 0; k < nodes.size(); ++k) {
            const auto &node = nodes[k];
            ports.clear();
            for (const auto &port : ported) {
                if (port.Node == k) ports.push_back(&port);
            }
            for (uint32_t p = 0; p < block.Count; ++p) {
                const auto e = r.BlockEntity(block, k, p);
                if (!r.valid(e) || r.BaseOf(e) != (node.At == InvalidOffset ? node.Source : state::Null)) return false;
                if (node.At != InvalidOffset) continue;
                // Store inherited values only when remapping changes them or a port overrides them.
                for (const auto type : r.ShownTypes) {
                    if (Lists(MappedShown{}, type)) continue;
                    if (r.Tables[type].contains(e) != std::ranges::any_of(ports, [&](const Ported *port) { return port->Type == type; })) return false;
                    if (!r.Tables[type].contains(e) && r.Tables[type].contains(node.Source) && state::ShownBase(r, type, e) != node.Source) return false;
                }
                // Apply the last override targeting each field.
                for (size_t i = 0; i < ports.size(); ++i) {
                    const auto &port = *ports[i];
                    if (std::ranges::any_of(ports | std::views::drop(i + 1u), [&](const Ported *other) { return other->Field.Component == port.Field.Component && other->Field.Offset == port.Field.Offset; })) continue;
                    const auto held = action::ReadUpdate(r, e, port.Field.Component, port.Field.Offset);
                    const bool equal = held && std::visit([&]<typename A>(const A &update) {
                                           if constexpr (action::IsUpdate<A>) {
                                               static_assert(sizeof(update.Value) <= sizeof(port.Words));
                                               return std::memcmp(&update.Value, port.Words.data(), sizeof(update.Value)) == 0;
                                           }
                                           return false;
                                       },
                                                          *held);
                    if (!equal) return false;
                }
                const auto maps = [&]<typename T>() {
                    const auto *value = r.try_get<const T>(node.Source), *shown = r.try_get<const T>(e);
                    if (!value || !shown) return !value && !shown;
                    T expected = *value;
                    const bool changed = Remap(expected, [&](state::Entity target) { return index.Map(r, block, nodes, k, p, target); });
                    return (!state::Shown<T> || r.stores<T>(e) == changed) && snapshot::ComponentValuesEqual(state::Type<T>(), &expected, shown).value_or(false);
                };
                if (![&]<typename... Ts>(TypeList<Ts...>) { return (maps.template operator()<Ts>() && ...); }(Mapped{})) return false;
            }
        }
    }
    return true;
}

namespace {
uint32_t GraphRecord(const state::Registry &r, state::Entity mesh) {
    const auto drawn = DrawnStoreId(r, mesh);
    return drawn && r.all_of<graph::GeometryGraph>(mesh) ? *drawn : InvalidOffset;
}
void AppendGraphRecords(const state::Registry &r, std::span<const SourceCopy> copies, std::vector<uint32_t> &records) {
    std::vector<state::Entity> copied;
    for (const auto &pair : copies) {
        const auto *geometry = r.try_get<const ObjectGeometry>(pair.CopyEntity);
        if (!geometry || std::ranges::contains(copied, geometry->Entity)) continue;
        if (const auto record = GraphRecord(r, geometry->Entity); record != InvalidOffset) {
            copied.push_back(geometry->Entity);
            records.push_back(record);
        }
    }
}
// Include object references in all nested subgraphs.
bool MapsReference(const state::Registry &r, state::Entity graph, auto &&map) {
    for (const auto node : graph::NodesOf(r, graph)) {
        if (auto *link = r.try_get<const graph::CacheLink>(node); link && std::ranges::any_of(link->ClipOwners, [&](auto owner) { return map(owner) != owner; })) return true;
        bool maps = false;
        graph::VisitKind(r.get<const graph::GraphNode>(node).Kind, [&]<typename K> {
            if constexpr (graph::ObjectInput<K> != nullptr) {
                const auto object = r.get<const K>(node).*graph::ObjectInput<K>;
                maps = map(object) != object;
            } else if constexpr (std::same_as<K, graph::SubgraphNode>) {
                const auto subgraph = graph::UserSubgraph(r.get<const graph::SubgraphNode>(node).SubgraphId);
                maps = subgraph != state::Null && MapsReference(r, subgraph, map);
            }
        });
        if (maps) return true;
    }
    return false;
}
// Duplicate only subgraphs with remapped object references.
void MapReferences(state::Registry &r, state::Entity graph, auto &&map) {
    for (const auto node : graph::NodesOf(r, graph)) {
        if (const auto *link = r.try_get<const graph::CacheLink>(node); link && !link->ClipOwners.empty())
            r.patch<graph::CacheLink>(node, [&](auto &l) {
                for (auto &owner : l.ClipOwners) owner = map(owner);
            });
        graph::VisitKind(r.get<const graph::GraphNode>(node).Kind, [&]<typename K> {
            if constexpr (graph::ObjectInput<K> != nullptr) {
                if (const auto object = r.get<const K>(node).*graph::ObjectInput<K>; map(object) != object) r.patch<K>(node, [&](auto &p) { p.*graph::ObjectInput<K> = map(object); });
            } else if constexpr (std::same_as<K, graph::SubgraphNode>) {
                const auto subgraph = graph::UserSubgraph(r.get<const graph::SubgraphNode>(node).SubgraphId);
                if (subgraph == state::Null || !MapsReference(r, subgraph, map)) return;
                action::nodes::Apply(r, action::nodes::MakeUnique{node});
                MapReferences(r, graph::UserSubgraph(r.get<const graph::SubgraphNode>(node).SubgraphId), map);
            }
        });
    }
}
// Duplicate sorted sources with stored inherited values, remapped references and separate helper geometry.
// Preserve nested Instance definitions and port values and attach unmatched roots under `top` when specified.
std::vector<SourceCopy> CopyObjects(state::Registry &r, std::span<const state::Entity> sources, state::Entity top) {
    std::vector<SourceCopy> copies;
    copies.reserve(sources.size());
    for (const auto source : sources) copies.push_back({source, r.create()});
    const auto map = [&](state::Entity e) { return CopyFor(copies, e); };
    for (const auto &[source, copy] : copies) {
        r.StoreShownValues(copy, source);
        [&]<typename... Ts>(TypeList<Ts...>) { (Copy<Ts>(r, source, copy, map), ...); }(References{});
        [&]<typename... Ts>(TypeList<Ts...>) {
            ([&] {
                if (const auto *value = r.try_get<const Ts>(source)) {
                    Ts mapped = *value;
                    Remap(mapped, map);
                    r.replace<Ts>(copy, std::move(mapped));
                }
            }(),
             ...);
        }(DuplicatedShown{});
        CopyHelperGeometry(r, source, copy);
        if (const auto *instance = r.try_get<const Instance>(source)) r.emplace<Instance>(copy, *instance);
    }
    // Preserve sibling order under copied parents and source entity order under `top`.
    struct Link {
        uint32_t Place, Pair;
        state::Entity Parent;
    };
    std::vector<Link> links;
    std::unordered_map<state::Entity, uint32_t> sibling_place;
    for (uint32_t i = 0; i < copies.size(); ++i) {
        const auto &pair = copies[i];
        const auto source_parent = ParentOrNull(r, pair.SourceEntity), mapped = CopyFor(copies, source_parent);
        if (mapped == source_parent && !r.all_of<ObjectKind>(pair.SourceEntity)) continue;
        if (mapped != source_parent && !sibling_place.contains(pair.SourceEntity)) {
            for (uint32_t place = 0; const auto sibling : Children{&r, source_parent}) sibling_place.emplace(sibling, place++);
        }
        links.push_back({mapped != source_parent ? sibling_place.at(pair.SourceEntity) : i, i, mapped != source_parent ? mapped : top});
    }
    std::ranges::sort(links, {}, [](const Link &link) { return std::pair{link.Place, link.Pair}; });
    for (const auto &link : links) SetParent(r, copies[link.Pair].CopyEntity, link.Parent);
    return copies;
}
// Consume cloned records in AppendGraphRecords order and retain shared geometry and armatures for linked copies.
void OwnResources(state::Registry &r, std::span<const SourceCopy> copies, std::vector<uint32_t>::const_iterator &clone, bool linked) {
    const auto copy_resource = [&](std::vector<SourceCopy> &resources, state::Entity source, auto create) {
        const auto at = std::ranges::lower_bound(resources, source, {}, &SourceCopy::SourceEntity);
        if (at != resources.end() && at->SourceEntity == source) return at->CopyEntity;
        const auto copy = create();
        if (copy != source) resources.insert(at, {source, copy});
        return copy;
    };
    auto &morph_weights = r.Resources.get<GpuBuffers>().MorphWeightBuffer;
    const auto map = [&](state::Entity e) { return CopyFor(copies, e); };
    for (const auto &pair : copies) {
        if (const auto *weights = r.try_get<const MorphWeightRange>(pair.CopyEntity)) r.replace<MorphWeightRange>(pair.CopyEntity, morph_weights.Clone(weights->Weights), weights->Channels);
    }
    std::vector<SourceCopy> geometries, armatures;
    for (const auto &pair : copies) {
        Copy<ObjectMaterialVariants>(r, pair.SourceEntity, pair.CopyEntity, map);
        Copy<usd::ValueClips>(r, pair.SourceEntity, pair.CopyEntity, map);
        if (linked) continue;
        if (const auto *geometry = r.try_get<const ObjectGeometry>(pair.CopyEntity)) {
            const auto mesh = copy_resource(geometries, geometry->Entity, [&] { return GraphRecord(r, geometry->Entity) != InvalidOffset ? action::nodes::CopyGraph(r, geometry->Entity, *clone++) : geometry->Entity; });
            if (mesh != geometry->Entity) r.replace<ObjectGeometry>(pair.CopyEntity, mesh);
        }
        if (const auto *arm = r.try_get<const ArmatureObject>(pair.CopyEntity)) {
            const auto data = arm->Entity;
            const auto copy = copy_resource(armatures, data, [&] {
                const auto copy = r.create();
                r.emplace<Armature>(copy, Armature{r.get<const Armature>(data)});
                return copy;
            });
            r.patch<ArmatureObject>(pair.CopyEntity, [&](auto &v) { v.Entity = copy; });
        }
    }
    for (const auto &pair : copies) {
        if (const auto *collider = r.try_get<const ColliderShape>(pair.CopyEntity); collider && CopyFor(geometries, collider->MeshEntity) != collider->MeshEntity) r.patch<ColliderShape>(pair.CopyEntity, [&](auto &v) { v.MeshEntity = CopyFor(geometries, v.MeshEntity); });
    }
    for (const auto &[_, copied] : geometries) {
        if (r.all_of<graph::GeometryGraph>(copied)) MapReferences(r, copied, map);
    }
    for (const auto &pair : copies) {
        if (const auto *modifier = r.try_get<const ArmatureModifier>(pair.CopyEntity); modifier && CopyFor(armatures, modifier->ArmatureEntity) != modifier->ArmatureEntity) r.patch<ArmatureModifier>(pair.CopyEntity, [&](auto &v) { v.ArmatureEntity = CopyFor(armatures, v.ArmatureEntity); });
        if (const auto *attachment = r.try_get<const BoneAttachment>(pair.CopyEntity); attachment && CopyFor(armatures, attachment->ArmatureEntity) != attachment->ArmatureEntity) r.patch<BoneAttachment>(pair.CopyEntity, [&](auto &v) { v.ArmatureEntity = CopyFor(armatures, v.ArmatureEntity); });
        if (const auto *name = r.try_get<const Name>(pair.CopyEntity)) {
            const std::string stem{NameStem(name->Value)};
            r.remove<Name>(pair.CopyEntity);
            EmplaceUniqueName(r, pair.CopyEntity, stem);
        }
    }
}
// Return the containing subgraph or the root's scene.
state::Entity GraphShowing(const state::Registry &r, state::Entity object) {
    if (const auto holder = SubgraphHolding(r, object); holder != state::Null) return holder;
    const auto *membership = RootMembership(r, object);
    return membership ? membership->Scenes.front() : FrameScene(r);
}
} // namespace

state::Entity MakeInstanceUnique(state::Registry &r, state::Entity instance) {
    if (!r.valid(instance) || !r.all_of<Instance>(instance)) {
        action::Fail(r, "Choose an object with an Instance, placed in a scene");
        return state::Null;
    }
    const auto source = r.get<const Instance>(instance).Primary().Subgraph;
    // Apply promoted field overrides when copying objects and parts.
    std::vector<state::Entity> objects;
    r.get<const Instance>(instance).ForEachPlacement([&](auto graph) { objects.append_range(SubgraphObjects(r, graph)); });
    SortUnique(objects);
    const auto copies = CopyObjects(r, ObjectsWithParts(r, objects), instance);
    ForEachPorted(r, r.get<const Instance>(instance), [&](const graph::PortValue &own, const graph::PromotedField &field, state::TypeId) {
        if (const auto copy = CopyFor(copies, field.Entity); copy != field.Entity) action::StoreField(r, copy, copy, field.Component, field.Offset, own.Value.Words);
    });
    std::vector<uint32_t> records;
    AppendGraphRecords(r, copies, records);
    const auto clones = CloneRecords(r, records);
    auto clone = clones.begin();
    OwnResources(r, copies, clone, false);
    if (r.all_of<ObjectMaterialVariants>(instance)) r.patch<ObjectMaterialVariants>(instance, [&](auto &materials) {
        state::ForEachEntity(materials, [&](auto &entity) { entity = CopyFor(copies, entity); });
    });
    r.remove<Instance>(instance);
    // Promote the copied fields on a new subgraph.
    std::vector<state::Entity> items;
    for (const auto &pair : copies) {
        if (std::ranges::binary_search(objects, pair.SourceEntity)) items.push_back(pair.CopyEntity);
    }
    std::ranges::sort(items);
    auto interface = r.get<const graph::SubgraphInterface>(source);
    std::erase_if(interface.Ports, [&](auto &port) {
        auto *field = std::get_if<graph::PromotedField>(&port.Binding);
        if (!field) return true;
        const auto copy = CopyFor(copies, field->Entity);
        return copy == std::exchange(field->Entity, copy);
    });
    return graph::CreateSubgraphOfItems(r, GraphShowing(r, instance), std::move(items), std::move(interface), NameStem(GetName(r, source)));
}

std::vector<std::vector<state::Entity>> DuplicateObjects(state::Registry &r, std::span<const std::vector<state::Entity>> groups, bool linked) {
    std::vector<std::vector<SourceCopy>> held;
    std::vector<uint32_t> records;
    for (const auto &group : groups) {
        held.push_back(CopyObjects(r, ObjectsWithParts(r, group), state::Null));
        if (!linked) AppendGraphRecords(r, held.back(), records);
    }
    const auto clones = CloneRecords(r, records);
    auto clone = clones.begin();
    std::vector<std::vector<state::Entity>> duplicates;
    for (size_t i = 0; i < groups.size(); ++i) {
        const auto &copies = held[i];
        OwnResources(r, copies, clone, linked);
        const auto root = groups[i].front();
        const auto duplicate = CopyFor(copies, root);

        r.emplace<SceneMembership>(duplicate, std::vector{FrameScene(r)});
        duplicates.push_back(groups[i] | std::views::transform([&](state::Entity e) { return CopyFor(copies, e); }) | std::ranges::to<std::vector>());
    }
    return duplicates;
}
