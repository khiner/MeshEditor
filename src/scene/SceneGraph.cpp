#include "scene/SceneGraph.h"

#include "TransformMath.h"
#include "animation/Clips.h"
#include "armature/ArmatureComponents.h"
#include "graph/Graph.h"
#include "mesh/MeshComponents.h"
#include "render/GpuBuffers.h"
#include "render/RenderChanges.h"
#include "scene/Entity.h"
#include "scene/Instance.h"
#include "scene/SceneChanges.h"

namespace {
// The document stores the root list head.
state::Entity ListHolder(state::Entity parent) { return parent == state::Null ? state::Document : parent; }

state::Entity FirstChildOf(const state::Registry &r, state::Entity parent) {
    const auto *children = r.try_get<const SceneChildren>(parent);
    return children ? children->FirstChild : state::Null;
}

void PatchLinks(state::Registry &r, state::Entity e, auto &&fn) {
    if (r.all_of<SceneChildren>(e)) {
        r.patch<SceneChildren>(e, fn);
    } else {
        SceneChildren links;
        fn(links);
        r.emplace<SceneChildren>(e, links);
    }
}

// The first sibling stores the tail in PrevSibling. A null successor appends.
void LinkBefore(state::Registry &r, state::Entity node, state::Entity parent, state::Entity next) {
    const auto holder = ListHolder(parent);
    const auto first = FirstChildOf(r, holder);
    const auto after = next == state::Null ? first : next;
    const auto prev = after == state::Null ? node : r.get<const SceneChildren>(after).PrevSibling;
    if (next == first) PatchLinks(r, holder, [node](auto &c) { c.FirstChild = node; });
    else r.patch<SceneChildren>(prev, [node](auto &c) { c.NextSibling = node; });
    if (after != state::Null) r.patch<SceneChildren>(after, [node](auto &c) { c.PrevSibling = node; });
    PatchLinks(r, node, [&](auto &c) {
        c.PrevSibling = prev;
        c.NextSibling = next;
    });
    if (parent != state::Null) r.emplace<SceneParent>(node, parent);
}

// Return UINT32_MAX for WorldTransform storage.
// Armature slots store display transforms.
uint32_t WorldSlot(const state::Registry &r, state::Entity e) {
    const auto *render = r.try_get<const RenderInstance>(e);
    return render && !r.all_of<SubElementOf>(e) ? render->BufferIndex : UINT32_MAX;
}

const Transform *WorldTransformAt(const state::Registry &r, state::Entity e, uint32_t slot) {
    if (slot != UINT32_MAX) return r.Resources.get<const GpuBuffers>().Instances.TransformBuffer.GetSpan<Transform>({slot, 1u}).data();
    return r.try_get<const WorldTransform>(e);
}

void SetWorldTransformAt(state::Registry &r, state::Entity e, uint32_t slot, const Transform &world) {
    if (slot != UINT32_MAX) {
        r.Resources.get<GpuBuffers>().Instances.TransformBuffer.GetMutableSpan<Transform>({slot, 1u})[0] = world;
        // Recompose WorldTransform when releasing a slot because only one copy exists.
        r.remove<WorldTransform>(e);
    } else {
        r.emplace_or_replace<WorldTransform>(e, world);
    }
    r.Resources.get<SceneChanges>().WorldTransform.emplace(e);
}
} // namespace

Transform ComposeUnder(const mat4 *parent_world, const Transform &local) { return parent_world ? ToTransform(*parent_world * ToMatrix(local)) : local; }

const Transform *WorldTransformOf(const state::Registry &r, state::Entity e) { return WorldTransformAt(r, e, WorldSlot(r, e)); }
void SetWorldTransform(state::Registry &r, state::Entity e, const Transform &world) { SetWorldTransformAt(r, e, WorldSlot(r, e), world); }

mat4 GetParentDelta(const state::Registry &r, state::Entity e) {
    const auto parent = ParentOrNull(r, e);
    return parent != state::Null ? ToMatrix(*WorldTransformOf(r, parent)) : I4;
}

namespace {
state::Entity NodeEntity(const state::Registry &r, const PlacedEntities &placed, uint32_t placement, uint32_t node) {
    if (node == InvalidOffset) return state::Null;
    const auto &block = r.BlockAt(placed.First);
    return r.BlockEntity(block, node, placement);
}
} // namespace

ChildrenIterator &ChildrenIterator::operator++() {
    if (Current == state::Null) return *this;
    if (const auto at = PlacedAtOf(*R, Current)) {
        Current = NodeEntity(*R, *at->Placed, at->Placement, at->Placed->NextSibling[at->Node]);
        return *this;
    }
    const auto *children = R->try_get<const SceneChildren>(Current);
    Current = children ? children->NextSibling : state::Null;
    return *this;
}

ChildrenIterator Children::begin() const {
    if (const auto at = PlacedAtOf(*R, ParentEntity)) return {R, NodeEntity(*R, *at->Placed, at->Placement, at->Placed->FirstChild[at->Node])};
    return {R, FirstChildOf(*R, ListHolder(ParentEntity))};
}

std::vector<uint32_t> SceneOrder(const state::Registry &r) {
    std::vector<uint32_t> order(r.DocumentCapacity(), UINT32_MAX);
    uint32_t place = 0;
    const auto walk = [&](this const auto &self, state::Entity parent) -> void {
        for (const auto child : Children{&r, parent}) {
            order[state::Index(child)] = place++;
            self(child);
        }
    };
    walk(state::Null);
    return order;
}

state::Entity ParentOrNull(const state::Registry &r, state::Entity e) {
    if (const auto at = PlacedAtOf(r, e)) {
        // Attach placed children to the corresponding parent entity, roots to the block owner and unparented parts to no entity.
        const auto &node = at->Placed->Nodes[at->Node];
        if (node.Parent != InvalidOffset) return NodeEntity(r, *at->Placed, at->Placement, node.Parent);
        return UnderObject(r, node) ? at->Owner : state::Null;
    }
    const auto *parent = r.try_get<const SceneParent>(e);
    return parent ? parent->Parent : state::Null;
}

state::Entity MembershipRoot(const state::Registry &r, state::Entity node) {
    for (auto e = node; e != state::Null;) {
        if (const auto parent = ParentOrNull(r, e); parent != state::Null) e = parent;
        else if (r.all_of<SceneMembership>(e)) return e;
        else if (const auto *sub = r.try_get<const SubElementOf>(e)) e = sub->Parent;
        else return state::Null;
    }
    return state::Null;
}

const SceneMembership *RootMembership(const state::Registry &r, state::Entity node) {
    const auto root = MembershipRoot(r, node);
    return root != state::Null ? r.try_get<const SceneMembership>(root) : nullptr;
}

bool InScene(const state::Registry &r, state::Entity node, state::Entity scene) {
    const auto *membership = RootMembership(r, node);
    return membership && std::ranges::contains(membership->Scenes, scene);
}

const Transform *ComposedLocal(const state::Registry &r, state::Entity e) {
    if (const auto at = state::IsDerived(e) ? PlacedAtOf(r, e) : std::nullopt; at && at->Placed->Nodes[at->Node].At != InvalidOffset) {
        const auto &node = at->Placed->Nodes[at->Node];
        return &PlacementsOf(r, node.Source)->Transforms[node.At == OwnPlacement ? at->Placement : node.At];
    }
    if (const auto *posed = r.try_get<const PosedLocal>(e)) return &posed->Value;
    return r.try_get<const Transform>(e);
}

void CommitEditedLocal(state::Registry &r, state::Entity e, const Transform &edited) {
    if (!r.all_of<Transform>(e)) return;
    const auto *pose = r.try_get<const PosedLocal>(e);
    if (!pose) {
        r.replace<Transform>(e, edited);
        return;
    }
    const auto previous = pose->Value;
    const auto posed = animation::PosedTransformComponents(r, e);
    uint32_t changed = 0;
    if (previous.P != edited.P) changed |= animation::TranslationBit;
    if (previous.R != edited.R) changed |= animation::RotationBit;
    if (previous.S != edited.S) changed |= animation::ScaleBit;
    changed &= posed;
    if (changed) {
        if (const auto *pending = r.try_get<const UnkeyedPose>(e)) changed |= pending->Components;
        r.emplace_or_replace<UnkeyedPose>(e, UnkeyedPose{edited, changed});
    }
    r.patch<Transform>(e, [&](Transform &t) {
        if (!(posed & animation::TranslationBit)) t.P = edited.P;
        if (!(posed & animation::RotationBit)) t.R = edited.R;
        if (!(posed & animation::ScaleBit)) t.S = edited.S;
    });
}

Transform ComposeTransform(const state::Registry &r, state::Entity e, state::Entity frame, std::span<const state::Entity> owned) {
    if (e == frame) return {};
    if (ContainsInIndexOrder(owned, e)) return *WorldTransformOf(r, e);
    const auto parent = ParentOrNull(r, e);
    const auto &local = *ComposedLocal(r, e);
    if (parent == frame) return local;
    const auto parent_transform = ToMatrix(ComposeTransform(r, parent, frame, owned));
    return ComposeUnder(&parent_transform, local);
}

namespace {
// Compose marked nodes and descendants in parent order for each placement and preserve owned subtrees.
// Reuse source transforms and poses in the absence of local overrides.
// Read unchanged ancestors from stored world transforms or reconstruct them from local values.
void ComposeBlock(state::Registry &r, state::Entity object, std::vector<uint8_t> dirty, std::span<const state::Entity> owned, std::span<const Transform> sampled = {}, std::span<Transform> output = {}) {
    const auto &placed = r.get<const PlacedEntities>(object);
    const auto &block = r.BlockAt(placed.First);
    const auto nodes = std::span{placed.Nodes};
    const auto n = uint32_t(nodes.size());
    std::vector<uint8_t> above(n, 0u);
    for (uint32_t k = 0; k < n; ++k) {
        if (nodes[k].Parent != InvalidOffset && dirty[nodes[k].Parent]) dirty[k] = 1u;
    }
    for (uint32_t k = n; k-- > 0;) {
        if ((dirty[k] || above[k]) && nodes[k].Parent != InvalidOffset && !dirty[nodes[k].Parent]) above[nodes[k].Parent] = 1u;
    }
    struct Context {
        std::span<const Transform> Placements{};
        const Transform *Local{};
        uint32_t Slot{InvalidOffset};
        bool OwnLocal{}, Owned{}, UnderObject{}, Exact{};
    };
    const auto &posed = r.storage<PosedLocal>(), &locals = r.storage<Transform>(), &instances = r.storage<RenderInstance>();
    std::vector<Context> context(n);
    for (uint32_t k = 0; k < n; ++k) {
        if (!dirty[k] && !above[k]) continue;
        const auto &node = nodes[k];
        auto &at = context[k];
        const auto first = r.BlockEntity(block, k, 0);
        const auto run = block.First + block.Offset(k, 0);
        if (node.At != InvalidOffset) at.Placements = node.At == OwnPlacement && !sampled.empty() ? sampled : std::span<const Transform>{PlacementsOf(r, node.Source)->Transforms};
        else at.Local = ComposedLocal(r, node.Source);
        at.OwnLocal = node.At == InvalidOffset && (state::RunStores(posed, run, block.Count) || state::RunStores(locals, run, block.Count));
        const auto held = std::ranges::lower_bound(owned, state::Index(first), {}, state::Index);
        at.Owned = held != owned.end() && state::Index(*held) <= state::Index(r.BlockEntity(block, k, block.Count - 1u));
        if (const auto *ri = instances.at<const RenderInstance>(first); ri && !r.all_of<SubElementOf>(first)) at.Slot = ri->BufferIndex;
        at.UnderObject = UnderObject(r, node);
        // Mark individual writes when composition differs across placements.
        at.Exact = at.OwnLocal || at.Owned || (node.Parent != InvalidOffset && context[node.Parent].Exact);
    }
    const auto *object_world = WorldTransformOf(r, object);
    const auto object_matrix = ToMatrix(object_world ? *object_world : ComposeTransform(r, object, state::Null, owned));
    const auto transforms = output.empty() ? r.Resources.get<GpuBuffers>().Instances.GetMutableTransforms() : output;
    auto &worlds = r.storage<WorldTransform>();
    auto &moved = r.Resources.get<SceneChanges>().WorldTransform;
    std::vector<mat4> matrices(n);
    std::vector<uint8_t> skipped(n, 0u), written(n, 0u);
    for (uint32_t p = 0; p < block.Count; ++p) {
        for (uint32_t k = 0; k < n; ++k) {
            if (!dirty[k] && !above[k]) continue;
            const auto &node = nodes[k];
            const auto &at = context[k];
            skipped[k] = node.Parent != InvalidOffset && skipped[node.Parent];
            if (skipped[k]) continue;
            const auto e = r.BlockEntity(block, k, p);
            const mat4 *parent = node.Parent != InvalidOffset ? &matrices[node.Parent] : at.UnderObject ? &object_matrix :
                                                                                                          nullptr;
            const auto *local = !at.Placements.empty() ? &at.Placements[node.At == OwnPlacement ? p : node.At] : at.OwnLocal ? ComposedLocal(r, e) :
                                                                                                                               at.Local;
            if (!dirty[k]) {
                const auto *stored = at.Slot != InvalidOffset ? &transforms[at.Slot + p] : static_cast<const Transform *>(worlds.at<const WorldTransform>(e));
                if (stored) matrices[k] = ToMatrix(*stored);
                else if (local) matrices[k] = ToMatrix(ComposeUnder(parent, *local));
                else skipped[k] = 1u;
                continue;
            }
            if (!local || (at.Owned && ContainsInIndexOrder(owned, e))) {
                skipped[k] = 1u;
                continue;
            }
            const auto world = ComposeUnder(parent, *local);
            matrices[k] = ToMatrix(world);
            if (at.Slot != InvalidOffset) transforms[at.Slot + p] = world;
            if (!output.empty()) continue;
            if (at.Slot == InvalidOffset) {
                if (auto *stored = worlds.at<WorldTransform>(e)) *stored = world;
                else ::new (worlds.insert(e)) WorldTransform{world};
            }
            if (at.Exact) moved.emplace(e);
            else written[k] = 1u;
        }
    }
    for (uint32_t k = 0; k < n; ++k) {
        if (written[k]) state::ForEachRunPage(block.First + block.Offset(k, 0), block.Count, [&](uint32_t page, uint32_t mask) { moved.Mark(page, mask); });
    }
}
} // namespace

void ComposePlacementPose(state::Registry &r, state::Entity object, std::span<const Transform> placements, std::span<Transform> output) {
    const auto &placed = r.get<const PlacedEntities>(object);
    if (placements.empty() || output.empty() || r.BlockAt(placed.First).Count != placements.size()) return;
    ComposeBlock(r, object, std::vector<uint8_t>(placed.Nodes.size(), 1), {}, placements, output);
}

void RecomputeWorldTransforms(state::Registry &r, std::span<const state::Entity> roots, std::span<const state::Entity> owned, std::span<const state::Entity> held, const state::DirtySet *placed_roots) {
    // Compose document entities before placement blocks and update placed bones individually afterward.
    std::map<state::Entity, std::vector<uint8_t>> blocks;
    const auto mark = [&](const state::Block &block, uint32_t node) {
        auto &dirty = blocks[block.Owner];
        dirty.resize(block.Bases.size());
        dirty[node] = 1u;
    };
    std::vector<state::Entity> documents, bones;
    for (const auto root : roots) {
        if (!state::IsDerived(root)) documents.push_back(root);
        else if (r.all_of<BoneIndex>(root)) bones.push_back(root);
        else if (const auto *block = r.valid(root) ? r.BlockOf(root) : nullptr) mark(*block, (state::EntitySlot(root) - block->First) / block->Count);
    }
    if (placed_roots) {
        // Convert page marks to block node indices using contiguous ranges.
        state::ForEachMarkedBlock(r, *placed_roots, [&](const state::Block &block, uint32_t page, uint32_t mask) {
            const auto first = state::KindSlot(page * state::IndexPage), from = first + uint32_t(std::countr_zero(mask)) - block.First, to = first + state::IndexPage - uint32_t(std::countl_zero(mask)) - block.First;
            for (auto node = from / block.Count; node * block.Count < to; ++node) {
                const auto run_from = std::max(from, node * block.Count), run_to = std::min(to, (node + 1u) * block.Count);
                if ((mask & state::PageBits(block.First + run_from - first, run_to - run_from)) && !r.all_of<BoneIndex>(r.BlockEntity(block, node, 0))) mark(block, node);
            }
        });
    }
    // Process shallower roots first so parents are current for dirty descendants.
    struct Root {
        uint32_t Depth;
        state::Entity Entity;
    };
    static constexpr uint32_t NoParent{UINT32_MAX};
    struct Pending {
        state::Entity Entity;
        uint32_t ParentMatrix;
    };
    std::vector<Pending> pending;
    std::vector<mat4> matrices;
    std::vector<Root> ordered;
    const auto &placed = r.Resources.get<const RenderChanges>().InstanceCreated;
    // Recompose the whole block when its owner moves.
    const auto walk = [&](std::span<const state::Entity> walked) {
        ordered.clear();
        for (const auto root : walked) {
            if (ContainsInIndexOrder(owned, root)) continue;
            uint32_t depth = 0;
            for (auto parent = ParentOrNull(r, root); parent != state::Null; parent = ParentOrNull(r, parent)) ++depth;
            ordered.emplace_back(depth, root);
        }
        std::ranges::sort(ordered, {}, [](const auto &root) { return std::pair{root.Depth, state::Index(root.Entity)}; });
        for (const auto &[_, root] : ordered) {
            matrices.clear();
            const auto parent = ParentOrNull(r, root);
            if (parent != state::Null) {
                const auto *parent_world = WorldTransformOf(r, parent);
                matrices.push_back(ToMatrix(parent_world ? *parent_world : ComposeTransform(r, parent, state::Null, owned)));
            }
            pending.push_back({root, parent != state::Null ? 0u : NoParent});
            while (!pending.empty()) {
                const auto [e, parent_matrix] = pending.back();
                pending.pop_back();
                const auto *local = ComposedLocal(r, e);
                if (!local) continue;
                const auto world = ComposeUnder(parent_matrix == NoParent ? nullptr : &matrices[parent_matrix], *local);
                // Skip unchanged subtrees but always initialize new placements.
                const auto slot = WorldSlot(r, e);
                if (const auto *current = placed.contains(e) ? nullptr : WorldTransformAt(r, e, slot); current && *current == world) continue;
                SetWorldTransformAt(r, e, slot, world);
                if (!state::IsDerived(e) && r.all_of<PlacedEntities>(e)) blocks[e].assign(r.BlockAt(r.get<const PlacedEntities>(e).First).Bases.size(), 1u);
                const Children children{&r, e};
                if (ContainsInIndexOrder(held, e) || children.begin() == children.end()) continue;
                matrices.push_back(ToMatrix(world));
                const auto matrix = uint32_t(matrices.size() - 1);
                for (const auto child : children) {
                    if (!ContainsInIndexOrder(owned, child)) pending.push_back({child, matrix});
                }
            }
        }
    };
    walk(documents);
    for (auto &[object, dirty] : blocks) {
        if (r.valid(object) && r.all_of<PlacedEntities>(object)) ComposeBlock(r, object, std::move(dirty), owned);
    }
    walk(bones);
}

void Unlink(state::Registry &r, state::Entity node) {
    const auto *links = r.try_get<const SceneChildren>(node);
    if (!links || links->PrevSibling == state::Null) return;
    const auto prev = links->PrevSibling, next = links->NextSibling;
    const auto holder = ListHolder(ParentOrNull(r, node));
    const auto first = FirstChildOf(r, holder);
    if (node == first) {
        r.patch<SceneChildren>(holder, [next](auto &c) { c.FirstChild = next; });
        if (next != state::Null) r.patch<SceneChildren>(next, [prev](auto &c) { c.PrevSibling = prev; });
    } else {
        r.patch<SceneChildren>(prev, [next](auto &c) { c.NextSibling = next; });
        r.patch<SceneChildren>(next != state::Null ? next : first, [prev](auto &c) { c.PrevSibling = prev; });
    }
    r.patch<SceneChildren>(node, [](auto &c) { c.NextSibling = c.PrevSibling = state::Null; });
    r.remove<SceneParent>(node);
}

void MoveBefore(state::Registry &r, state::Entity node, state::Entity sibling) {
    const auto parent = ParentOrNull(r, node);
    if (node == sibling || parent != ParentOrNull(r, sibling)) return;
    Unlink(r, node);
    LinkBefore(r, node, parent, sibling);
}

void SetParent(state::Registry &r, state::Entity child, state::Entity parent) {
    // Inherit the former root's scenes when detaching a node.
    const auto *membership = parent == state::Null && r.all_of<SceneParent>(child) ? RootMembership(r, child) : nullptr;
    auto scenes = membership ? std::optional{*membership} : std::nullopt;
    Unlink(r, child);
    LinkBefore(r, child, parent, state::Null);
    if (scenes) r.emplace<SceneMembership>(child, std::move(*scenes));
    else if (parent != state::Null) r.remove<SceneMembership>(child);
}

bool SetParentKeepWorld(state::Registry &r, std::span<const state::Entity> children, state::Entity parent, std::span<const state::Entity> owned) {
    std::vector<state::Entity> lineage;
    for (auto e = parent; e != state::Null; e = ParentOrNull(r, e)) lineage.push_back(e);
    bool looped = false;
    std::vector<state::Entity> linked;
    linked.reserve(children.size());
    for (const auto child : children) {
        if (std::ranges::contains(lineage, child)) looped |= child != parent;
        else linked.push_back(child);
    }
    if (linked.empty()) return looped;

    const auto parent_world_inv = Inverse(ToMatrix(ComposeTransform(r, parent, state::Null, owned)));
    std::vector<Transform> locals;
    locals.reserve(linked.size());
    for (const auto child : linked) locals.push_back(ToTransform(parent_world_inv * ToMatrix(ComposeTransform(r, child, state::Null, owned))));
    for (size_t i = 0; i < linked.size(); ++i) {
        SetParent(r, linked[i], parent);
        r.emplace_or_replace<Transform>(linked[i], locals[i]);
    }
    return looped;
}
