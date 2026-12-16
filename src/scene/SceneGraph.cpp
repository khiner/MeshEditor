#include "scene/SceneGraph.h"

#include "TransformMath.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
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

const Affine *WorldTransformAt(const state::Registry &r, state::Entity e, uint32_t slot) {
    if (slot != UINT32_MAX) return r.Resources.get<const GpuBuffers>().Instances.TransformBuffer.GetSpan<Affine>({slot, 1u}).data();
    return r.try_get<const WorldTransform>(e);
}

const Affine *SetWorldTransformAt(state::Registry &r, state::Entity e, uint32_t slot, const Affine &world) {
    r.Resources.get<SceneChanges>().WorldTransform.emplace(e);
    if (slot == UINT32_MAX) return &r.emplace_or_replace<WorldTransform>(e, world);
    // Recompose WorldTransform when releasing a slot because only one copy exists.
    r.remove<WorldTransform>(e);
    auto *stored = r.Resources.get<GpuBuffers>().Instances.TransformBuffer.GetMutableSpan<Affine>({slot, 1u}).data();
    *stored = world;
    return stored;
}
} // namespace

const Affine *WorldTransformOf(const state::Registry &r, state::Entity e) { return WorldTransformAt(r, e, WorldSlot(r, e)); }
void SetWorldTransform(state::Registry &r, state::Entity e, const Affine &world) { SetWorldTransformAt(r, e, WorldSlot(r, e), world); }

Affine ParentWorld(const state::Registry &r, state::Entity e) {
    const auto parent = TransformParent(r, e);
    return parent != state::Null ? *WorldTransformOf(r, parent) : Affine{};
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

const Transform *ComposedLocal(const state::Registry &r, state::Entity e, LocalPose mode) {
    if (const auto at = state::IsDerived(e) ? PlacedAtOf(r, e) : std::nullopt; at && at->Placed->Nodes[at->Node].At != InvalidOffset) {
        const auto &node = at->Placed->Nodes[at->Node];
        return &PlacementsOf(r, node.Source)->Transforms[node.At == OwnPlacement ? at->Placement : node.At];
    }
    if (mode == LocalPose::Evaluated) {
        auto source = e;
        if (state::IsDerived(e) && !r.stores<Transform>(e)) {
            if (r.all_of<BoneIndex>(e))
                if (auto *pose = r.try_get<const PosedLocal>(e)) return &pose->Value;
            source = r.BaseOf(e);
        }
        if (source != state::Null)
            if (auto *pose = r.try_get<const PosedLocal>(source)) return &pose->Value;
    }
    return r.try_get<const Transform>(e);
}

// A reset cuts namespace ancestry inside the prototype. A point placement still supplies its external frame.
static uint32_t PlacementFrame(std::span<const PlacedNode> nodes, const PlacedNode &node) {
    for (auto k = node.Placer; k != InvalidOffset; k = nodes[k].Placer)
        if (nodes[k].At != InvalidOffset) return k;
    return InvalidOffset;
}
state::Entity TransformParent(const state::Registry &r, state::Entity e) {
    if (!r.all_of<ResetTransform>(e)) return ParentOrNull(r, e);
    if (const auto at = PlacedAtOf(r, e)) {
        const auto &nodes = at->Placed->Nodes;
        if (nodes[at->Node].At != InvalidOffset) return ParentOrNull(r, e);
        const auto k = PlacementFrame(nodes, nodes[at->Node]);
        if (k != InvalidOffset) return NodeEntity(r, *at->Placed, at->Placement, k);
    }
    return state::Null;
}
std::optional<Affine> LocalAffine(const state::Registry &r, state::Entity e, LocalPose mode) {
    const auto *local = ComposedLocal(r, e, mode);
    if (!local) return {};
    const auto trs = ToAffine(*local);
    const auto *stack = r.try_get<const TransformStack>(e);
    if (!stack) return trs;
    if (mode == LocalPose::Evaluated)
        if (auto *pose = r.try_get<const StackPose>(state::IsDerived(e) ? r.BaseOf(e) : e)) return pose->Value * trs;
    return EvaluateStack(*stack).Value * trs;
}

void CommitEditedLocal(state::Registry &r, state::Entity e, const Transform &edited) {
    if (!r.all_of<Transform>(e)) return;
    const auto *pose = r.try_get<const PosedLocal>(e);
    if (!pose) {
        r.replace<Transform>(e, edited);
        return;
    }
    const auto *clip = animation::ActiveClip(r, e);
    auto &rest = r.edit<Transform>(e);
    const auto update = [&]<auto M>() {
        if (pose->Value.*M == edited.*M) return;
        const auto target = animation::Target<M>();
        if (clip && clip->Find(target)) {
            double values[4];
            for (unsigned i = 0; i < target.Count; ++i) values[i] = (edited.*M)[i];
            SetUnkeyed(r, e, target.Offset, std::span{values}.first(target.Count));
        } else rest.*M = edited.*M;
    };
    update.template operator()<&Transform::P>();
    update.template operator()<&Transform::R>();
    update.template operator()<&Transform::S>();
    r.patch<Transform>(e);
}

Affine ComposeTransform(const state::Registry &r, state::Entity e, state::Entity frame, std::span<const state::Entity> owned, LocalPose mode) {
    if (e == frame) return {};
    if (ContainsInIndexOrder(owned, e)) return *WorldTransformOf(r, e);
    const auto parent = TransformParent(r, e);
    const auto local = LocalAffine(r, e, mode).value_or(Affine{});
    if (parent == frame || parent == state::Null) return local;
    return ComposeTransform(r, parent, frame, owned, mode) * local;
}

namespace {
// Compose marked nodes and descendants in parent order for each placement and preserve owned subtrees.
// Reuse source transforms and poses in the absence of local overrides.
// Read unchanged ancestors from stored world transforms or reconstruct them from local values.
void ComposeBlock(state::Registry &r, state::Entity object, std::vector<uint8_t> dirty, std::span<const state::Entity> owned, std::span<const Transform> sampled = {}, std::span<Affine> output = {}, const state::IndexSet *subset = nullptr) {
    const auto &placed = r.get<const PlacedEntities>(object);
    const auto &block = r.BlockAt(placed.First);
    const auto nodes = std::span{placed.Nodes};
    const auto n = uint32_t(nodes.size());
    struct Context {
        std::span<const Transform> Placements{};
        std::optional<Affine> Local, World;
        uint32_t Parent{InvalidOffset};
        uint32_t Slot{InvalidOffset};
        bool OwnLocal{}, Owned{}, UnderObject{}, Exact{}, Above{}, Written{};
    };
    const auto &posed = r.storage<PosedLocal>(), &locals = r.storage<Transform>();
    std::vector<Context> context(n);
    for (uint32_t k = 0; k < n; ++k) {
        const auto &node = nodes[k];
        const bool reset = node.At == InvalidOffset && r.all_of<ResetTransform>(node.Source);
        const auto parent = context[k].Parent = reset ? PlacementFrame(nodes, node) : node.Parent;
        context[k].UnderObject = !reset && UnderObject(r, node);
        if (parent != InvalidOffset && dirty[parent]) dirty[k] = 1u;
    }
    for (uint32_t k = n; k-- > 0;) {
        const auto parent = context[k].Parent;
        if ((dirty[k] || context[k].Above) && parent != InvalidOffset && !dirty[parent]) context[parent].Above = true;
    }
    for (uint32_t k = 0; k < n; ++k) {
        if (!dirty[k] && !context[k].Above) continue;
        const auto &node = nodes[k];
        auto &at = context[k];
        const auto first = r.BlockEntity(block, k, 0);
        const auto run = block.First + block.Offset(k, 0);
        if (node.At != InvalidOffset) at.Placements = node.At == OwnPlacement && !sampled.empty() ? sampled : std::span<const Transform>{PlacementsOf(r, node.Source)->Transforms};
        else at.Local = LocalAffine(r, node.Source);
        at.OwnLocal = node.At == InvalidOffset && (state::RunStores(posed, run, block.Count) || state::RunStores(locals, run, block.Count));
        const auto held = std::ranges::lower_bound(owned, state::Index(first), {}, state::Index);
        at.Owned = held != owned.end() && state::Index(*held) <= state::Index(r.BlockEntity(block, k, block.Count - 1u));
        at.Slot = WorldSlot(r, first);
        // Mark individual writes when composition differs across placements.
        at.Exact = subset || at.OwnLocal || at.Owned || (at.Parent != InvalidOffset && context[at.Parent].Exact);
    }
    const auto *object_world = WorldTransformOf(r, object);
    const auto object_matrix = object_world ? *object_world : ComposeTransform(r, object, state::Null, owned);
    const auto transforms = output.empty() ? r.Resources.get<GpuBuffers>().Instances.GetMutableTransforms() : output;
    auto &worlds = r.storage<WorldTransform>();
    auto &moved = r.Resources.get<SceneChanges>().WorldTransform;
    const auto compose = [&](uint32_t p) {
        for (uint32_t k = 0; k < n; ++k) {
            if (!dirty[k] && !context[k].Above) continue;
            const auto &node = nodes[k];
            auto &at = context[k];
            at.World.reset();
            const Affine *parent = at.UnderObject ? &object_matrix : nullptr;
            if (at.Parent != InvalidOffset) {
                if (!context[at.Parent].World) continue;
                parent = &*context[at.Parent].World;
            }
            const auto e = r.BlockEntity(block, k, p);
            if (!dirty[k]) {
                const auto *stored = at.Slot != InvalidOffset ? &transforms[at.Slot + p] : static_cast<const Affine *>(worlds.at<const WorldTransform>(e));
                if (stored) {
                    at.World = *stored;
                    continue;
                }
            } else if (at.Owned && ContainsInIndexOrder(owned, e)) continue;
            auto local = at.Local;
            if (!at.Placements.empty()) local = ToAffine(at.Placements[node.At == OwnPlacement ? p : node.At]);
            else if (at.OwnLocal) local = LocalAffine(r, e);
            if (!local) continue;
            const auto &world = at.World.emplace(parent ? *parent * *local : *local);
            if (!dirty[k]) continue;
            if (at.Slot != InvalidOffset) transforms[at.Slot + p] = world;
            if (!output.empty()) continue;
            if (at.Slot == InvalidOffset) {
                if (auto *stored = worlds.at<WorldTransform>(e)) *stored = world;
                else ::new (worlds.insert(e)) WorldTransform{world};
            }
            if (at.Exact) moved.emplace(e);
            else at.Written = true;
        }
    };
    if (subset) subset->ForEachPage(~uint64_t{}, [&](uint32_t page, uint32_t mask) {
        for (; mask; mask &= mask - 1) compose(page * state::IndexPage + std::countr_zero(mask));
    });
    else
        for (uint32_t p = 0; p < block.Count; ++p) compose(p);
    for (uint32_t k = 0; k < n; ++k) {
        if (context[k].Written) state::ForEachRunPage(block.First + block.Offset(k, 0), block.Count, [&](uint32_t page, uint32_t mask) { moved.Mark(page, mask); });
    }
}
} // namespace

void ComposePlacementPose(state::Registry &r, state::Entity object, std::span<const Transform> placements, std::span<Affine> output) {
    const auto &placed = r.get<const PlacedEntities>(object);
    if (placements.empty() || output.empty() || r.BlockAt(placed.First).Count != placements.size()) return;
    ComposeBlock(r, object, std::vector<uint8_t>(placed.Nodes.size(), 1), {}, placements, output);
}

void RecomputeWorldTransforms(state::Registry &r, std::span<const state::Entity> roots, std::span<const state::Entity> owned, std::span<const state::Entity> held, const state::DirtySet *placed_roots) {
    // Compose document entities before placement blocks and update placed bones individually afterward.
    struct BlockWork {
        std::vector<uint8_t> Nodes;
        state::IndexSet Subset;
        bool Full{};
    };
    std::map<state::Entity, BlockWork> blocks;
    const auto mark = [&](const state::Block &block, uint32_t node, uint32_t begin = InvalidOffset, uint32_t bits = 0) {
        auto &work = blocks[block.Owner];
        work.Nodes.resize(block.Bases.size());
        work.Nodes[node] = 1u;
        if (begin == InvalidOffset || block.Count == 1) work.Full = true;
        if (work.Full) return;
        const auto page = begin / state::IndexPage, shift = begin % state::IndexPage;
        work.Subset.Mark(page, bits << shift);
        if (shift) work.Subset.Mark(page + 1, bits >> (state::IndexPage - shift));
        work.Full = work.Subset.size() == block.Count;
    };
    std::vector<state::Entity> documents, bones;
    for (const auto root : roots) {
        if (!state::IsDerived(root)) {
            documents.push_back(root);
            if (const auto *places = r.Places.at<const std::vector<state::Place>>(root))
                for (auto [first, node] : *places) mark(r.BlockAt(first), node);
        } else if (r.all_of<BoneIndex>(root)) bones.push_back(root);
        else if (const auto *block = r.valid(root) ? r.BlockOf(root) : nullptr) {
            const auto offset = state::EntitySlot(root) - block->First;
            mark(*block, offset / block->Count, offset % block->Count, 1u);
        }
    }
    if (placed_roots) {
        // Convert page marks to block node indices using contiguous ranges.
        state::ForEachMarkedBlock(r, *placed_roots, [&](const state::Block &block, uint32_t page, uint32_t mask) {
            const auto first = state::KindSlot(page * state::IndexPage), from = first + uint32_t(std::countr_zero(mask)) - block.First, to = first + state::IndexPage - uint32_t(std::countl_zero(mask)) - block.First;
            for (auto node = from / block.Count; node * block.Count < to; ++node) {
                const auto run_from = std::max(from, node * block.Count), run_to = std::min(to, (node + 1u) * block.Count);
                const auto start = block.First + run_from - first;
                const auto bits = (mask & state::PageBits(start, run_to - run_from)) >> start;
                if (bits && !r.all_of<BoneIndex>(r.BlockEntity(block, node, 0))) mark(block, node, run_from - node * block.Count, bits);
            }
        });
    }
    // Cache each ancestor path once so chains of animated parents cost linear work.
    // Registry pages and UMA slots stay in place for the duration of this walk.
    std::vector<std::pair<state::Entity, const Affine *>> pending;
    const auto &placed = r.Resources.get<const RenderChanges>().InstanceCreated;
    const auto walk = [&](std::span<const state::Entity> walked) {
        if (walked.empty()) return;
        state::IndexSet dirty, visited;
        for (auto e : walked) dirty.emplace(e);
        const auto update = [&](state::Entity root) {
            if (!dirty.contains_index(state::Index(root))) return;
            const auto parent = TransformParent(r, root);
            const auto *initial = parent == state::Null ? nullptr : WorldTransformOf(r, parent);
            Affine fallback;
            if (parent != state::Null && !initial) {
                fallback = ComposeTransform(r, parent, state::Null, owned);
                initial = &fallback;
            }
            pending.emplace_back(root, initial);
            while (!pending.empty()) {
                const auto [e, parent_world] = pending.back();
                pending.pop_back();
                dirty.erase(e);
                const auto local = LocalAffine(r, e);
                if (!local) continue;
                const auto world = parent_world ? *parent_world * *local : *local;
                // Skip unchanged subtrees but always initialize new placements.
                const auto slot = WorldSlot(r, e);
                if (const auto *current = placed.contains(e) ? nullptr : WorldTransformAt(r, e, slot); current && *current == world) continue;
                const auto *stored = SetWorldTransformAt(r, e, slot, world);
                if (!state::IsDerived(e) && r.all_of<PlacedEntities>(e)) {
                    auto &work = blocks[e];
                    work.Full = true;
                    work.Nodes.assign(r.get<const PlacedEntities>(e).Nodes.size(), 1u);
                }
                if (ContainsInIndexOrder(held, e)) continue;
                for (const auto child : Children{&r, e}) {
                    if (!r.all_of<ResetTransform>(child) && !ContainsInIndexOrder(owned, child)) pending.emplace_back(child, stored);
                }
            }
        };
        std::vector<state::Entity> path;
        for (auto root : walked) {
            path.clear();
            for (auto e = root; e != state::Null && !visited.contains_index(state::Index(e)); e = TransformParent(r, e)) {
                visited.emplace(e);
                if (dirty.contains_index(state::Index(e)) && !ContainsInIndexOrder(owned, e)) path.push_back(e);
            }
            for (auto e : path | std::views::reverse) update(e);
        }
    };
    walk(documents);
    for (auto &[object, work] : blocks) {
        if (r.valid(object) && r.all_of<PlacedEntities>(object)) ComposeBlock(r, object, std::move(work.Nodes), owned, {}, {}, work.Full ? nullptr : &work.Subset);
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
    // Capture every offset before relinking, even when both a parent and its child are selected.
    std::vector<std::pair<state::Entity, Affine>> linked;
    linked.reserve(children.size());
    const auto world = ComposeTransform(r, parent, state::Null, owned);
    const auto inv = Invertible(world) ? std::optional{Inverse(world)} : std::nullopt;
    for (auto e : children) {
        if (std::ranges::contains(lineage, e)) looped |= e != parent;
        else if (r.all_of<ResetTransform>(e)) linked.emplace_back(e, Affine{});
        else if (!inv) return true;
        else linked.emplace_back(e, *inv * ComposeTransform(r, TransformParent(r, e), state::Null, owned));
    }
    for (const auto &[e, offset] : linked) {
        SetParent(r, e, parent);
        OffsetLocal(r, e, offset, 0, {}, true);
    }
    return looped;
}
