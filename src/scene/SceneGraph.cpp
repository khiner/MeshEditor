#include "scene/SceneGraph.h"

#include "TransformMath.h"
#include "animation/Clips.h"
#include "mesh/MeshComponents.h"
#include "render/GpuBuffers.h"
#include "render/RenderChanges.h"
#include "scene/Entity.h"
#include "scene/SceneChanges.h"

namespace {
// The entity holding the head of the parent's children: the parent, or the document for the roots.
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

// Links the node, which is in no sibling list, last among the parent's children, or last among the roots for a null parent.
void LinkLast(state::Registry &r, state::Entity node, state::Entity parent) {
    const auto holder = ListHolder(parent);
    const auto first = FirstChildOf(r, holder);
    if (first == state::Null) {
        PatchLinks(r, holder, [node](auto &c) { c.FirstChild = node; });
        PatchLinks(r, node, [node](auto &c) { c.PrevSibling = node; });
    } else {
        const auto last = r.get<const SceneChildren>(first).PrevSibling;
        r.patch<SceneChildren>(last, [node](auto &c) { c.NextSibling = node; });
        r.patch<SceneChildren>(first, [node](auto &c) { c.PrevSibling = node; });
        PatchLinks(r, node, [last](auto &c) { c.PrevSibling = last; });
    }
    if (parent != state::Null) r.emplace<SceneParent>(node, parent);
}

// The world transform of a node with the local transform under the parent's world matrix, or the local transform itself at a root.
Transform ComposeUnder(const mat4 *parent_world, const Transform &local) { return parent_world ? ToTransform(*parent_world * ToMatrix(local)) : local; }

// Return the node's transform slot, or UINT32_MAX when WorldTransform stores it.
// An armature part's slot contains its display transform.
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
        // A node with a slot keeps no WorldTransform, so a node whose world moves back to WorldTransform composes it afresh.
        r.remove<WorldTransform>(e);
    } else {
        r.emplace_or_replace<WorldTransform>(e, world);
    }
    r.Resources.get<SceneChanges>().WorldTransform.emplace(e);
}
} // namespace

const Transform *WorldTransformOf(const state::Registry &r, state::Entity e) { return WorldTransformAt(r, e, WorldSlot(r, e)); }
void SetWorldTransform(state::Registry &r, state::Entity e, const Transform &world) { SetWorldTransformAt(r, e, WorldSlot(r, e), world); }

mat4 GetParentDelta(const state::Registry &r, state::Entity e) {
    const auto *parent = r.try_get<const SceneParent>(e);
    return parent ? ToMatrix(*WorldTransformOf(r, parent->Parent)) : I4;
}

ChildrenIterator &ChildrenIterator::operator++() {
    if (Current != state::Null) {
        const auto *children = R->try_get<const SceneChildren>(Current);
        Current = children ? children->NextSibling : state::Null;
    }
    return *this;
}

ChildrenIterator Children::begin() const { return {R, FirstChildOf(*R, ListHolder(ParentEntity))}; }

std::vector<uint32_t> SceneOrder(const state::Registry &r) {
    std::vector<uint32_t> order(r.EntityCapacity(), UINT32_MAX);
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
    const auto *parent = r.try_get<const SceneParent>(e);
    return parent ? parent->Parent : state::Null;
}

state::Entity MembershipRoot(const state::Registry &r, state::Entity node) {
    for (auto e = node; e != state::Null;) {
        if (const auto *parent = r.try_get<const SceneParent>(e)) e = parent->Parent;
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
    if (const auto *posed = r.try_get<const PosedLocal>(e)) return &posed->Value;
    return r.try_get<const Transform>(e);
}

void CommitEditedLocal(state::Registry &r, state::Entity e, const Transform &edited) {
    if (!r.all_of<PosedLocal>(e)) {
        if (r.all_of<Transform>(e)) r.replace<Transform>(e, edited);
        return;
    }
    const auto previous = r.get<const PosedLocal>(e).Value;
    r.patch<PosedLocal>(e, [&](PosedLocal &posed) { posed.Value = edited; });
    if (!r.all_of<Transform>(e)) return;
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

void RecomputeWorldTransforms(state::Registry &r, std::span<const state::Entity> roots, std::span<const state::Entity> owned, std::span<const state::Entity> held) {
    // Roots in ascending depth, so every parent is current before a dirty descendant composes under it.
    struct Root {
        uint32_t Depth;
        state::Entity Entity;
    };
    std::vector<Root> ordered;
    ordered.reserve(roots.size());
    for (const auto root : roots) {
        if (ContainsInIndexOrder(owned, root)) continue;
        uint32_t depth = 0;
        for (auto parent = ParentOrNull(r, root); parent != state::Null; parent = ParentOrNull(r, parent)) ++depth;
        ordered.emplace_back(depth, root);
    }
    std::ranges::sort(ordered, {}, [](const auto &root) { return std::pair{root.Depth, state::Index(root.Entity)}; });

    // Each pending node with the index of its parent's world matrix, or NoParent at a root without a parent.
    static constexpr uint32_t NoParent{UINT32_MAX};
    struct Pending {
        state::Entity Entity;
        uint32_t ParentMatrix;
    };
    std::vector<Pending> pending;
    std::vector<mat4> matrices;
    const auto &placed = r.Resources.get<const RenderChanges>().InstanceCreated;
    for (const auto &[_, root] : ordered) {
        matrices.clear();
        const auto parent = ParentOrNull(r, root);
        if (parent != state::Null) matrices.push_back(ToMatrix(*WorldTransformOf(r, parent)));
        pending.push_back({root, parent != state::Null ? 0u : NoParent});
        while (!pending.empty()) {
            const auto [e, parent_matrix] = pending.back();
            pending.pop_back();
            const auto *local = ComposedLocal(r, e);
            if (!local) continue;
            const auto world = ComposeUnder(parent_matrix == NoParent ? nullptr : &matrices[parent_matrix], *local);
            // Skip unchanged subtrees; always initialize newly placed instance slots.
            const auto slot = WorldSlot(r, e);
            if (const auto *current = placed.contains(e) ? nullptr : WorldTransformAt(r, e, slot); current && *current == world) continue;
            SetWorldTransformAt(r, e, slot, world);
            if (ContainsInIndexOrder(held, e) || FirstChildOf(r, e) == state::Null) continue;
            matrices.push_back(ToMatrix(world));
            const auto matrix = uint32_t(matrices.size() - 1);
            for (const auto child : Children{&r, e}) {
                if (!ContainsInIndexOrder(owned, child)) pending.push_back({child, matrix});
            }
        }
    }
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

void SetParent(state::Registry &r, state::Entity child, state::Entity parent) {
    // A new root keeps the scenes of the root it leaves.
    const auto *membership = parent == state::Null && r.all_of<SceneParent>(child) ? RootMembership(r, child) : nullptr;
    auto scenes = membership ? std::optional{*membership} : std::nullopt;
    Unlink(r, child);
    LinkLast(r, child, parent);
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
