#pragma once

#include "scene/WorldTransform.h"
#include "state/Registry.h"

struct SceneMembership;
enum class LocalPose { Evaluated,
                       Authored };
std::optional<Affine> LocalAffine(const state::Registry &, state::Entity, LocalPose = LocalPose::Evaluated);
state::Entity TransformParent(const state::Registry &, state::Entity);
void OffsetLocal(state::Registry &, state::Entity, const Affine &, double seconds = 0, vec3 turn = {}, bool keepWorld = false);

// Compose a sampled placement block directly into a render pose, leaving live transforms untouched.
void ComposePlacementPose(state::Registry &, state::Entity object, std::span<const Transform> placements, std::span<Affine> output);

struct SceneParent {
    state::Entity Parent;
};

// Store each object in its parent's child list or the document's root list.
// The first child's PrevSibling identifies the last child and null PrevSibling marks an unlinked node.
struct SceneChildren {
    state::Entity FirstChild{state::Null};
    state::Entity NextSibling{state::Null}, PrevSibling{state::Null};
};

struct ChildrenIterator {
    using difference_type = std::ptrdiff_t;
    using value_type = state::Entity;

    const state::Registry *R;
    state::Entity Current;

    state::Entity operator*() const { return Current; }
    ChildrenIterator &operator++();
    ChildrenIterator operator++(int) {
        auto tmp = *this;
        ++*this;
        return tmp;
    }
    bool operator==(const ChildrenIterator &) const = default;
};

// Visit children in scene order or roots for a null node and stay in the same placement for block children.
struct Children {
    const state::Registry *R;
    state::Entity ParentEntity;

    ChildrenIterator begin() const;
    ChildrenIterator end() const { return {R, state::Null}; }
};

void VisitDescendants(const state::Registry &r, state::Entity parent, const auto &visit) {
    for (const auto child : Children{&r, parent}) {
        visit(child);
        VisitDescendants(r, child, visit);
    }
}

// Return depth-first indices by entity or UINT32_MAX for unlinked entities.
std::vector<uint32_t> SceneOrder(const state::Registry &);

Affine ParentWorld(const state::Registry &, state::Entity);

state::Entity ParentOrNull(const state::Registry &, state::Entity);
// The nearest ancestor that is not a bone: the armature for an object under a bone.
state::Entity ParentObject(const state::Registry &, state::Entity);

// Resolve unparented sub-elements through their owner and return null for roots without scenes.
state::Entity MembershipRoot(const state::Registry &, state::Entity node);
const SceneMembership *RootMembership(const state::Registry &, state::Entity node);
bool InScene(const state::Registry &, state::Entity node, state::Entity scene);

// Include `e` when searching ancestors and return state::Null if none match.
state::Entity FindAncestorIf(const state::Registry &r, state::Entity e, auto &&pred) {
    for (; e != state::Null && !pred(e); e = ParentOrNull(r, e)) {}
    return e;
}

// Prefer the evaluated pose to the authored Transform.
const Transform *ComposedLocal(const state::Registry &, state::Entity, LocalPose = LocalPose::Evaluated);
// Require a Transform and write actively animated components to UnkeyedPose and other components to Transform.
void CommitEditedLocal(state::Registry &, state::Entity, const Transform &edited);

// Use the node itself, an ancestor or null for world space as the reference frame.
// Require world space for owned nodes with published transforms and sort owned entities by index.
Affine ComposeTransform(const state::Registry &, state::Entity, state::Entity frame, std::span<const state::Entity> owned, LocalPose = LocalPose::Evaluated);

// Include local, parent and slot changes in roots and put placed non-bones in `placed_roots` across all placements.
// Sort owned and held entities by index, skip owned subtrees and update held roots without their descendants.
void RecomputeWorldTransforms(state::Registry &, std::span<const state::Entity> roots, std::span<const state::Entity> owned, std::span<const state::Entity> held, const state::DirtySet *placed_roots = nullptr);
