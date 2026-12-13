#pragma once

#include "gpu/Transform.h"
#include "scene/SceneSchema.h"
#include "state/Entity.h"

// World transform for a node without an instance transform slot.
// An instance's slot in the UMA transform buffer contains its world transform, and an armature part's slot contains its display transform.
struct WorldTransform : Transform {
    using Transform::Transform;
    WorldTransform(const Transform &t) : Transform{t} {}
};

// The node's world transform from its home, or null for a node the settle pass has not composed yet.
// The pointer stays valid until the next instance slot placement.
const Transform *WorldTransformOf(const state::Registry &, state::Entity);
// Writes the node's world transform to its home and publishes SceneChanges::WorldTransform.
void SetWorldTransform(state::Registry &, state::Entity, const Transform &);

// Evaluated local pose of an animated node or a bone.
// Derived in the process pass, an animated node's from its Transform, active channels and UnkeyedPose, and a bone's from its armature's rest, its delta and its constraints.
// A bone's first value is its rest, written at its creation.
// When present, the world transform composes from this instead of Transform.
// Bones carry only a pose.
struct PosedLocal {
    Transform Value;
};

// Manually edited animated components, retained until animation advances or channels change.
// Persistent. PosedLocal remains the evaluated local transform.
struct UnkeyedPose {
    Transform Value;
    uint32_t Components{};
};
