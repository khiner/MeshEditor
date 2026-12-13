#pragma once

#include "gpu/Transform.h"
#include "scene/SceneSchema.h"
#include "state/Entity.h"

// Use WorldTransform only without an instance slot.
// UMA slots store world transforms except armature part slots, which store display transforms.
struct WorldTransform : Transform {
    using Transform::Transform;
    WorldTransform(const Transform &t) : Transform{t} {}
};

// Return null before composition and use the pointer only until the next slot placement.
const Transform *WorldTransformOf(const state::Registry &, state::Entity);
// Publish SceneChanges::WorldTransform after updating the active storage.
void SetWorldTransform(state::Registry &, state::Entity, const Transform &);

// Prefer PosedLocal to Transform for world composition.
// Evaluate animated nodes from Transform, active channels and UnkeyedPose.
// Bones use only poses, starting at rest and incorporating deltas and constraints.
struct PosedLocal {
    Transform Value;
};

// Persist manual edits until animation advances or channels change and keep PosedLocal as the evaluated result.
struct UnkeyedPose {
    Transform Value;
    uint32_t Components{};
};
