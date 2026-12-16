#pragma once

#include "gpu/Transform.h"
#include "scene/SceneSchema.h"
#include "scene/TransformStack.h"
#include "state/Entity.h"

// Use WorldTransform only without an instance slot.
// UMA slots store world transforms except armature part slots, which store display transforms.
struct WorldTransform : Affine {
    using Affine::Affine;
    WorldTransform(const Affine &t) : Affine{t} {}
};

// Return null before composition and use the pointer only until the next slot placement.
const Affine *WorldTransformOf(const state::Registry &, state::Entity);
// Publish SceneChanges::WorldTransform after updating the active storage.
void SetWorldTransform(state::Registry &, state::Entity, const Affine &);

// Prefer PosedLocal to Transform for world composition.
// Evaluate animated nodes from Transform, active channels and UnkeyedPose.
// Bones use only poses, starting at rest and incorporating deltas and constraints.
struct PosedLocal {
    Transform Value;
    bool operator==(const PosedLocal &) const = default;
};
