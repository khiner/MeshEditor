#pragma once

#include "state/DirtySet.h"

struct PhysicsChanges {
    state::DirtySet Input; // Any body, collider, joint, hierarchy, or scene membership input.
    state::DirtySet Transform; // A local transform update, relevant when the entity poses a body, collider, or joint.
    state::DirtySet MaterialDef, CollisionSystemDef, CollisionFilterDef;
    state::DirtySet Scenes; // Retain scene creation and destruction until physics::ProcessChanges.
    state::DirtySet Geometry, BodyMesh, ColliderPolicy;
    state::DirtySet Colliders;
    state::DirtySet Exclusions;
};
