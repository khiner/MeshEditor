#include "physics/ColliderUpdate.h"
#include "physics/PhysicsTypes.h"
#include "snapshot/SnapshotRegistration.h"

namespace snapshot::detail {

void RegisterPhysics(Tables &tables) {
    Classify(
        tables,
        TypeList<
            PhysicsSimulationSettings, PhysicsMaterial, CollisionSystem, CollisionFilter, JointDescription, PhysicsMotion,
            ColliderShape, ColliderMaterial, ColliderPolicy, PhysicsVelocity, TriggerTag, TriggerNodes, PhysicsJoint, CollisionExclusions>{},
        TypeList<>{},
        TypeList<PhysicsBodyHandle, PhysicsConstraintHandle, BodyPoseCache, MeshColliderList, ColliderListedUnder>{}
    );
}
} // namespace snapshot::detail
