#pragma once

#include "state/Slot.h"

struct MeshColliderList;
struct ColliderListedUnder;
struct PhysicsChanges;
struct ReportContacts;
struct PhysicsContactImpacts;
struct PhysicsSustainedContacts;
struct PhysicsState;
struct PhysicsSimulationSettings;
struct PhysicsMaterial;
struct CollisionSystem;
struct CollisionFilter;
struct JointDescription;
struct PhysicsMotion;
struct PhysicsVelocity;
struct ColliderShape;
struct ColliderMaterial;
struct TriggerTag;
struct ColliderPolicy;
struct TriggerNodes;
struct PhysicsJoint;
struct CollisionExclusions;
struct PhysicsBodyHandle;
struct PhysicsConstraintHandle;
struct BodyPoseCache;

using PhysicsSchema = state::Schema<state::PhysicsBase, state::PhysicsCount, MeshColliderList, ColliderListedUnder, PhysicsChanges, ReportContacts, PhysicsContactImpacts, PhysicsSustainedContacts, PhysicsState, PhysicsSimulationSettings, PhysicsMaterial, CollisionSystem, CollisionFilter, JointDescription, PhysicsMotion, PhysicsVelocity, ColliderShape, ColliderMaterial, TriggerTag, ColliderPolicy, TriggerNodes, PhysicsJoint, CollisionExclusions, PhysicsBodyHandle, PhysicsConstraintHandle, BodyPoseCache>;
template<typename T>
    requires PhysicsSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = PhysicsSchema::Of<T>();
template<> inline constexpr bool state::Shown<PhysicsMotion> = true;
template<> inline constexpr bool state::Shown<PhysicsVelocity> = true;
template<> inline constexpr bool state::Shown<ColliderShape> = true;
template<> inline constexpr bool state::Shown<ColliderMaterial> = true;
template<> inline constexpr bool state::Shown<ColliderPolicy> = true;
template<> inline constexpr bool state::Shown<TriggerTag> = true;
