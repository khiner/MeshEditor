#pragma once

#include "PhysicsTypes.h"
#include "gpu/Shared.h"

#include <span>

namespace rbp {
struct World;
} // namespace rbp

struct Transform;

namespace physics {

inline rbp::float3 ToRbp(vec3 v) { return {v.x, v.y, v.z}; }
inline rbp::float4 ToRbp(quat q) { return {q.x, q.y, q.z, q.w}; }
inline vec3 FromRbp(rbp::float3 v) { return {v.x, v.y, v.z}; }
inline quat FromRbp(rbp::float4 q) { return {q.w, q.x, q.y, q.z}; }
inline rbp::Material ToRbp(const PhysicsMaterial &m) {
    return {.StaticFriction = m.StaticFriction, .DynamicFriction = m.DynamicFriction, .Restitution = m.Restitution, .FrictionCombine = uint32_t(m.FrictionCombine), .RestitutionCombine = uint32_t(m.RestitutionCombine)};
}

inline rbp::Pose Inverse(rbp::Pose pose) {
    const auto q = rbp::QuatConjugate(pose.Orientation);
    return {rbp::Rotate(q, -pose.Position), q};
}

struct RbpBody {
    rbp::Index Body = rbp::NoIndex, Shape = rbp::NoIndex;
    // Temporary frame override or NoIndex for missing geometry.
    std::optional<rbp::Index> FrameShape{};
    // Centre-of-mass and principal-axis frame in the node's rigid frame, in world metres.
    rbp::Pose Frame = rbp::IdentityPose;
    rbp::Pose CookedFrame = rbp::IdentityPose, InitialPose = rbp::IdentityPose;
    rbp::BodyMass NaturalMass{};
    rbp::Velocity InitialVelocity{};
};

// Copy colliders in the node's rigid frame and preserve caller ownership and any replacement body ID.
// Invalid mass properties or exhausted pools release partial allocations and throw.
// Restore initial states and reset dynamics before advancing a replacement.
RbpBody BuildRbpBody(rbp::World &, std::span<const rbp::Index> colliders, const Transform &node, std::optional<const PhysicsMotion &> motion, std::optional<const PhysicsVelocity &> velocity = {}, bool sensor = false, std::optional<const RbpBody &> previous = {});

// Update properties including static or moving state without recooking, then restore initial states and reset dynamics before advancing.
void UpdateRbpBody(rbp::World &, RbpBody &, const Transform &, std::optional<const PhysicsMotion &>, std::optional<const PhysicsVelocity &>);

// Copy frame colliders while preserving cooked shape, pose, velocity and mass properties.
void ReshapeRbpBody(rbp::World &, RbpBody &, std::span<const rbp::Index> colliders);
void RestoreRbpBodyShape(rbp::World &, RbpBody &);

CachedPose RbpNodePose(rbp::Pose body_pose, rbp::Pose frame);

} // namespace physics
