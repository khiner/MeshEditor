#pragma once

#include "physics/PhysicsTypes.h"
#include "usd/Kept.h"

// Convert UsdPhysics to the same component units and axes as KHR_physics_rigid_bodies.
namespace usd {
struct Scene;
struct Conversion;

inline constexpr std::array<std::string_view, 4> CombineModeTokens{"average", "minimum", "maximum", "multiply"};
inline constexpr std::array<std::string_view, 3> CollideModeTokens{"all", "allowlist", "blocklist"};
// Joint API tokens in XYZ translation order then XYZ rotation order.
inline constexpr std::array<std::string_view, 6> DofTokens{"transX", "transY", "transZ", "rotX", "rotY", "rotZ"};

struct PhysicsBody {
    uint32_t Node;
    PhysicsMotion Motion;
    PhysicsVelocity Velocity;
};
// Use node axes or a rotated child frame for the shape.
struct PhysicsCollider {
    uint32_t Node;
    std::string Path; // Prim path used for collision group membership.
    PhysicsShape Shape;
    vec3 Offset{0};
    std::optional<quat> Rotation{};
    std::optional<uint32_t> Mesh{}; // Optional mesh override by scene index
    std::optional<uint32_t> Material{}, Filter{};
    bool Trigger{false}; // Report overlaps only
};
// Use ScenePhysics system indices for each shared collision filter.
struct PhysicsFilter {
    std::vector<uint32_t> Systems;
    CollideMode Mode{CollideMode::All};
    std::vector<uint32_t> CollideSystems{};
    std::string Name{};
    std::string GroupPath; // Authored USD colliders collection, independent of merged systems
};
// Compound trigger relationships identify child colliders and a shared filter.
struct PhysicsTrigger {
    uint32_t Node;
    std::vector<uint32_t> Nodes;
    std::optional<uint32_t> Filter{};
};
// Filtered pairs exclude collisions with the listed nodes.
struct PhysicsExclusion {
    uint32_t Node;
    std::vector<uint32_t> Nodes;
};
// Use body-local space or scene space for world attachments.
struct JointFrame {
    uint32_t Node; // NoIndex for the world
    vec3 Position{0};
    quat Rotation{1, 0, 0, 0};
    std::optional<uint32_t> Place{}; // Sibling position
};
// Measure limits relative to the nearest owner body or static collider.
// If body0 has neither, swap frames and negate limits and drive targets.
struct PhysicsJointPrim {
    std::string Path, Name, ConnectedName;
    JointFrame Owner, Connected;
    JointDescription Description;
    std::optional<uint32_t> SharedDescription; // Share equal descriptions with matching indices.
    std::optional<float> BreakForce{}, BreakTorque{};
    bool EnableCollision{false}, Swapped{false};
    KeptPrim Kept;
};

struct ScenePhysics {
    std::optional<vec3> Gravity{};
    std::vector<PhysicsMaterial> Materials{};
    std::vector<std::string> Systems{};
    std::vector<PhysicsFilter> Filters{};
    std::vector<PhysicsTrigger> Triggers{};
    std::vector<PhysicsExclusion> Exclusions{};
    std::vector<PhysicsBody> Bodies{};
    std::vector<PhysicsCollider> Colliders{};
    std::vector<PhysicsJointPrim> Joints{};
    std::vector<std::pair<std::string, KeptPrim>> Kept{}; // Physics scenes and collision groups
};

// Joints, physics scenes and collision groups have no scene node.
struct PhysicsPrim {
    Prim P;
    uint32_t Node;
    std::string Path; // Proxy paths start below the instance.
};
// Convert meshes before reading physics and inspect scene problems for unsupported data.
void ReadPhysics(const Stage &, const Conversion &, std::span<const PhysicsPrim>, Scene &);
bool IsPhysicsJoint(std::string_view type);
bool IsPhysicsPrim(std::string_view type, std::span<const std::string> api_schemas);
} // namespace usd
