#pragma once

#include "physics/PhysicsTypes.h"
#include "usd/Kept.h"

#include <array>
#include <optional>
#include <string>
#include <vector>

// UsdPhysics read into the values of the components the KHR_physics_rigid_bodies import fills, in MeshEditor's frame and units.
namespace usd {
struct Scene;
struct Conversion;

// The token of each PhysicsCombineMode, which MeshEditor's attributes of a physics material hold.
inline constexpr std::array<std::string_view, 4> CombineModeTokens{"average", "minimum", "maximum", "multiply"};
// The token of each CollideMode, which MeshEditor's attribute of a collision group holds.
inline constexpr std::array<std::string_view, 3> CollideModeTokens{"all", "allowlist", "blocklist"};
// The token of each joint degree of freedom in a limit or drive API schema instance, translations then rotations along X, Y and Z.
inline constexpr std::array<std::string_view, 6> DofTokens{"transX", "transY", "transZ", "rotX", "rotY", "rotZ"};

// A rigid body on a scene node.
struct PhysicsBody {
    uint32_t Node;
    PhysicsMotion Motion;
    PhysicsVelocity Velocity;
};
// A collider of a gprim's node, whose shape lies along the node's axes, or along the axes of Rotation in a frame of its own below the node.
struct PhysicsCollider {
    uint32_t Node;
    std::string Path; // Of its prim, which collision groups include
    PhysicsShape Shape;
    vec3 Offset{0};
    std::optional<quat> Rotation{};
    std::optional<uint32_t> Mesh{}; // The scene's mesh a mesh shape takes in place of its node's
    std::optional<uint32_t> Material{}, Filter{}; // Into ScenePhysics's materials and filters
    bool Trigger{false}; // Whether the collider reports overlaps instead of colliding
};
// A collision filter of the colliders of the same collision groups, by index into ScenePhysics's systems.
struct PhysicsFilter {
    std::vector<uint32_t> Systems;
    CollideMode Mode{CollideMode::All};
    std::vector<uint32_t> CollideSystems{};
    std::string Name{};
};
// A compound trigger: the trigger node's prim, whose relationships hold the nodes whose colliders it joins and its filter.
struct PhysicsTrigger {
    uint32_t Node;
    std::vector<uint32_t> Nodes;
    std::optional<uint32_t> Filter{}; // Into ScenePhysics's filters
};
// A body or collider node whose body never collides with the bodies of the other nodes, which a filtered pairs relationship holds.
struct PhysicsExclusion {
    uint32_t Node;
    std::vector<uint32_t> Nodes;
};
// A joint frame of one body, in the space of its node, or of the scene for a body that is the world.
struct JointFrame {
    uint32_t Node; // NoIndex for the world
    vec3 Position{0};
    quat Rotation{1, 0, 0, 0};
    std::optional<uint32_t> Place{}; // MeshEditor's place of the frame among its siblings
};
// A joint between the closest body or static collider above the owner frame and the body of the connected frame, which the joint's limits measure in the owner frame.
// The owner frame is the stage's body0 frame, or its body1 frame when body0 has no body or collider above it, which negates the limits and drive targets.
struct PhysicsJointPrim {
    std::string Path, Name, ConnectedName;
    JointFrame Owner, Connected;
    JointDescription Description;
    std::optional<uint32_t> SharedDescription; // Joints of one index whose descriptions are equal share one
    std::optional<float> BreakForce{}, BreakTorque{};
    bool EnableCollision{false}, Swapped{false};
    KeptPrim Kept;
};

struct ScenePhysics {
    std::optional<vec3> Gravity{};
    std::vector<PhysicsMaterial> Materials{};
    std::vector<std::string> Systems{}; // Collision system names
    std::vector<PhysicsFilter> Filters{};
    std::vector<PhysicsTrigger> Triggers{};
    std::vector<PhysicsExclusion> Exclusions{};
    std::vector<PhysicsBody> Bodies{};
    std::vector<PhysicsCollider> Colliders{};
    std::vector<PhysicsJointPrim> Joints{};
    std::vector<std::pair<std::string, KeptPrim>> Kept{}; // Of the physics scenes and collision groups
};

// A prim that UsdPhysics reads, with its scene node, or none for a joint, a physics scene or a collision group.
struct PhysicsPrim {
    Prim P;
    uint32_t Node;
    std::string Path; // In the stage, which for an instance proxy is below its instance
};
// Reads the physics of the prims into the scene, after its meshes convert, and reports what the components cannot hold in its problems.
void ReadPhysics(const Stage &, const Conversion &, std::span<const PhysicsPrim>, Scene &);
// Whether the prim type is a UsdPhysics joint.
bool IsPhysicsJoint(std::string_view type);
// Whether the prim of the type and API schemas is one ReadPhysics reads.
bool IsPhysicsPrim(std::string_view type, std::span<const std::string> api_schemas);
} // namespace usd
