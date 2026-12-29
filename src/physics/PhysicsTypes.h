#pragma once
#include <variant>

#include "Field.h"
#include "numeric/quat.h"
#include "numeric/vec3.h"
#include "physics/PhysicsSchema.h"
#include "scene/Collections.h"

#include <vector>

using numeric::quat, numeric::vec3;

struct PhysicsSimulationSettings {
    vec3 Gravity{0.0f, -9.81f, 0.0f};
    uint32_t SubstepsPerFrame{10}, SolverIterations{10};
    float TimeScale{1.0f}; // Multiplier on simulated dt (1 = real-time)
    bool operator==(const PhysicsSimulationSettings &) const = default;
};
template<> inline constexpr field::SpecTable<PhysicsSimulationSettings> Specs<PhysicsSimulationSettings>{
    {&PhysicsSimulationSettings::SubstepsPerFrame, {.Min = 1, .Max = 100}},
    {&PhysicsSimulationSettings::SolverIterations, {.Min = 2, .Max = 50}},
    {&PhysicsSimulationSettings::TimeScale, {.Min = 0, .Max = 10, .Unit = FieldUnit::Factor}},
    {&PhysicsSimulationSettings::Gravity, {.Speed = 0.1f}},
};

enum class PhysicsCombineMode : uint8_t {
    Average,
    Minimum,
    Maximum,
    Multiply,
};

struct PhysicsMaterial {
    float StaticFriction{0.6f}, DynamicFriction{0.6f}, Restitution{0.0f};
    PhysicsCombineMode FrictionCombine{PhysicsCombineMode::Average}, RestitutionCombine{PhysicsCombineMode::Average};
    std::string Name{};
    bool operator==(const PhysicsMaterial &) const = default;
};
template<> inline constexpr field::SpecTable<PhysicsMaterial> Specs<PhysicsMaterial>{
    {&PhysicsMaterial::StaticFriction, {.Min = 0, .Max = 2}},
    {&PhysicsMaterial::DynamicFriction, {.Min = 0, .Max = 2}},
    {&PhysicsMaterial::Restitution, {.Min = 0, .Max = 1}},
};

// Assign one collision mask bit per system at world creation.
struct CollisionSystem {
    std::string Name{};
};

enum class CollideMode : uint8_t {
    All,
    Allowlist,
    Blocklist
};

// Allowlist and Blocklist apply opposite tests for membership in CollideSystems as required by KHR_physics_rigid_bodies.
// All ignores the list and preserves it across mode changes.
struct CollisionFilter {
    std::vector<state::Entity> Systems{};
    CollideMode Mode{CollideMode::All};
    std::vector<state::Entity> CollideSystems{};
    std::string Name{};
    std::optional<Collection> Members;
    std::string GroupPath;
};

struct PhysicsJointLimit {
    std::vector<uint8_t> LinearAxes{}, AngularAxes{};
    std::optional<float> Min{}, Max{};
    std::optional<float> Stiffness{}; // nullopt = hard (infinite stiffness) limit
    float Damping{0.0f};
    bool operator==(const PhysicsJointLimit &) const = default;
};

enum class PhysicsDriveType : uint8_t {
    Linear,
    Angular
};
enum class PhysicsDriveMode : uint8_t {
    Force,
    Acceleration
};

struct PhysicsJointDrive {
    PhysicsDriveType Type{PhysicsDriveType::Linear};
    PhysicsDriveMode Mode{PhysicsDriveMode::Force};
    uint8_t Axis{0}; // 0=X, 1=Y, 2=Z
    float MaxForce{std::numeric_limits<float>::max()};
    float PositionTarget{0}, VelocityTarget{0};
    float Stiffness{0}, Damping{0};
    bool operator==(const PhysicsJointDrive &) const = default;
};

struct JointDescription {
    std::vector<PhysicsJointLimit> Limits{};
    std::vector<PhysicsJointDrive> Drives{};
    std::string Name{};
    bool operator==(const JointDescription &) const = default;
};

namespace physics {
// KHR_implicit_shapes requires capsule/cylinder height strictly > 0.
inline constexpr float MinShapeHeight{1e-6f};

struct Box {
    vec3 Size{1.f}; // Full size per KHR
    bool operator==(const Box &) const = default;
};
struct Sphere {
    float Radius{0.5f};
    bool operator==(const Sphere &) const = default;
};
struct Capsule {
    float Height{0.5f}, RadiusTop{0.25f}, RadiusBottom{0.25f};
    bool operator==(const Capsule &) const = default;
};
struct Cylinder {
    float Height{0.5f}, RadiusTop{0.25f}, RadiusBottom{0.25f};
    bool operator==(const Cylinder &) const = default;
};
// XZ plane with +Y normal and infinite extent along axes without size.
struct Plane {
    std::optional<float> SizeX{}, SizeZ{};
    bool DoubleSided{false};
    bool operator==(const Plane &) const = default;
};
// ColliderShape stores the mesh reference.
struct ConvexHull {
    bool operator==(const ConvexHull &) const = default;
};
struct TriangleMesh {
    bool operator==(const TriangleMesh &) const = default;
};
} // namespace physics

namespace physics {
constexpr FieldSpec SizeSpec(double min, const char *help) { return {.Min = min, .Max = 100, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Widget = FieldWidget::Drag, .Help = help}; }
} // namespace physics
template<> inline constexpr field::SpecTable<physics::Box> Specs<physics::Box>{{&physics::Box::Size, physics::SizeSpec(0.01, "Full extent along each local axis.")}};
template<> inline constexpr field::SpecTable<physics::Sphere> Specs<physics::Sphere>{{&physics::Sphere::Radius, physics::SizeSpec(0.001, "Sphere radius.")}};
template<> inline constexpr field::SpecTable<physics::Capsule> Specs<physics::Capsule>{
    {&physics::Capsule::Height, physics::SizeSpec(0.001, "Distance between the centers of the two end spheres along local Y.")},
    {&physics::Capsule::RadiusTop, physics::SizeSpec(0.001, "Radius of the end sphere at +Y.")},
    {&physics::Capsule::RadiusBottom, physics::SizeSpec(0.001, "Radius of the end sphere at -Y.")},
};
template<> inline constexpr field::SpecTable<physics::Cylinder> Specs<physics::Cylinder>{
    {&physics::Cylinder::Height, physics::SizeSpec(0.001, "Length along local Y.")},
    {&physics::Cylinder::RadiusTop, physics::SizeSpec(0.001, "Radius of the cap at +Y.")},
    {&physics::Cylinder::RadiusBottom, physics::SizeSpec(0.001, "Radius of the cap at -Y.")},
};
template<> inline constexpr field::SpecTable<physics::Plane> Specs<physics::Plane>{
    {&physics::Plane::SizeX, {.Min = 0.01, .Max = 1000, .Initial = 2, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Widget = FieldWidget::Drag, .Help = "Full extent along local X. Absent means the plane is infinite along X."}},
    {&physics::Plane::SizeZ, {.Min = 0.01, .Max = 1000, .Initial = 2, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Widget = FieldWidget::Drag, .Help = "Full extent along local Z. Absent means the plane is infinite along Z."}},
    {&physics::Plane::DoubleSided, {.Help = "Collide from both sides of the plane instead of only from the +Y side"}},
};

using PhysicsShape = std::variant<
    physics::Box,
    physics::Sphere,
    physics::Capsule,
    physics::Cylinder,
    physics::Plane,
    physics::ConvexHull,
    physics::TriangleMesh>;

inline bool IsMeshBackedShape(const PhysicsShape &shape) {
    return std::holds_alternative<physics::ConvexHull>(shape) || std::holds_alternative<physics::TriangleMesh>(shape);
}

// Mass in kg for bodies without PhysicsMotion::Mass.
inline constexpr float DefaultMass{1};

// A collider alone is static (Blender Passive) and PhysicsMotion adds force-driven dynamics (Active).
// Kinematic motion uses infinite mass and animation-driven velocity (animated Passive).
struct PhysicsMotion {
    bool IsKinematic{false};
    std::optional<float> Mass{}; // nullopt = DefaultMass
    std::optional<vec3> CenterOfMass{}; // nullopt = auto-compute from shape
    std::optional<vec3> InertiaDiagonal{};
    quat InertiaOrientation{1, 0, 0, 0};
    float GravityFactor{1.};
    bool StartsAsleep{false};
    // MeshEditor-specific settings with Blender defaults.
    float LinearDamping{0.04f}, AngularDamping{0.1f};
    bool operator==(const PhysicsMotion &) const = default;
};
template<> inline constexpr field::SpecTable<PhysicsMotion> Specs<PhysicsMotion>{
    {&PhysicsMotion::IsKinematic, {.Help = "Move the body by its velocity and animation with infinite mass instead of by forces and contacts"}},
    {&PhysicsMotion::Mass, {.Min = 0.001, .Max = 1e6, .Initial = DefaultMass, .Speed = 0.1f, .Unit = FieldUnit::Kilograms, .Widget = FieldWidget::Drag, .Help = "Body mass. Absent uses the default mass of 1 kg."}},
    {&PhysicsMotion::CenterOfMass, {.Speed = 0.01f, .Unit = FieldUnit::Meters, .Help = "Center of mass in local coordinates. Absent computes it from the collider shape."}},
    {&PhysicsMotion::InertiaDiagonal, {.Min = 0.001, .Max = 1e6, .Initial = 1, .Speed = 0.01f, .Widget = FieldWidget::Drag, .Help = "Principal moments of inertia. Absent computes them from the collider shape and mass."}},
    {&PhysicsMotion::InertiaOrientation, {.Help = "Rotation of the principal inertia axes from the body axes"}},
    {&PhysicsMotion::GravityFactor, {.Min = -10, .Max = 10, .Speed = 0.01f, .Widget = FieldWidget::Drag, .Help = "Multiplier on gravity for this body"}},
    {&PhysicsMotion::StartsAsleep, {.Help = "Start the simulation at rest until a contact, joint or velocity change wakes the body"}},
    {&PhysicsMotion::LinearDamping, {.Min = 0, .Max = 1, .Speed = 0.01f, .Widget = FieldWidget::Drag, .Help = "Fraction of linear velocity removed per second"}},
    {&PhysicsMotion::AngularDamping, {.Min = 0, .Max = 1, .Speed = 0.01f, .Widget = FieldWidget::Drag, .Help = "Fraction of angular velocity removed per second"}},
};

inline bool IsAuthoritativeDynamicBody(const PhysicsMotion &m) { return !m.IsKinematic && m.Mass.value_or(DefaultMass) > 0; }

// Present iff PhysicsMotion is present.
struct PhysicsVelocity {
    vec3 Linear{0}, Angular{0};
    bool operator==(const PhysicsVelocity &) const = default;
};
template<> inline constexpr field::SpecTable<PhysicsVelocity> Specs<PhysicsVelocity>{
    {&PhysicsVelocity::Linear, {.Speed = 0.1f, .Unit = FieldUnit::MetersPerSecond, .Label = "Linear velocity", .Help = "Initial linear velocity in the node's frame"}},
    {&PhysicsVelocity::Angular, {.Speed = 0.1f, .Unit = FieldUnit::RadiansPerSecond, .Label = "Angular velocity", .Help = "Initial angular velocity in the node's frame"}},
};

// Only convex hulls and triangle meshes reference MeshEntity.
// LocalOffset and PhysicsMotion::CenterOfMass use unscaled local coordinates.
struct ColliderShape {
    PhysicsShape Shape{};
    state::Entity MeshEntity{state::Null};
    vec3 LocalOffset{0};
    bool operator==(const ColliderShape &) const = default;
};

struct ColliderMaterial {
    state::Entity PhysicsMaterialEntity{state::Null}, CollisionFilterEntity{state::Null};
};

// KHR GeometryTrigger sensors use ColliderMaterial for the collision filter only.
struct TriggerTag {};

// MeshEditor refits automatic dimensions to mesh bounds and preserves manually selected shape kinds.
// Omit both policies from glTF.
struct ColliderPolicy {
    bool AutoFitDims{true}, LockedKind{false};
};

// KHR NodesTrigger reports entry or exit through any listed child using a shared filter without creating a body or shape.
struct TriggerNodes {
    std::vector<state::Entity> Nodes{};
    state::Entity CollisionFilterEntity{state::Null};
};

struct PhysicsJoint {
    state::Entity ConnectedNode{state::Null};
    state::Entity JointDescriptionEntity{state::Null};
    bool EnableCollision{false};
    // Absent never breaks.
    std::optional<float> BreakForce{}, BreakTorque{};
    bool operator==(const PhysicsJoint &) const = default;
};
template<> inline constexpr field::SpecTable<PhysicsJoint> Specs<PhysicsJoint>{
    {&PhysicsJoint::BreakForce, {.Min = 0, .Max = 1e9, .Initial = 1000, .Speed = 10, .Unit = FieldUnit::Newtons, .Widget = FieldWidget::Drag, .Help = "Break the joint once its limits and locks carry more force than this in a simulation step. Absent never breaks."}},
    {&PhysicsJoint::BreakTorque, {.Min = 0, .Max = 1e9, .Initial = 1000, .Speed = 10, .Unit = FieldUnit::NewtonMeters, .Widget = FieldWidget::Drag, .Help = "Break the joint once its limits and locks carry more torque than this in a simulation step. Absent never breaks."}},
};

// Exclude all colliders of a motion node or the specified collider for other nodes.
struct CollisionExclusions {
    std::vector<state::Entity> Nodes{};
    bool operator==(const CollisionExclusions &) const = default;
};

struct PhysicsBodyHandle {};
struct PhysicsConstraintHandle {
    uint32_t ConstraintIndex{UINT32_MAX};
};

struct CachedPose {
    vec3 P;
    quat R;
};

// Contiguous poses beginning at the simulation cache start frame.
struct BodyPoseCache {
    std::vector<CachedPose> Frames;
};
