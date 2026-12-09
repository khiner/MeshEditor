#include "usd/Physics.h"
#include "usd/Conversion.h"
#include "usd/Geom.h"
#include "usd/Kept.h"
#include "usd/Scene.h"

#include "TransformMath.h"
#include "numeric/MatrixMath.h"
#include "numeric/VectorMath.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <numbers>
#include <set>

namespace usd {
namespace {
constexpr float Pi = std::numbers::pi_v<float>, Radians = Pi / 180.f;

template<typename T> std::optional<T> AuthoredValue(Prim prim, std::string_view name) {
    const auto attribute = AttributeOf(prim, name);
    return attribute && IsAuthored(*attribute) ? Get<T>(*attribute) : std::nullopt;
}
template<typename T> T ValueOf(Prim prim, std::string_view name, T fallback) { return Get<T>(prim, name).value_or(fallback); }
std::optional<std::string> FirstTarget(Prim prim, std::string_view name) {
    const auto relationship = RelationshipOf(prim, name);
    if (!relationship) return {};
    auto targets = Targets(*relationship);
    return targets.empty() ? std::nullopt : std::optional{std::move(targets.front())};
}
quat ToQuat(const Quatf &q) { return {q.Real, q.Imaginary[0], q.Imaginary[1], q.Imaginary[2]}; }
std::optional<float> Finite(float value) { return std::isfinite(value) ? std::optional{value} : std::nullopt; }
uint8_t AxisOf(std::string_view token) { return token == "Y" ? 1u : token == "Z" ? 2u :
                                                                                   0u; }

// The volume of a shape in its own frame.
float VolumeOf(const PhysicsShape &shape) {
    return std::visit(
        [](const auto &s) -> float {
            using S = std::decay_t<decltype(s)>;
            if constexpr (std::is_same_v<S, physics::Box>) return s.Size.x * s.Size.y * s.Size.z;
            else if constexpr (std::is_same_v<S, physics::Sphere>) return 4.f / 3.f * Pi * s.Radius * s.Radius * s.Radius;
            else if constexpr (std::is_same_v<S, physics::Capsule>) return Pi * s.RadiusTop * s.RadiusTop * (s.Height + 4.f / 3.f * s.RadiusTop);
            else if constexpr (std::is_same_v<S, physics::Cylinder>) return Pi * s.Height / 3.f * (s.RadiusTop * s.RadiusTop + s.RadiusTop * s.RadiusBottom + s.RadiusBottom * s.RadiusBottom);
            else return 0.f;
        },
        shape
    );
}
// The volume a mesh's faces enclose, by the divergence theorem over a fan of each face.
float MeshVolume(const MeshData &data) {
    double volume = 0;
    for (uint32_t f = 0; f < data.FaceCount(); ++f) {
        const auto face = data.Face(f);
        const auto a = data.Positions[face[0]];
        for (size_t k = 1; k + 1 < face.size(); ++k) volume += Dot(a, Cross(data.Positions[face[k]], data.Positions[face[k + 1]]));
    }
    return float(std::abs(volume) / 6.0);
}

struct Reader {
    const Stage &S;
    const Conversion &C;
    Scene &Out;
    ScenePhysics &P;
    double Kilograms;
    std::map<std::string, uint32_t, std::less<>> NodeByPath{};
    std::map<std::string, uint32_t, std::less<>> MaterialByPath{};
    std::vector<float> MaterialDensities{}; // In kilograms per cubic meter
    std::map<std::string, uint32_t> ProblemCounts{};
    std::map<uint32_t, uint32_t> BodyByNode{};
    std::optional<std::vector<std::string>> HeldSystems{}; // The collision systems MeshEditor's attribute of the physics scene holds
    std::map<std::string, uint32_t, std::less<>> FilterByGroup{}; // The filter of each group that MeshEditor's attributes hold one of

    void Problem(std::string text) { ++ProblemCounts[std::move(text)]; }

    float Mass(double mass) const { return float(mass * Kilograms); }
    float Density(double density) const { return float(density * Kilograms / (C.Scale * C.Scale * C.Scale)); }

    // The node's transform in the scene.
    mat4 World(uint32_t node) const {
        mat4 world{1.f};
        for (; node != NoIndex; node = Out.Nodes[node].Parent) world = Out.Nodes[node].Transform * world;
        return world;
    }
    // The body of the node or of its closest ancestor.
    std::optional<uint32_t> BodyAbove(uint32_t node) const {
        for (; node != NoIndex; node = Out.Nodes[node].Parent) {
            if (const auto found = BodyByNode.find(node); found != BodyByNode.end()) return found->second;
        }
        return {};
    }

    // The physics material a collider binds for physics, read once by Material prim.
    std::optional<uint32_t> MaterialOf(std::string_view collider_path) {
        const auto material = BoundMaterial(S, collider_path, MaterialPurpose::Physics);
        if (!material || !HasApiSchema(*material, "PhysicsMaterialAPI")) return {};
        const auto path = Path(*material);
        if (const auto found = MaterialByPath.find(path); found != MaterialByPath.end()) return found->second;
        const auto index = uint32_t(P.Materials.size());
        // UsdPhysics combines by the average, and MeshEditor's attributes hold the other modes.
        const auto combine = [&](std::string_view name) {
            const auto token = ValueOf<Token>(*material, name, Token{std::string{CombineModeTokens[0]}}).Text;
            const auto found = std::ranges::find(CombineModeTokens, token);
            if (found == CombineModeTokens.end()) Problem(std::format("Physics material combine modes {} import as the average", token));
            return found == CombineModeTokens.end() ? PhysicsCombineMode::Average : PhysicsCombineMode(found - CombineModeTokens.begin());
        };
        P.Materials.push_back({
            .StaticFriction = ValueOf<float>(*material, "physics:staticFriction", 0),
            .DynamicFriction = ValueOf<float>(*material, "physics:dynamicFriction", 0),
            .Restitution = ValueOf<float>(*material, "physics:restitution", 0),
            .FrictionCombine = combine("mesheditor:frictionCombine"),
            .RestitutionCombine = combine("mesheditor:restitutionCombine"),
            .Name = DisplayName(*material),
        });
        MaterialDensities.push_back(Density(ValueOf<float>(*material, "physics:density", 0)));
        MaterialByPath.emplace(path, index);
        return index;
    }

    void ReadScene(Prim prim) {
        if (P.Gravity) return Problem("Physics scenes after the first are left out");
        const auto direction = ValueOf<Float3>(prim, "physics:gravityDirection", Float3{0, 0, 0});
        const auto magnitude = ValueOf<float>(prim, "physics:gravityMagnitude", -INFINITY);
        // A zero direction is the stage's down, and a negative magnitude is earth's gravity in meters.
        const auto down = direction == Float3{0, 0, 0} ? vec3{0, -1, 0} : Normalize(C.Direction(direction));
        P.Gravity = down * (magnitude < 0 ? 9.81f : float(magnitude * C.Scale));
        if (const auto attribute = AttributeOf(prim, "mesheditor:collisionSystems")) HeldSystems = GetArray<std::string>(*attribute);
    }

    void ReadBody(Prim prim, uint32_t node) {
        if (!ValueOf<bool>(prim, "physics:rigidBodyEnabled", true)) return Problem("Disabled rigid bodies import as static colliders");
        constexpr PhysicsMotion Default{};
        PhysicsBody body{
            .Node = node,
            .Motion = {
                .IsKinematic = ValueOf<bool>(prim, "physics:kinematicEnabled", false),
                .GravityFactor = ValueOf<float>(prim, "mesheditor:gravityFactor", Default.GravityFactor),
                .StartsAsleep = ValueOf<bool>(prim, "physics:startsAsleep", false),
                .LinearDamping = ValueOf<float>(prim, "mesheditor:linearDamping", Default.LinearDamping),
                .AngularDamping = ValueOf<float>(prim, "mesheditor:angularDamping", Default.AngularDamping),
            },
        };
        // MeshEditor's mass and inertia attributes hold the infinite ones, whose zero UsdPhysics computes instead.
        if (const auto mass = AuthoredValue<float>(prim, "mesheditor:mass")) body.Motion.Mass = Mass(*mass);
        else if (const auto mass = ValueOf<float>(prim, "physics:mass", 0); mass > 0) body.Motion.Mass = Mass(mass);
        if (const auto center = ValueOf<Float3>(prim, "physics:centerOfMass", Float3{-INFINITY, -INFINITY, -INFINITY}); std::isfinite(center[0])) body.Motion.CenterOfMass = C.Point(center);
        const auto infinite_inertia = AuthoredValue<Float3>(prim, "mesheditor:diagonalInertia");
        if (const auto inertia = infinite_inertia.value_or(ValueOf<Float3>(prim, "physics:diagonalInertia", Float3{0, 0, 0})); infinite_inertia || inertia != Float3{0, 0, 0}) {
            const float scale = float(Kilograms * C.Scale * C.Scale);
            body.Motion.InertiaDiagonal = vec3{inertia[0], inertia[1], inertia[2]} * scale;
            const auto axes = ValueOf<Quatf>(prim, infinite_inertia ? "mesheditor:principalAxes" : "physics:principalAxes", Quatf{{0, 0, 0}, 0});
            body.Motion.InertiaOrientation = Normalize(C.FrameRotation(axes == Quatf{{0, 0, 0}, 0} ? quat{1, 0, 0, 0} : ToQuat(axes)));
        }
        // Velocities are in the space of the node's parent, and MeshEditor's in the node's own frame.
        const auto local = Out.Nodes[node].Transform;
        const auto rotation = Inverse(Normalize(numeric::ToQuat(mat3{Normalize(vec3{local[0]}), Normalize(vec3{local[1]}), Normalize(vec3{local[2]})})));
        const auto velocity = ValueOf<Float3>(prim, "physics:velocity", Float3{0, 0, 0}), angular = ValueOf<Float3>(prim, "physics:angularVelocity", Float3{0, 0, 0});
        body.Velocity = {.Linear = Rotate(rotation, C.Point(velocity)), .Angular = Rotate(rotation, C.Direction(angular) * Radians)};
        BodyByNode.emplace(node, uint32_t(P.Bodies.size()));
        P.Bodies.push_back(std::move(body));
    }

    // The shape of the gprim node's collider and its volume, or none for a gprim of no collider shape.
    std::optional<std::pair<PhysicsCollider, float>> ShapeOf(Prim prim, uint32_t node) {
        const auto &content = Out.Nodes[node].Content;
        PhysicsCollider collider{.Node = node};
        if (const auto *shape = std::get_if<Shape>(&content)) {
            switch (shape->Type) {
                case ShapeType::Cube: collider.Shape = physics::Box{vec3{shape->Size}}; break;
                case ShapeType::Sphere: collider.Shape = physics::Sphere{shape->Radius}; break;
                case ShapeType::Capsule: collider.Shape = physics::Capsule{std::max(shape->Height, physics::MinShapeHeight), shape->TopRadius.value_or(shape->Radius), shape->Radius}; break;
                case ShapeType::Cylinder: collider.Shape = physics::Cylinder{std::max(shape->Height, physics::MinShapeHeight), shape->TopRadius.value_or(shape->Radius), shape->Radius}; break;
                case ShapeType::Cone: collider.Shape = physics::Cylinder{std::max(shape->Height, physics::MinShapeHeight), 0.f, shape->Radius}; break;
                case ShapeType::Plane: {
                    // MeshEditor's attributes hold the infinite sides of a plane.
                    const auto side = [&](std::string_view name, float size) {
                        const auto held = AuthoredValue<double>(prim, name);
                        return held && std::isinf(*held) ? std::nullopt : std::optional{size};
                    };
                    collider.Shape = physics::Plane{side("mesheditor:width", shape->Width), side("mesheditor:length", shape->Length), shape->Slot.DoubleSided};
                    break;
                }
            }
            const auto &o = shape->Orientation;
            if (o[0] != vec3{1, 0, 0} || o[1] != vec3{0, 1, 0} || o[2] != vec3{0, 0, 1}) collider.Rotation = Normalize(numeric::ToQuat(mat3{o[0], o[1], o[2]}));
            return std::pair{collider, VolumeOf(collider.Shape)};
        }
        const auto *mesh_index = std::get_if<uint32_t>(&content);
        if (!mesh_index || Out.Meshes[*mesh_index].Kind != MeshKind::Polygons) return {};
        const auto &data = Out.Meshes[*mesh_index].Data;
        const auto approximation = HasApiSchema(prim, "PhysicsMeshCollisionAPI") ? TokenOf(prim, "physics:approximation", "none") : std::string{"none"};
        if (approximation == "boundingCube" || approximation == "boundingSphere") {
            vec3 low{INFINITY}, high{-INFINITY};
            for (const auto &p : data.Positions) low = Min(low, p), high = Max(high, p);
            collider.Offset = (low + high) / 2.f;
            if (approximation == "boundingCube") {
                collider.Shape = physics::Box{high - low};
            } else {
                float radius = 0;
                for (const auto &p : data.Positions) radius = std::max(radius, Length(p - collider.Offset));
                collider.Shape = physics::Sphere{radius};
            }
            return std::pair{collider, VolumeOf(collider.Shape)};
        }
        if (approximation == "convexDecomposition") Problem("Convex decomposition colliders import as one convex hull");
        else if (approximation == "meshSimplification") Problem("Mesh simplification colliders import as the mesh itself");
        if (approximation == "convexHull" || approximation == "convexDecomposition") collider.Shape = physics::ConvexHull{};
        else collider.Shape = physics::TriangleMesh{};
        return std::pair{collider, MeshVolume(data)};
    }

    void ReadJoint(Prim prim, const std::string &type, const KeptPrim &kept) {
        const auto path = Path(prim);
        if (!ValueOf<bool>(prim, "physics:jointEnabled", true)) return Problem(std::format("Disabled {} prims are left out", type));
        // The frame of body i in the node of the prim its relationship targets, or in the scene for none.
        const auto frame = [&](int i) -> std::optional<JointFrame> {
            const auto target = FirstTarget(prim, std::format("physics:body{}", i));
            JointFrame f{.Node = NoIndex, .Position = C.Point(ValueOf<Float3>(prim, std::format("physics:localPos{}", i), Float3{0, 0, 0})), .Rotation = UnitRotation(C.FrameRotation(ToQuat(ValueOf<Quatf>(prim, std::format("physics:localRot{}", i), Quatf{{0, 0, 0}, 1}))))};
            if (!target) return f;
            const auto node = NodeByPath.find(*target);
            if (node == NodeByPath.end()) return {};
            f.Node = node->second;
            return f;
        };
        const auto frame0 = frame(0), frame1 = frame(1);
        if (!frame0 || !frame1) return Problem(std::format("{} prims of a body the load leaves out are left out", type));
        const auto body_of = [&](const JointFrame &f) { return f.Node == NoIndex ? std::nullopt : BodyAbove(f.Node); };
        if (!body_of(*frame0) && !body_of(*frame1)) return Problem(std::format("{} prims between two static prims are left out", type));
        // The owner frame is in a body or a static collider, so a joint whose body 0 is in neither swaps its frames.
        const auto anchored = [&](const JointFrame &f) {
            for (auto node = f.Node; node != NoIndex; node = Out.Nodes[node].Parent) {
                if (BodyByNode.contains(node) || std::ranges::contains(P.Colliders, node, &PhysicsCollider::Node)) return true;
            }
            return false;
        };
        const bool swapped = !anchored(*frame0);
        // The prim's display name is the owner frame's name, and MeshEditor's attribute holds the connected frame's.
        const auto name = DisplayName(prim);
        const auto connected_name = swapped ? std::string{} : ValueOf<std::string>(prim, "mesheditor:connectedName", "");
        PhysicsJointPrim joint{.Path = path, .Name = name, .ConnectedName = connected_name.empty() ? std::format("{} connected", name) : connected_name, .Owner = swapped ? *frame1 : *frame0, .Connected = swapped ? *frame0 : *frame1, .EnableCollision = ValueOf<bool>(prim, "physics:collisionEnabled", false), .Swapped = swapped, .Kept = kept};
        // MeshEditor's attribute holds the place of each frame among its siblings.
        if (const auto attribute = swapped ? std::nullopt : AttributeOf(prim, "mesheditor:framePlaces")) {
            if (const auto places = GetArray<int32_t>(*attribute); places && places->Elements.size() == 2u) {
                if (places->Elements[0] >= 0) joint.Owner.Place = uint32_t(places->Elements[0]);
                if (places->Elements[1] >= 0) joint.Connected.Place = uint32_t(places->Elements[1]);
            }
        }
        // Break forces and torques carry mass, and torques a lever arm.
        joint.BreakForce = Finite(ValueOf<float>(prim, "physics:breakForce", INFINITY) * float(Kilograms * C.Scale));
        joint.BreakTorque = Finite(ValueOf<float>(prim, "physics:breakTorque", INFINITY) * float(Kilograms * C.Scale * C.Scale));
        auto &limits = joint.Description.Limits;
        const float sign = swapped ? -1.f : 1.f;
        // A range of the owner frame, negated for a swapped joint.
        const auto range = [&](std::optional<float> low, std::optional<float> high) {
            return swapped ? std::pair{high ? std::optional{-*high} : std::nullopt, low ? std::optional{-*low} : std::nullopt} : std::pair{low, high};
        };
        const auto lock = [&](bool linear, std::vector<uint8_t> axes) {
            limits.push_back(linear ? PhysicsJointLimit{.LinearAxes = std::move(axes), .Min = 0.f, .Max = 0.f} : PhysicsJointLimit{.AngularAxes = std::move(axes), .Min = 0.f, .Max = 0.f});
        };
        const auto limit = [&](bool linear, std::vector<uint8_t> axes, std::optional<float> low, std::optional<float> high) {
            if (!low && !high) return;
            const auto [min, max] = range(low, high);
            limits.push_back(linear ? PhysicsJointLimit{.LinearAxes = std::move(axes), .Min = min, .Max = max} : PhysicsJointLimit{.AngularAxes = std::move(axes), .Min = min, .Max = max});
        };
        const auto others = [](uint8_t axis) { return std::vector<uint8_t>{uint8_t((axis + 1u) % 3u), uint8_t((axis + 2u) % 3u)}; };
        const auto axis = AxisOf(TokenOf(prim, "physics:axis", "X"));
        const float length = float(C.Scale);
        if (type == "PhysicsRevoluteJoint" || type == "PhysicsPrismaticJoint") {
            const bool revolute = type == "PhysicsRevoluteJoint";
            const float unit = revolute ? Radians : length;
            lock(!revolute, others(axis));
            lock(revolute, {0, 1, 2});
            const auto low = Finite(ValueOf<float>(prim, "physics:lowerLimit", -INFINITY)), high = Finite(ValueOf<float>(prim, "physics:upperLimit", INFINITY));
            limit(!revolute, {axis}, low ? std::optional{*low * unit} : std::nullopt, high ? std::optional{*high * unit} : std::nullopt);
        } else if (type == "PhysicsSphericalJoint") {
            lock(true, {0, 1, 2});
            const float cone0 = ValueOf<float>(prim, "physics:coneAngle0Limit", -1), cone1 = ValueOf<float>(prim, "physics:coneAngle1Limit", -1);
            if (cone0 >= 0 && cone0 == cone1) {
                limits.push_back({.AngularAxes = others(axis), .Max = cone0 * Radians});
            } else {
                if (cone0 >= 0 && cone1 >= 0) Problem("Elliptic cone limits import as a limit about each swing axis");
                // Cone 0 swings the axis toward the next axis, about the axis after that, and cone 1 toward the axis after next, about the next.
                if (cone0 >= 0) limit(false, {uint8_t((axis + 2u) % 3u)}, -cone0 * Radians, cone0 * Radians);
                if (cone1 >= 0) limit(false, {uint8_t((axis + 1u) % 3u)}, -cone1 * Radians, cone1 * Radians);
            }
        } else if (type == "PhysicsFixedJoint") {
            lock(true, {0, 1, 2});
            lock(false, {0, 1, 2});
        } else if (type == "PhysicsDistanceJoint") {
            const float low = ValueOf<float>(prim, "physics:minDistance", -1), high = ValueOf<float>(prim, "physics:maxDistance", -1);
            if (low >= 0 || high >= 0) limits.push_back({.LinearAxes = {0, 1, 2}, .Min = low >= 0 ? std::optional{low * length} : std::nullopt, .Max = high >= 0 ? std::optional{high * length} : std::nullopt});
        } else if (type != "PhysicsJoint") {
            return Problem(std::format("{} prims are left out", type));
        }
        std::set<std::string_view> grouped; // The degrees of freedom of limits read with their group's first
        for (const auto &api : ApiSchemas(prim)) {
            if (api.starts_with("PhysicsLimitAPI:")) {
                const auto dof = std::string_view{api}.substr(16);
                const auto prefix = std::format("limit:{}:physics:", dof);
                const float low = ValueOf<float>(prim, prefix + "low", -INFINITY), high = ValueOf<float>(prim, prefix + "high", INFINITY);
                const auto at = std::ranges::find(DofTokens, dof);
                if ((dof != "distance" && at == DofTokens.end()) || grouped.contains(dof)) continue;
                const bool linear = dof == "distance" || at - DofTokens.begin() < 3;
                const auto count = limits.size();
                if (dof == "distance") {
                    limits.push_back({.LinearAxes = {0, 1, 2}, .Min = low >= 0 && std::isfinite(low) ? std::optional{low * length} : std::nullopt, .Max = std::isfinite(high) ? std::optional{high * length} : std::nullopt});
                } else {
                    // MeshEditor's attribute of a limit's first degree of freedom lists the degrees of freedom of a limit of several axes in order, which share its range.
                    std::vector<uint8_t> axes{uint8_t((at - DofTokens.begin()) % 3)};
                    const auto group = AttributeOf(prim, std::format("mesheditor:limit:{}:axes", dof));
                    if (const auto members = group ? GetArray<Token>(*group) : std::nullopt) {
                        axes.clear();
                        for (const auto &member : *members) {
                            const auto found = std::ranges::find(DofTokens, member.Text);
                            if (found == DofTokens.end() || (found - DofTokens.begin() < 3) != linear) continue;
                            axes.push_back(uint8_t((found - DofTokens.begin()) % 3));
                            grouped.insert(*found);
                        }
                    }
                    const float unit = linear ? length : Radians;
                    // A low limit above the high one locks the axes.
                    if (low > high) lock(linear, std::move(axes));
                    else limit(linear, std::move(axes), Finite(low * unit), Finite(high * unit));
                }
                if (limits.size() == count) continue;
                // MeshEditor's attributes hold a soft limit's spring, whose gains carry mass and are per degree as a force drive's.
                const float gain = float(Kilograms) * (linear ? 1.f : float(C.Scale * C.Scale) * (1.f / Radians));
                if (const auto stiffness = AuthoredValue<float>(prim, std::format("mesheditor:limit:{}:stiffness", dof))) limits.back().Stiffness = *stiffness * gain;
                limits.back().Damping = ValueOf<float>(prim, std::format("mesheditor:limit:{}:damping", dof), 0) * gain;
            } else if (api.starts_with("PhysicsDriveAPI:")) {
                const auto dof = std::string_view{api}.substr(16);
                const auto prefix = std::format("drive:{}:physics:", dof);
                const auto at = std::ranges::find(DofTokens, dof);
                const bool linear = dof == "linear" || (at != DofTokens.end() && at - DofTokens.begin() < 3);
                if (at == DofTokens.end() && dof != "linear" && dof != "angular") continue;
                const auto drive_axis = at == DofTokens.end() ? axis : uint8_t((at - DofTokens.begin()) % 3);
                const bool acceleration = TokenOf(prim, prefix + "type", "force") == "acceleration";
                // Force-mode gains and force limits carry mass, and angular gains are per degree.
                const float mass = acceleration ? 1.f : float(Kilograms), lever = linear ? length : length * length, per_angle = linear ? 1.f : 1.f / Radians;
                const float max_force = ValueOf<float>(prim, prefix + "maxForce", INFINITY);
                joint.Description.Drives.push_back({
                    .Type = linear ? PhysicsDriveType::Linear : PhysicsDriveType::Angular,
                    .Mode = acceleration ? PhysicsDriveMode::Acceleration : PhysicsDriveMode::Force,
                    .Axis = drive_axis,
                    .MaxForce = std::isfinite(max_force) ? max_force * float(Kilograms) * lever : std::numeric_limits<float>::max(),
                    .PositionTarget = sign * ValueOf<float>(prim, prefix + "targetPosition", 0) * (linear ? length : Radians),
                    .VelocityTarget = sign * ValueOf<float>(prim, prefix + "targetVelocity", 0) * (linear ? length : Radians),
                    .Stiffness = ValueOf<float>(prim, prefix + "stiffness", 0) * mass * (linear || acceleration ? 1.f : float(C.Scale * C.Scale) * per_angle),
                    .Damping = ValueOf<float>(prim, prefix + "damping", 0) * mass * (linear || acceleration ? 1.f : float(C.Scale * C.Scale) * per_angle),
                });
            }
        }
        // MeshEditor's attributes hold the description's name where it differs from the joint's, and the index of a description that several joints share.
        joint.Description.Name = AuthoredValue<std::string>(prim, "mesheditor:descriptionName").value_or(joint.Name);
        if (const auto shared = AuthoredValue<int32_t>(prim, "mesheditor:description"); shared && *shared >= 0) joint.SharedDescription = uint32_t(*shared);
        P.Joints.push_back(std::move(joint));
    }

    // MeshEditor's attributes hold a filter of each group, with its systems by index into the physics scene's list of them.
    void ReadHeldGroups(std::span<const PhysicsPrim> groups) {
        P.Systems = *HeldSystems;
        const auto systems = [&](Prim prim, std::string_view name) {
            const auto attribute = AttributeOf(prim, name);
            const auto indices = attribute ? GetArray<int32_t>(*attribute) : std::nullopt;
            std::vector<uint32_t> out;
            for (const auto i : indices ? indices->Elements : std::span<const int32_t>{}) {
                if (i >= 0 && size_t(i) < P.Systems.size()) out.push_back(uint32_t(i));
            }
            return out;
        };
        for (const auto &group : groups) {
            const auto mode = std::ranges::find(CollideModeTokens, TokenOf(group.P, "mesheditor:collideMode", CollideModeTokens[0]));
            FilterByGroup.emplace(Path(group.P), uint32_t(P.Filters.size()));
            P.Filters.push_back({
                .Systems = systems(group.P, "mesheditor:systems"),
                .Mode = mode == CollideModeTokens.end() ? CollideMode::All : CollideMode(mode - CollideModeTokens.begin()),
                .CollideSystems = systems(group.P, "mesheditor:collideSystems"),
                .Name = DisplayName(group.P),
            });
        }
        for (auto &collider : P.Colliders) {
            for (const auto &group : groups) {
                const auto path = Path(group.P);
                if (!CollectionIncludes(S, path + ".collection:colliders", collider.Path)) continue;
                collider.Filter = FilterByGroup.at(path);
                break;
            }
        }
    }

    void ReadGroups(std::span<const PhysicsPrim> groups) {
        if (HeldSystems) return ReadHeldGroups(groups);
        // Groups of one merge name share one collision system.
        std::vector<uint32_t> system_of_group;
        std::map<std::string, uint32_t> system_by_merge;
        for (const auto &group : groups) {
            const auto path = Path(group.P);
            const auto merge = ValueOf<std::string>(group.P, "physics:mergeGroup", "");
            if (!merge.empty()) {
                const auto [it, inserted] = system_by_merge.try_emplace(merge, uint32_t(P.Systems.size()));
                if (inserted) P.Systems.push_back(merge);
                system_of_group.push_back(it->second);
            } else {
                system_of_group.push_back(uint32_t(P.Systems.size()));
                P.Systems.push_back(DisplayName(group.P));
            }
        }
        std::map<std::string, uint32_t, std::less<>> group_by_path;
        for (uint32_t g = 0; g < groups.size(); ++g) group_by_path.emplace(Path(groups[g].P), g);
        // Each collider's filter is its groups' systems, colliding with the systems its groups filter or, for an inverted group, only with those.
        std::map<PhysicsFilter, uint32_t, decltype([](const PhysicsFilter &a, const PhysicsFilter &b) { return std::tie(a.Systems, a.Mode, a.CollideSystems) < std::tie(b.Systems, b.Mode, b.CollideSystems); })> filters;
        for (auto &collider : P.Colliders) {
            const auto &path = collider.Path;
            PhysicsFilter filter;
            std::set<uint32_t> collide;
            bool inverted{false}, plain{false};
            for (uint32_t g = 0; g < groups.size(); ++g) {
                if (!CollectionIncludes(S, Path(groups[g].P) + ".collection:colliders", path)) continue;
                if (!std::ranges::contains(filter.Systems, system_of_group[g])) filter.Systems.push_back(system_of_group[g]);
                const bool invert = ValueOf<bool>(groups[g].P, "physics:invertFilteredGroups", false);
                (invert ? inverted : plain) = true;
                if (const auto filtered = RelationshipOf(groups[g].P, "physics:filteredGroups")) {
                    for (const auto &target : Targets(*filtered)) {
                        if (const auto found = group_by_path.find(target); found != group_by_path.end()) collide.insert(system_of_group[found->second]);
                    }
                }
            }
            if (filter.Systems.empty()) continue;
            if (inverted && plain) Problem("Colliders in both inverted and plain collision groups take the inverted groups' filter");
            std::ranges::sort(filter.Systems);
            filter.CollideSystems.assign(collide.begin(), collide.end());
            filter.Mode = inverted ? CollideMode::Allowlist : filter.CollideSystems.empty() ? CollideMode::All :
                                                                                              CollideMode::Blocklist;
            const auto [it, inserted] = filters.try_emplace(filter, uint32_t(P.Filters.size()));
            if (inserted) P.Filters.push_back(filter);
            collider.Filter = it->second;
        }
    }
};
// The bodies of each articulation root prim, by its path, as OpenUSD's physics parse gathers them.
// The bodies at and under the root, or under the one body of a root joint to the world, join every body that enabled joints reach from them.
// A joint excluded from articulation joins its other body without reaching past it, and a body that an earlier articulation holds starts no new reach.
std::map<std::string, std::set<uint32_t>, std::less<>> ArticulationBodies(const Reader &reader, std::span<const PhysicsPrim> prims) {
    struct Link {
        std::array<std::optional<uint32_t>, 2> Bodies;
        bool Excluded;
    };
    std::vector<Link> links;
    const auto body_at = [&](const std::optional<std::string> &path) -> std::optional<uint32_t> {
        const auto node = path ? reader.NodeByPath.find(*path) : reader.NodeByPath.end();
        return node == reader.NodeByPath.end() ? std::nullopt : reader.BodyAbove(node->second);
    };
    for (const auto &prim : prims) {
        const auto type = TypeName(prim.P);
        if (!IsPhysicsJoint(type) || !ValueOf<bool>(prim.P, "physics:jointEnabled", true)) continue;
        links.push_back({{body_at(FirstTarget(prim.P, "physics:body0")), body_at(FirstTarget(prim.P, "physics:body1"))}, ValueOf<bool>(prim.P, "physics:excludeFromArticulation", false)});
    }
    std::set<uint32_t> reached;
    std::map<std::string, std::set<uint32_t>, std::less<>> articulations;
    for (const auto &prim : prims) {
        if (!HasApiSchema(prim.P, "PhysicsArticulationRootAPI")) continue;
        auto base = prim.Path;
        if (IsPhysicsJoint(TypeName(prim.P))) {
            const auto body0 = FirstTarget(prim.P, "physics:body0"), body1 = FirstTarget(prim.P, "physics:body1");
            if (!body0 != !body1) base = body0 ? *body0 : *body1;
        }
        auto &bodies = articulations[prim.Path];
        const auto reach = [&](this auto &&self, uint32_t body) -> void {
            if (!reached.insert(body).second) return;
            bodies.insert(body);
            for (const auto &link : links) {
                for (const uint32_t side : {0u, 1u}) {
                    const auto other = link.Bodies[1u - side];
                    if (link.Bodies[side] != body || !other) continue;
                    if (link.Excluded) bodies.insert(*other);
                    else self(*other);
                }
            }
        };
        for (uint32_t body = 0; body < reader.P.Bodies.size(); ++body) {
            if (HasPrefix(reader.Out.Nodes[reader.P.Bodies[body].Node].Path, base)) reach(body);
        }
    }
    return articulations;
}
} // namespace

bool IsPhysicsJoint(std::string_view type) { return type.starts_with("Physics") && type.ends_with("Joint"); }

bool IsPhysicsPrim(std::string_view type, std::span<const std::string> api_schemas) {
    return type.starts_with("Physics") || std::ranges::any_of(api_schemas, [](std::string_view api) { return api == "PhysicsRigidBodyAPI" || api == "PhysicsCollisionAPI" || api == "PhysicsFilteredPairsAPI" || api == "PhysicsArticulationRootAPI"; });
}

void ReadPhysics(const Stage &stage, const Conversion &conversion, std::span<const PhysicsPrim> prims, Scene &scene) {
    Reader reader{.S = stage, .C = conversion, .Out = scene, .P = scene.Physics, .Kilograms = KilogramsPerUnit(stage)};
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (scene.Nodes[n].Prototype == NoIndex) reader.NodeByPath.emplace(scene.Nodes[n].Path, n);
    }
    std::vector<PhysicsPrim> groups;
    for (const auto &prim : prims) {
        const auto apis = ApiSchemas(prim.P);
        const auto has = [&](std::string_view api) { return std::ranges::contains(apis, api); };
        if (TypeName(prim.P) == "PhysicsScene") reader.ReadScene(prim.P);
        if (has("PhysicsRigidBodyAPI") && prim.Node != NoIndex) reader.ReadBody(prim.P, prim.Node);
        if (has("PhysicsArticulationRootAPI")) reader.Problem("Articulation roots import as joints of their bodies");
    }
    // A collider's mass is its own, else its density's, else its body's density's, else its material's density's, over its volume in the scene.
    std::vector<std::optional<float>> body_density(scene.Physics.Bodies.size());
    for (const auto &prim : prims) {
        const auto found = reader.BodyByNode.find(prim.Node);
        if (prim.Node == NoIndex || found == reader.BodyByNode.end() || !HasApiSchema(prim.P, "PhysicsMassAPI")) continue;
        if (const auto density = ValueOf<float>(prim.P, "physics:density", 0); density > 0) body_density[found->second] = reader.Density(density);
    }
    std::vector<std::optional<float>> body_mass(scene.Physics.Bodies.size());
    std::vector<bool> folded; // By collider
    for (const auto &prim : prims) {
        const auto type = TypeName(prim.P);
        if (type == "PhysicsCollisionGroup") {
            groups.push_back(prim);
            continue;
        }
        if (IsPhysicsJoint(type)) continue;
        if (!HasApiSchema(prim.P, "PhysicsCollisionAPI")) continue;
        if (prim.Node == NoIndex || !IsSchema(prim.P, "Gprim")) {
            reader.Problem("Collision APIs on prims other than gprims are left out");
            continue;
        }
        if (!ValueOf<bool>(prim.P, "physics:collisionEnabled", true)) {
            reader.Problem("Disabled colliders are left out");
            continue;
        }
        auto shape = reader.ShapeOf(prim.P, prim.Node);
        if (!shape) {
            reader.Problem(std::format("{} colliders are left out", type));
            continue;
        }
        auto &[collider, volume] = *shape;
        collider.Path = prim.Path;
        collider.Material = reader.MaterialOf(Path(prim.P));
        collider.Trigger = ValueOf<bool>(prim.P, "mesheditor:trigger", false);
        // A trigger adds no mass to its body.
        if (const auto body = collider.Trigger ? std::nullopt : reader.BodyAbove(prim.Node)) {
            const auto world = ToMat3(reader.World(prim.Node));
            const float scene_volume = volume * std::abs(Determinant(world));
            std::optional<float> mass;
            if (const auto own = HasApiSchema(prim.P, "PhysicsMassAPI") ? ValueOf<float>(prim.P, "physics:mass", 0) : 0.f; own > 0) mass = reader.Mass(own);
            else if (const auto density = HasApiSchema(prim.P, "PhysicsMassAPI") ? ValueOf<float>(prim.P, "physics:density", 0) : 0.f; density > 0) mass = reader.Density(density) * scene_volume;
            else if (body_density[*body]) mass = *body_density[*body] * scene_volume;
            else if (collider.Material && reader.MaterialDensities[*collider.Material] > 0) mass = reader.MaterialDensities[*collider.Material] * scene_volume;
            if (mass) body_mass[*body] = body_mass[*body].value_or(0.f) + *mass;
        }
        scene.Physics.Colliders.push_back(std::move(collider));
        folded.push_back(TokenOf(prim.P, "purpose", "default") == "guide" && ValueOf<bool>(prim.P, PartOfParentName, false));
    }
    for (uint32_t b = 0; b < body_mass.size(); ++b) {
        auto &motion = scene.Physics.Bodies[b].Motion;
        if (!motion.Mass && body_mass[b]) motion.Mass = *body_mass[b];
    }
    if (!groups.empty() || reader.HeldSystems) reader.ReadGroups(groups);
    // MeshEditor's relationships hold a compound trigger's nodes and filter.
    for (const auto &prim : prims) {
        const auto nodes = prim.Node == NoIndex ? std::nullopt : RelationshipOf(prim.P, "mesheditor:triggerNodes");
        if (!nodes) continue;
        PhysicsTrigger trigger{.Node = prim.Node};
        for (const auto &target : Targets(*nodes)) {
            if (const auto found = reader.NodeByPath.find(target); found != reader.NodeByPath.end()) trigger.Nodes.push_back(found->second);
        }
        if (const auto filter = FirstTarget(prim.P, "mesheditor:triggerFilter")) {
            if (const auto found = reader.FilterByGroup.find(*filter); found != reader.FilterByGroup.end()) trigger.Filter = found->second;
        }
        scene.Physics.Triggers.push_back(std::move(trigger));
    }
    // A guide gprim that MeshEditor's attribute marks as part of its parent's object holds the collider of its parent's node and loads as no object of its own.
    // Its translation is the collider's offset, its scale a box's size, and its mesh a mesh collider's.
    for (size_t c = 0; c < folded.size(); ++c) {
        if (!folded[c]) continue;
        auto &collider = scene.Physics.Colliders[c];
        auto &guide = scene.Nodes[collider.Node];
        const auto local = guide.Ops.value_or(ToTransform(guide.Transform));
        auto *box = std::get_if<physics::Box>(&collider.Shape);
        const auto *mesh = std::get_if<uint32_t>(&guide.Content);
        if (guide.Parent == NoIndex || collider.Rotation || bool(mesh) != IsMeshBackedShape(collider.Shape) || local.R != quat{1, 0, 0, 0} || (!box && local.S != vec3{1})) continue;
        if (box) box->Size *= local.S;
        if (mesh) collider.Mesh = *mesh;
        collider.Offset += local.P;
        collider.Node = guide.Parent;
        guide.Dropped = true;
    }
    // The nodes a filtered pair's owner or target stands for: a body prim's body, a collider prim's collider, and an articulation's bodies.
    std::map<std::string, std::set<uint32_t>, std::less<>> physics_nodes;
    for (const auto &body : scene.Physics.Bodies) physics_nodes[scene.Nodes[body.Node].Path].insert(body.Node);
    for (const auto &collider : scene.Physics.Colliders) {
        if (!physics_nodes.contains(collider.Path)) physics_nodes[collider.Path].insert(collider.Node);
    }
    for (const auto &[path, bodies] : ArticulationBodies(reader, prims)) {
        for (const auto body : bodies) physics_nodes[path].insert(scene.Physics.Bodies[body].Node);
    }
    const auto nodes_of = [&](std::string_view path) {
        const auto found = physics_nodes.find(path);
        if (found == physics_nodes.end()) reader.Problem("Filtered pairs of prims other than bodies, colliders and articulations are left out");
        return found == physics_nodes.end() ? std::set<uint32_t>{} : found->second;
    };
    std::map<uint32_t, std::set<uint32_t>> exclusions; // The nodes each node never collides with
    for (const auto &prim : prims) {
        const auto pairs = HasApiSchema(prim.P, "PhysicsFilteredPairsAPI") ? RelationshipOf(prim.P, "physics:filteredPairs") : std::nullopt;
        if (!pairs) continue;
        const auto owners = nodes_of(prim.Path);
        if (owners.empty()) continue;
        for (const auto &target : Targets(*pairs)) {
            for (const auto other : nodes_of(target)) {
                for (const auto owner : owners) {
                    if (owner != other) exclusions[owner].insert(other);
                }
            }
        }
    }
    for (const auto &[node, others] : exclusions) scene.Physics.Exclusions.push_back({.Node = node, .Nodes = {others.begin(), others.end()}});
    for (const auto &prim : prims) {
        const auto type = TypeName(prim.P);
        if (IsPhysicsJoint(type)) reader.ReadJoint(prim.P, type, Keep(prim.P, PropertyNames(prim.P)));
        else if (type == "PhysicsScene" || type == "PhysicsCollisionGroup") scene.Physics.Kept.emplace_back(Path(prim.P), Keep(prim.P, PropertyNames(prim.P)));
    }
    for (const auto &[text, count] : reader.ProblemCounts) scene.Problems.push_back(count > 1u ? std::format("{} ({} prims)", text, count) : text);
}
} // namespace usd
