#pragma once

#include "animation/AnimationData.h"
#include "mesh/ArmatureDeformData.h"
#include "mesh/MorphTargetData.h"
#include "usd/Conversion.h"
#include "usd/Geom.h"

#include <set>

namespace usd {
// Empty target paths denote missing targets.
struct SceneBoneConstraint {
    uint32_t Joint;
    std::string Target;
    float Influence;
    std::optional<Matrix4> Inverse; // Only for Child Of constraints
};
// List parent joints before children.
struct SceneSkeleton {
    std::string Path;
    uint32_t Node;
    std::vector<std::string> Joints;
    std::vector<std::string> Names; // Use jointNames or the final path element.
    std::vector<std::string> BoneNames; // The names of bone entities where another entity holds a joint's name
    std::vector<uint32_t> Parents; // Root sentinel ~0u
    std::vector<Transform> Rest; // Local restTransforms or derived from bindTransforms
    std::vector<Matrix4> Bind; // In the skeleton's space
    std::vector<std::vector<AnimationChannel>> Tracks; // Bone deltas in joint order
    std::string Animation; // Empty path for unbound animations
    std::vector<uint32_t> SkinSlots; // First binding for each joint order, geometry bind and inverse bind set
    std::vector<SceneBoneConstraint> Constraints; // In each joint's stack order
};

struct SceneSkin {
    uint32_t Mesh;
    uint32_t Node;
    uint32_t Skeleton;
    Matrix4 GeomBind;
    bool DualQuaternion{};
    uint32_t Slot{};
    std::vector<int32_t> Joints; // Map skin to skeleton indices with -1 for missing joints and an empty map for identical lists.
    std::vector<Matrix4> InverseBinds; // Optional explicit inverse bind matrices per skin joint.
    ArmatureDeformData Deform;
};

struct SceneBlendShapes {
    uint32_t Mesh, Skeleton, Node;
    std::vector<std::string> Names;
    std::vector<std::string> Paths;
    MorphTargetData Targets;
    std::optional<AnimationChannel> Weights; // Owned by the mesh
};

struct SceneAnimation {
    StageTime Time;
    std::vector<SceneSkeleton> Skeletons;
    std::vector<SceneSkin> Skins;
    std::vector<SceneBlendShapes> BlendShapes;
};

// Return the chain's final skeleton and bound animation unless a joint precedes its parent.
std::optional<SceneSkeleton> ReadSkeleton(std::span<const Prim> chain, std::string path, uint32_t node, const Conversion &, const StageTime &, const std::function<void(std::string)> &problem);

// Use an empty map for identical joint orders.
// Return -1 for absent or out-of-range joints.
inline int32_t SkeletonJoint(int32_t index, uint32_t joint_count, std::span<const int32_t> joint_map) {
    if (index < 0 || uint32_t(index) >= joint_count) return -1;
    return joint_map.empty() ? index : joint_map[index];
}

struct MeshRef {
    uint32_t Mesh, Node, Points;
};
std::set<std::string, std::less<>> BindingReads(const SceneAnimation &);

// Fetch bound skin and blend arrays on this thread for worker conversion.
void ReadSkins(const Stage &, std::span<const SkeletonBinding>, const std::function<std::optional<MeshRef>(std::string_view)> &mesh_of, const Conversion &, SceneAnimation &, const std::function<void(std::string)> &problem);
} // namespace usd
