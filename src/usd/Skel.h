#pragma once

#include "gpu/Transform.h"
#include "mesh/ArmatureDeformData.h"
#include "mesh/MorphTargetData.h"
#include "usd/Animation.h"
#include "usd/Conversion.h"
#include "usd/Geom.h"

#include <functional>
#include <set>

// UsdSkel skeletons, skins and blend shapes read into MeshEditor's frame.
namespace usd {
// A joint's constraint that MeshEditor's attributes hold, with its target prim's path, empty for none.
struct SceneBoneConstraint {
    uint32_t Joint;
    std::string Target;
    float Influence;
    std::optional<Matrix4> Inverse; // Of a Child Of constraint, absent for Copy Transforms
};
// A Skeleton prim, with its joints parents first.
struct SceneSkeleton {
    std::string Path;
    uint32_t Node;
    std::vector<std::string> Joints; // Joint paths
    std::vector<std::string> Names; // From jointNames, else the last element of each joint's path
    std::vector<uint32_t> Parents; // The parent joint of each joint, ~0u for a root
    std::vector<Transform> Rest; // Local, from restTransforms, else from bindTransforms
    std::vector<Matrix4> Bind; // In the skeleton's space
    std::vector<Channel> Channels; // Each joint's local translation, rotation and scale, owned by the joint
    std::string Animation; // The bound SkelAnimation prim's path, empty when it binds none
    std::vector<SceneBoneConstraint> Constraints; // In each joint's stack order
};

// The joint influences of each point of a mesh on the skin's joints.
struct SceneSkin {
    uint32_t Mesh;
    uint32_t Node; // Of the gprim it skins
    uint32_t Skeleton;
    Matrix4 GeomBind;
    std::vector<int32_t> Joints; // The skeleton joint of each of the skin's joints, or -1 for one the skeleton lacks, and empty where the skin's joints are the skeleton's
    std::vector<Matrix4> InverseBinds; // MeshEditor's held inverse bind matrix of each of the skin's joints, or empty
    ArmatureDeformData Deform;
};

// The blend shapes of a mesh as morph targets of its points.
struct SceneBlendShapes {
    uint32_t Mesh, Skeleton;
    std::vector<std::string> Names;
    std::vector<std::string> Paths; // The BlendShape prim of each target
    MorphTargetData Targets;
    std::optional<Channel> Weights; // Owned by the mesh
};

struct SceneAnimation {
    StageTime Time;
    std::vector<SceneSkeleton> Skeletons;
    std::vector<SceneSkin> Skins;
    std::vector<SceneBlendShapes> BlendShapes;
    std::vector<Channel> Channels; // Owned by scene nodes
};

// The Skeleton prim at the end of the chain, with the animation the chain binds.
// Absent when its joints list a child before its parent.
std::optional<SceneSkeleton> ReadSkeleton(std::span<const Prim> chain, std::string path, uint32_t node, const Conversion &, const StageTime &, const std::function<void(std::string)> &problem);

// The skeleton joint of a skin's joint index, through the skeleton joint of each of the skin's joints, which is empty when they match.
// -1 for an index past the skin's joints or a joint the skeleton lacks.
inline int32_t SkeletonJoint(int32_t index, uint32_t joint_count, std::span<const int32_t> joint_map) {
    if (index < 0 || uint32_t(index) >= joint_count) return -1;
    return joint_map.empty() ? index : joint_map[index];
}

// A mesh of the scene by the path of a gprim that draws it, with the gprim's node and the mesh's point count.
struct MeshRef {
    uint32_t Mesh, Node, Points;
};
// The paths of the SkelAnimation and BlendShape prims the skeletons and blend shapes read.
std::set<std::string, std::less<>> BindingReads(const SceneAnimation &);

// The skins and blend shapes of the meshes the bindings skin, reading arrays on this thread and converting them on workers.
void ReadSkins(const Stage &, std::span<const SkeletonBinding>, const std::function<std::optional<MeshRef>(std::string_view)> &mesh_of, const Conversion &, SceneAnimation &, const std::function<void(std::string)> &problem);
} // namespace usd
