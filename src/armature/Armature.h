#pragma once

#include "BoneConstraint.h"
#include "armature/BoneId.h"
#include "gpu/Transform.h"

#include <span>

struct AnimationChannel;

inline constexpr uint32_t InvalidBoneIndex{std::numeric_limits<uint32_t>::max()};

struct ArmatureBone {
    BoneId Id;
    BoneId ParentBoneId;
    std::optional<uint32_t> JointNodeIndex;
    std::string Name;
    Transform RestLocal;
    mat4 RestWorld{I4}, InvRestWorld{I4};
    uint32_t ParentIndex{InvalidBoneIndex}, FirstChild{InvalidBoneIndex}, NextSibling{InvalidBoneIndex};
};

struct ArmatureImportedSkin {
    uint32_t SkinIndex;
    std::optional<uint32_t> SkeletonNodeIndex, AnchorNodeIndex;
    std::string Name;
    std::vector<uint32_t> OrderedJointNodeIndices;
    std::vector<mat4> InverseBindMatrices;
};

struct Armature {
    uint32_t Version{1};
    BoneId NextBoneId{1};
    bool Dirty{false};

    std::vector<ArmatureBone> Bones;
    std::unordered_map<BoneId, uint32_t> BoneIdToIndex;
    std::vector<std::vector<uint32_t>> JointOrderToBoneIndex;
    std::vector<ArmatureImportedSkin> Skins;

    BoneId AllocateBoneId();
    std::optional<uint32_t> FindBoneIndex(BoneId) const;
    BoneId AddBone(std::string_view name, std::optional<BoneId> parent_bone_id, const Transform &rest_local, std::optional<uint32_t> joint_node_index = {});
    bool RemoveBone(BoneId bone_id);
    void FinalizeStructure();
    void RebuildCaches();
    void RecomputeRestWorld();
    void RecomputeInverseBindMatrices();
};

std::vector<uint32_t> CollectBonesForDeletion(const state::Registry &, state::Entity arm_obj_entity);

Transform ComposeWithDelta(const Transform &rest, const Transform &delta);

Transform AbsoluteToDelta(const Transform &rest, const Transform &absolute);

// Converts a bone channel between an absolute joint transform and the rest-relative delta.
// Cubic tangents take the linear part of the conversion.
void ConvertBoneChannel(AnimationChannel &, const Transform &rest, bool to_delta);

// For each joint j of skin `skin_slot`: out[j] = bone_pose_world[bone_for_j] * inverse_bind[j], or I4 if the joint maps to no bone.
void ComputeDeformMatrices(const Armature &, uint32_t skin_slot, std::span<const mat4> bone_pose_world, std::span<mat4> out);

// Applies each constraint of the stack with a target that has a world transform, in order, to `local`, a bone's unconstrained local transform.
// Performs calculations in armature-local space after `armature_world_inv` converts each target from world space, and preserves the scale of `local`.
Transform ApplyBoneConstraints(const state::Registry &, const BoneConstraints &, Transform local, const mat4 &parent_pose_world, const mat4 &armature_world_inv);

// Sets the rest position and rotation of each indexed bone, keeping the rest world transform of every other bone.
void SetRestLocals(Armature &, std::span<const std::pair<uint32_t, Transform>>);

// Returns each bone's display scale, in bone order.
// A non-leaf bone's scale is the minimum nonzero distance to a child, and a leaf bone takes its parent's scale or 1.0.
std::vector<float> ComputeBoneDisplayScales(const Armature &);

// Returns a basis whose Y axis follows `direction` with `roll` radians of axial rotation.
mat3 BoneVecRollToMat3(vec3 direction, float roll);
void BoneMat3ToVecRoll(const mat3 &m, vec3 &direction, float &roll);
