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
    std::optional<mat4> Bind;
    mat4 RestWorld{I4}, InvRestWorld{I4};
    uint32_t ParentIndex{InvalidBoneIndex}, FirstChild{InvalidBoneIndex}, NextSibling{InvalidBoneIndex};
};

struct ArmatureImportedSkin {
    uint32_t SkinIndex;
    std::optional<uint32_t> SkeletonNodeIndex, AnchorNodeIndex;
    std::string Name;
    std::vector<uint32_t> OrderedJointNodeIndices;
    std::vector<mat4> InverseBindMatrices;
    mat4 GeometryBind{I4};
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

// Convert between absolute joint transforms and rest-relative deltas using only the linear part for cubic tangents.
void ConvertBoneChannel(AnimationChannel &, const Transform &rest, bool to_delta);

// Write bone_pose_world[bone_for_j] * inverse_bind[j] per joint j of skin_slot, or I4 for unmapped joints.
void ComputeDeformMatrices(const Armature &, uint32_t skin_slot, std::span<const mat4> bone_pose_world, std::span<mat4> out, bool dual = false);

// Apply constraints in order in armature space while preserving local scale.
// Skip targets without world transforms.
Transform ApplyBoneConstraints(const state::Registry &, const BoneConstraints &, Transform local, const mat4 &parent_pose_world, const mat4 &armature_world_inv);

// Update indexed rest positions and rotations while preserving other bones' world rest transforms.
void SetRestLocals(Armature &, std::span<const std::pair<uint32_t, Transform>>);

// Return scales in bone order using the shortest nonzero distance to a child.
// Leaves inherit the parent's scale or default to 1.
std::vector<float> ComputeBoneDisplayScales(const Armature &);

// Return a basis with Y along direction and axial roll in radians.
mat3 BoneVecRollToMat3(vec3 direction, float roll);
void BoneMat3ToVecRoll(const mat3 &m, vec3 &direction, float &roll);
