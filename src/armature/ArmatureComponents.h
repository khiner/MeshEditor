#pragma once

#include "Range.h"
#include "armature/ArmatureSchema.h"
#include "armature/BoneId.h"
#include "gpu/Transform.h"
#include "state/Entity.h"

struct ArmatureObject {
    state::Entity Entity;
    std::vector<state::Entity> BoneEntities;
    state::Entity JointEntity{state::Null};
};

// Identify the armature for a shared joint sphere excluded from silhouette and normal mesh iteration.
struct BoneJoint {
    state::Entity ArmatureObjectEntity;
};

struct BoneSubPartOf {
    state::Entity BoneEntity;
    bool IsTip;
};

struct BoneJointEntities {
    state::Entity Head{state::Null}, Tail{state::Null};
};

// Retain the armature's Selected/Active state throughout Edit/Pose mode.
struct BoneActive {};

struct ArmatureModifier {
    state::Entity ArmatureEntity, ArmatureObjectEntity;
    uint32_t SkinSlot{0};
    bool DualQuaternion{};
};

struct BoneIndex {
    uint32_t Index;
};

// Separate display length from unit scale to preserve child positions during forward kinematics.
struct BoneDisplayScale {
    float Value;
};

// Supports direct glTF joint and mesh nodes independently of skin deformation.
struct BoneAttachment {
    state::Entity ArmatureEntity;
    BoneId Bone;
};

// Identity represents the rest pose.
struct BoneDelta {
    Transform Value;
};

// Derived on each armature object from its bone deltas and the shared rest pose.
struct ArmaturePoseState {
    std::vector<mat4> BonePoseWorld;
    std::array<std::vector<Range>, 2> Palettes; // Linear, dual quaternion
    Range Palette(const ArmatureModifier &m) const {
        const auto &ranges = Palettes[m.DualQuaternion];
        return m.SkinSlot < ranges.size() ? ranges[m.SkinSlot] : Range{};
    }
};
