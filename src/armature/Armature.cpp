#include "armature/Armature.h"
#include "TransformMath.h"
#include "animation/AnimationData.h"
#include "armature/ArmatureComponents.h"
#include "scene/Entity.h"
#include "scene/WorldTransform.h"
#include "selection/BoneSelection.h"

#include "state/Registry.h"

#include <format>

BoneId Armature::AllocateBoneId() {
    if (NextBoneId == InvalidBoneId) throw std::runtime_error{"Armature bone ID allocator overflowed."};
    return NextBoneId++;
}

std::optional<uint32_t> Armature::FindBoneIndex(BoneId bone_id) const {
    if (bone_id == InvalidBoneId) return {};
    if (const auto it = BoneIdToIndex.find(bone_id); it != BoneIdToIndex.end()) return it->second;
    return {};
}

BoneId Armature::AddBone(std::string_view name, std::optional<BoneId> parent_bone_id, const Transform &rest_local, std::optional<uint32_t> joint_node_index) {
    const auto bone_id = AllocateBoneId();
    Bones.emplace_back(ArmatureBone{
        .Id = bone_id,
        .ParentBoneId = parent_bone_id.value_or(InvalidBoneId),
        .JointNodeIndex = joint_node_index,
        .Name = name.empty() ? std::format("Bone{}", Bones.size()) : std::string(name),
        .RestLocal = rest_local,
    });
    BoneIdToIndex[bone_id] = Bones.size() - 1;
    Dirty = true;
    return bone_id;
}

bool Armature::RemoveBone(BoneId bone_id) {
    const auto it = BoneIdToIndex.find(bone_id);
    if (it == BoneIdToIndex.end()) return false;

    const auto index = it->second;

    // Preserve each child's world rest pose while reparenting it to the removed bone's parent.
    const auto parent_id = Bones[index].ParentBoneId;
    const auto &deleted_rest = Bones[index].RestLocal;
    for (auto &bone : Bones) {
        if (bone.ParentBoneId == bone_id) {
            bone.ParentBoneId = parent_id;
            bone.RestLocal = ComposeLocalTransforms(deleted_rest, bone.RestLocal);
        }
    }

    Bones.erase(Bones.begin() + index);

    BoneIdToIndex.clear();
    for (uint32_t i = 0; i < Bones.size(); ++i) BoneIdToIndex[Bones[i].Id] = i;

    Dirty = true;
    return true;
}

void Armature::RebuildCaches() {
    BoneIdToIndex.clear();
    BoneIdToIndex.reserve(Bones.size());

    std::unordered_map<uint32_t, uint32_t> joint_to_bone;
    for (uint32_t i = 0; i < Bones.size(); ++i) {
        Bones[i].ParentIndex = Bones[i].FirstChild = Bones[i].NextSibling = InvalidBoneIndex;
        BoneIdToIndex.emplace(Bones[i].Id, i);
        if (Bones[i].JointNodeIndex) joint_to_bone[*Bones[i].JointNodeIndex] = i;
    }
    for (uint32_t i = 0; i < Bones.size(); ++i) {
        if (Bones[i].ParentBoneId == InvalidBoneId) continue;
        const auto parent = BoneIdToIndex.find(Bones[i].ParentBoneId)->second;
        Bones[i].ParentIndex = parent;
        Bones[i].NextSibling = Bones[parent].FirstChild;
        Bones[parent].FirstChild = i;
    }

    JointOrderToBoneIndex.assign(Skins.size(), {});
    for (uint32_t s = 0; s < Skins.size(); ++s) {
        const auto &joints = Skins[s].OrderedJointNodeIndices;
        auto &joint_map = JointOrderToBoneIndex[s];
        joint_map.resize(joints.size(), InvalidBoneIndex);
        for (uint32_t j = 0; j < joints.size(); ++j) {
            if (const auto it = joint_to_bone.find(joints[j]); it != joint_to_bone.end()) {
                joint_map[j] = it->second;
            }
        }
    }

    RecomputeRestWorld();
}

void Armature::FinalizeStructure() {
    if (!Dirty) return;

    ++Version;

    if (Bones.empty()) {
        BoneIdToIndex.clear();
        JointOrderToBoneIndex.clear();
        Dirty = false;
        return;
    }

    RebuildCaches();

    Dirty = false;
}

void Armature::RecomputeRestWorld() {
    for (auto &bone : Bones) {
        const auto local = ToMatrix(bone.RestLocal);
        const auto parent = bone.ParentIndex;
        bone.RestWorld = parent == InvalidBoneIndex ? local : Bones[parent].RestWorld * local;
        bone.InvRestWorld = Inverse(bone.RestWorld);
    }
}

void Armature::RecomputeInverseBindMatrices() {
    for (auto &bone : Bones) bone.Bind.reset();
    for (uint32_t s = 0; s < Skins.size() && s < JointOrderToBoneIndex.size(); ++s) {
        auto &ibms = Skins[s].InverseBindMatrices;
        const auto &joint_map = JointOrderToBoneIndex[s];
        ibms.resize(joint_map.size(), I4);
        for (uint32_t j = 0; j < joint_map.size(); ++j) {
            const auto bone_index = joint_map[j];
            if (bone_index != InvalidBoneIndex && bone_index < Bones.size()) {
                ibms[j] = Bones[bone_index].InvRestWorld;
            }
        }
    }
}

Transform ComposeWithDelta(const Transform &rest, const Transform &delta) {
    return {.P = rest.P + rest.R * delta.P, .R = Normalize(rest.R * delta.R), .S = rest.S * delta.S};
}

Transform AbsoluteToDelta(const Transform &rest, const Transform &absolute) {
    const auto inv_r = Conjugate(rest.R);
    return {.P = inv_r * (absolute.P - rest.P), .R = Normalize(inv_r * absolute.R), .S = absolute.S / rest.S};
}

namespace {
quat ZeroRollQuat(vec3 nor) {
    // Blender's armature.cc vec_roll_to_mat3_normalized formula is continuous at the -Y singularity.
    const float x = nor.x, y = nor.y, z = nor.z;
    constexpr float SafeThreshold = 6.1e-3f, CriticalThresholdSq = 2.5e-4f * 2.5e-4f;
    const float theta = 1.f + y;
    const float theta_alt = x * x + z * z;

    mat3 m;
    if (theta > SafeThreshold || theta_alt > CriticalThresholdSq) {
        const float t = (theta <= SafeThreshold) ? theta_alt * 0.5f + theta_alt * theta_alt * 0.125f : theta;
        m[0] = {1 - x * x / t, -x, -x * z / t};
        m[1] = {x, y, z};
        m[2] = {-x * z / t, -z, 1 - z * z / t};
    } else {
        m = {-1, 0, 0, 0, -1, 0, 0, 0, 1};
    }
    return ToQuat(m);
}
} // namespace

mat3 BoneVecRollToMat3(vec3 direction, float roll) {
    const vec3 nor = Normalize(direction);
    return ToMat3(AngleAxis(roll, nor) * ZeroRollQuat(nor));
}

void BoneMat3ToVecRoll(const mat3 &m, vec3 &direction, float &roll) {
    direction = m[1];
    const vec3 nor = Normalize(direction);
    const quat twist = ToQuat(m) * Conjugate(ZeroRollQuat(nor));
    roll = 2.f * std::atan2(Dot(vec3{twist.x, twist.y, twist.z}, nor), twist.w);
}

// Right polar decomposition. A reflection negates all three scales, leaving a proper rotation.
// Store the symmetric residual in six floats after the real and dual quaternion halves.
static mat4 DualJoint(mat4 m) {
    const mat3 linear = ToMat3(m);
    const float det = Determinant(linear);
    if (!(std::abs(det) > 1e-10f)) return {{}, {}, {1, 1, 1, 0}, {}};
    mat3 rotation = det < 0 ? linear * (-1.f) : linear;
    for (int i = 0; i < 32; ++i) {
        const auto inv = Transpose(Inverse(rotation));
        const auto next = (rotation + inv) * .5f;
        const auto delta = next - rotation;
        rotation = next;
        if (Dot(delta[0], delta[0]) + Dot(delta[1], delta[1]) + Dot(delta[2], delta[2]) < 1e-13f) break;
    }
    const auto real = Normalize(ToQuat(rotation));
    const auto dual = quat{0, m[3].x, m[3].y, m[3].z} * real;
    const auto s = Transpose(rotation) * linear;
    return {std::bit_cast<vec4>(real), std::bit_cast<vec4>(dual) * .5f, {s[0].x, s[1].y, s[2].z, s[0].y}, {s[0].z, s[1].z, 0, 0}};
}

void ComputeDeformMatrices(
    const Armature &data, uint32_t skin_slot,
    std::span<const mat4> bone_pose_world, std::span<mat4> out_deform_matrices, bool dual
) {
    if (skin_slot >= data.Skins.size() || skin_slot >= data.JointOrderToBoneIndex.size() || data.Bones.empty()) return;

    const auto &skin = data.Skins[skin_slot];
    const auto &inverse_bind_matrices = skin.InverseBindMatrices;
    if (dual) {
        out_deform_matrices.front() = skin.GeometryBind;
        out_deform_matrices = out_deform_matrices.subspan(1);
    }
    const auto &joint_map = data.JointOrderToBoneIndex[skin_slot];
    for (uint32_t j = 0; j < joint_map.size() && j < out_deform_matrices.size(); ++j) {
        const auto bone_index = joint_map[j];
        if (bone_index == InvalidBoneIndex || bone_index >= bone_pose_world.size()) {
            out_deform_matrices[j] = dual ? DualJoint(I4) : I4;
            continue;
        }
        const auto &ibm = (j < inverse_bind_matrices.size()) ? inverse_bind_matrices[j] : I4;
        const auto joint = bone_pose_world[bone_index] * ibm;
        out_deform_matrices[j] = dual ? DualJoint(joint) : skin.GeometryBind == I4 ? joint :
                                                                                     joint * skin.GeometryBind;
    }
}

namespace {
// Blend toward target_world in armature space by c.Influence and preserve pre_local scale.
Transform ApplyBoneConstraint(
    const BoneConstraint &c, const Transform &pre_local,
    const mat4 &parent_pose_world, const mat4 &armature_world_inv, const mat4 &target_world
) {
    const mat4 effective_target = std::visit(
        [&]<typename T>(const T &d) -> mat4 {
            if constexpr (std::same_as<T, ChildOfData>) return target_world * d.InverseMatrix;
            else return target_world;
        },
        c.Data
    );
    const mat4 constrained_local = Inverse(parent_pose_world) * (armature_world_inv * effective_target);
    const Transform tl{vec3(constrained_local[3]), Normalize(ToQuat(ToMat3(constrained_local))), pre_local.S};
    if (c.Influence >= 1.f) return tl;
    return {Mix(pre_local.P, tl.P, c.Influence), Slerp(pre_local.R, tl.R, c.Influence), pre_local.S};
}
} // namespace

Transform ApplyBoneConstraints(const state::Registry &r, const BoneConstraints &constraints, Transform local, const mat4 &parent_pose_world, const mat4 &armature_world_inv) {
    for (const auto &c : constraints.Stack) {
        if (c.TargetEntity == state::Null || !r.valid(c.TargetEntity)) continue;
        if (const auto *target_world = WorldTransformOf(r, c.TargetEntity)) local = ApplyBoneConstraint(c, local, parent_pose_world, armature_world_inv, ToMatrix(*target_world));
    }
    return local;
}

void SetRestLocals(Armature &armature, std::span<const std::pair<uint32_t, Transform>> edited) {
    auto &bones = armature.Bones;
    std::vector<bool> moved(bones.size());
    for (const auto &[i, local] : edited) {
        bones[i].RestLocal.P = local.P;
        bones[i].RestLocal.R = local.R;
        moved[i] = true;
    }
    // Parent-first traversal ensures each child reads the updated rest transform.
    for (uint32_t i = 0; i < bones.size(); ++i) {
        auto &bone = bones[i];
        const auto parent = bone.ParentIndex;
        const mat4 parent_world = parent == InvalidBoneIndex ? I4 : bones[parent].RestWorld;
        if (moved[i]) {
            bone.RestWorld = parent_world * ToMatrix(bone.RestLocal);
            bone.InvRestWorld = Inverse(bone.RestWorld);
        } else if (parent != InvalidBoneIndex && moved[parent]) {
            const mat4 local = Inverse(parent_world) * bone.RestWorld;
            bone.RestLocal.P = vec3(local[3]);
            bone.RestLocal.R = Normalize(ToQuat(ToMat3(local)));
        }
    }
    armature.RecomputeInverseBindMatrices();
}

std::vector<float> ComputeBoneDisplayScales(const Armature &armature) {
    static constexpr float MinBoneLength = 0.004f;
    const auto &bones = armature.Bones;
    // Zero marks unresolved bones because resolved scales are positive.
    std::vector<float> scales(bones.size(), 0.f);
    const auto resolve = [&](this const auto &self, uint32_t i) -> float {
        if (scales[i] > 0.f) return scales[i];
        float min_child_dist = std::numeric_limits<float>::max();
        for (auto child = bones[i].FirstChild; child != InvalidBoneIndex; child = bones[child].NextSibling) {
            const float d = Length(vec3{bones[child].RestWorld[3]} - vec3{bones[i].RestWorld[3]});
            if (d > MinBoneLength) min_child_dist = std::min(min_child_dist, d);
        }
        scales[i] = min_child_dist < std::numeric_limits<float>::max() ? min_child_dist :
            bones[i].ParentIndex != InvalidBoneIndex                   ? self(bones[i].ParentIndex) :
                                                                         1.f;
        return scales[i];
    };
    for (uint32_t i = 0; i < bones.size(); ++i) resolve(i);
    return scales;
}

std::vector<uint32_t> CollectBonesForDeletion(const state::Registry &r, state::Entity arm_obj_entity) {
    std::vector<uint32_t> to_delete;
    for (const auto e : r.view<const BoneSelection, const BoneIndex>()) {
        if (r.get<const SubElementOf>(e).Parent == arm_obj_entity) to_delete.emplace_back(r.get<const BoneIndex>(e).Index);
    }
    std::ranges::sort(to_delete, std::greater{});
    return to_delete;
}

void ConvertBoneChannel(AnimationChannel &channel, const Transform &rest, bool to_delta) {
    const uint32_t n = channel.Target.Count;
    const bool cubic = channel.Interp == AnimationInterpolation::CubicSpline;
    const auto rotation = to_delta ? Conjugate(rest.R) : rest.R;
    for (size_t i = 0; i < channel.Values.size(); i += n) {
        const bool tangent = cubic && (i / n) % 3 != 1;
        float *v = channel.Values.data() + i;
        if (n == 4) {
            const quat q = rotation * LoadQuat(v);
            StoreQuat(v, tangent ? q : Normalize(q));
        } else if (channel.Target.Offset == offsetof(Transform, P)) {
            const vec3 p{v[0], v[1], v[2]};
            const vec3 out = tangent ? rotation * p : to_delta ? rotation * (p - rest.P) :
                                                                 rest.P + rotation * p;
            v[0] = out.x;
            v[1] = out.y;
            v[2] = out.z;
        } else {
            for (uint32_t c = 0; c < 3; ++c) v[c] = to_delta ? v[c] / rest.S[c] : v[c] * rest.S[c];
        }
    }
}
