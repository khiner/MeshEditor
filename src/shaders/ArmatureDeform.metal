#pragma once
// Applies armature deformation in mesh-local space and returns the input when no deform data exists.
#include "Bindless.metal"

// The deform matrix of one group of four joint influences.
inline float4x4 SkinGroupDeform(BoneDeformVertex bd, device const mat4 *matrices) {
    const float4 weights = float4(bd.Weights);
    const uint4 joints = uint4(bd.Joints);
    float4x4 deform = float4x4(0.0f);
    deform += weights.x * matrices[joints.x].Unpack();
    deform += weights.y * matrices[joints.y].Unpack();
    deform += weights.z * matrices[joints.z].Unpack();
    deform += weights.w * matrices[joints.w].Unpack();
    return deform;
}

template<typename SetT>
inline float3 ApplyArmatureDeform(const thread SceneT<SetT> &scene, DrawData draw, float3 position, uint vertex_index, thread float3 &normal) {
    if (draw.SkinGroups == 0u) return position;

    device const BoneDeformVertex *skin = scene.BoneDeforms(draw.Skin.Slot);
    device const mat4 *matrices = scene.ArmatureDeforms(scene.View.ArmatureDeformSlot) + draw.ArmatureDeformOffset;
    const float4x4 deform = SkinGroupDeform(skin[LayerEntryIndex(draw.Skin,vertex_index,0u,draw.SkinGroups)], matrices);
    float3 deformed_normal = float3x3(deform[0].xyz, deform[1].xyz, deform[2].xyz) * normal;
    float3 deformed = (deform * float4(position, 1.0f)).xyz;
    // Each further group adds its own deform of the position and normal.
    for (uint g = 1u; g < draw.SkinGroups; ++g) {
        const float4x4 more = SkinGroupDeform(skin[LayerEntryIndex(draw.Skin,vertex_index,g,draw.SkinGroups)], matrices);
        deformed_normal += float3x3(more[0].xyz, more[1].xyz, more[2].xyz) * normal;
        deformed += (more * float4(position, 1.0f)).xyz;
    }
    normal = normalize(deformed_normal);
    return deformed;
}
