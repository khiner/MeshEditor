#pragma once
#include "Bindless.metal"

inline float3x3 SkinLinear(float4x4 m) { return float3x3(m[0].xyz, m[1].xyz, m[2].xyz); }

inline float3x3 SkinNormalMatrix(float3x3 m) {
    const float3x3 cofactors(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));
    const float d = dot(m[0], cofactors[0]);
    return abs(d) > 1e-12f ? cofactors * (1.f / d) : float3x3(1.f);
}

enum class SkinVector { Point,
                        Direction,
                        Normal };

template<SkinVector Kind = SkinVector::Point, typename SetT>
inline float3 ApplyArmatureDeform(const thread SceneT<SetT> &scene, DrawData draw, float3 input, uint vertex_index) {
    if (!draw.SkinGroups || draw.Skin.Slot == InvalidSlot || draw.ArmatureDeformOffset == InvalidOffset) return input;
    device const BoneDeformVertex *skin = scene.BoneDeforms(draw.Skin.Slot);
    const auto group = [&](uint g) { return skin[LayerEntryIndex(draw.Skin, vertex_index, g, draw.SkinGroups)]; };
    device const mat4 *palette = scene.ArmatureDeforms(scene.View.ArmatureDeformSlot) + (draw.ArmatureDeformOffset & ~DualQuaternionBit);
    if (!(draw.ArmatureDeformOffset & DualQuaternionBit)) {
        float3 out = 0;
        for (uint g = 0; g < draw.SkinGroups; ++g) {
            const auto bd = group(g);
            const float4 w = bd.Weights;
            const uint4 j = bd.Joints;
            if constexpr (Kind == SkinVector::Normal) {
                for (uint k = 0; k < 4; ++k) out += w[k] * (SkinNormalMatrix(SkinLinear(palette[j[k]].Unpack())) * input);
            } else {
                const float4x4 m = w.x * palette[j.x].Unpack() + w.y * palette[j.y].Unpack() + w.z * palette[j.z].Unpack() + w.w * palette[j.w].Unpack();
                out += (m * float4(input, Kind == SkinVector::Point ? 1.f : 0.f)).xyz;
            }
        }
        return out;
    }
    const float4x4 bind = palette[0].Unpack();
    const float3 p = Kind == SkinVector::Normal ? SkinNormalMatrix(SkinLinear(bind)) * input : (bind * float4(input, Kind == SkinVector::Point ? 1.f : 0.f)).xyz;
    ++palette;
    float largest = -1;
    uint pivot = 0;
    const auto first = group(0);
    for (uint g = 0; g < draw.SkinGroups; ++g) {
        const auto bd = g ? group(g) : first;
        for (uint k = 0; k < 4; ++k)
            if (bd.Weights[k] > largest) {
                largest = bd.Weights[k];
                pivot = bd.Joints[k];
            }
    }
    const float4 reference = palette[pivot].Columns[0];
    float4 real = 0, dual = 0;
    float3 scaled = 0;
    for (uint g = 0; g < draw.SkinGroups; ++g) {
        const auto bd = g ? group(g) : first;
        for (uint k = 0; k < 4; ++k) {
            const float w = bd.Weights[k];
            if (!w) continue;
            const auto joint = palette[bd.Joints[k]].Unpack();
            const float signWeight = dot(reference, joint[0]) < 0 ? -w : w;
            real += signWeight * joint[0];
            if constexpr (Kind == SkinVector::Point) dual += signWeight * joint[1];
            const float4 a = joint[2], b = joint[3];
            const float3x3 s(float3(a.x, a.w, b.x), float3(a.w, a.y, b.y), float3(b.x, b.y, a.z));
            scaled += w * ((Kind == SkinVector::Normal ? SkinNormalMatrix(s) : s) * p);
        }
    }
    const float norm = length(real);
    if (norm < 1e-10f) return scaled;
    real /= norm;
    float3 out = scaled + 2.f * cross(real.xyz, cross(real.xyz, scaled) + real.w * scaled);
    if constexpr (Kind == SkinVector::Point) out += (2.f / norm) * (real.w * dual.xyz - dual.w * real.xyz + cross(real.xyz, dual.xyz));
    return out;
}
