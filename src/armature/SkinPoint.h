#pragma once

#include "TransformMath.h"
#include "gpu/BoneDeformVertex.h"

#include <span>

// Evaluate a point with the same packed joints, bind transform and hemisphere rule as ArmatureDeform.metal.
inline vec3 SkinPoint(vec3 point, std::span<const mat4> palette, bool dual, uint32_t groups, auto group) {
    if (palette.empty() || !groups) return point;
    const auto influences = [&](auto visit) {
        for (uint32_t g = 0; g < groups; ++g) {
            const auto skin = group(g);
            for (uint32_t i = 0; i < 4; ++i)
                if (skin.Weights[i] && skin.Joints[i] < palette.size()) visit(palette[skin.Joints[i]], skin.Weights[i]);
        }
    };
    vec3 result{};
    if (!dual) {
        influences([&](const mat4 &joint, float weight) { result += weight * vec3{joint * vec4{point, 1}}; });
        return result;
    }
    const vec3 bound{palette.front() * vec4{point, 1}};
    palette = palette.subspan(1);
    float largest = -1;
    vec4 reference{}, rotation{}, translation{};
    influences([&](const mat4 &joint, float weight) {
        if (weight > largest) {
            largest = weight;
            reference = joint[0];
        }
    });
    influences([&](const mat4 &joint, float weight) {
        const float signed_weight = Dot(reference, joint[0]) < 0 ? -weight : weight;
        rotation += signed_weight * joint[0];
        translation += signed_weight * joint[1];
        const auto a = joint[2], b = joint[3];
        const mat3 stretch{{a.x, a.w, b.x}, {a.w, a.y, b.y}, {b.x, b.y, a.z}};
        result += weight * (stretch * bound);
    });
    const auto norm = Length(rotation);
    if (norm < 1.e-10f) return result;
    rotation = rotation / norm;
    const vec3 r{rotation}, t{translation};
    return result + 2.f * Cross(r, Cross(r, result) + rotation.w * result) +
        (2.f / norm) * (rotation.w * t - translation.w * r + Cross(r, t));
}
