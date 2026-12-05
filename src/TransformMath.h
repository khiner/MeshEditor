#pragma once

#include "gpu/Transform.h"
#include "numeric/MatrixMath.h"

using numeric::I4;

inline mat4 ToMatrix(const Transform &t) {
    return Translate(I4, t.P) * ToMat4(Normalize(t.R)) * Scale(I4, t.S);
}

inline Transform ToTransform(const mat4 &m) {
    const vec3 translation{m[3]};
    vec3 col0{m[0]}, col1{m[1]}, col2{m[2]};
    vec3 scale{Length(col0), Length(col1), Length(col2)};
    // Store a reflection in scale.x to keep the rotation determinant positive.
    // Dividing column zero by negative scale.x supplies the reflection without another sign change.
    if (Determinant(mat3{col0, col1, col2}) < 0) scale.x = -scale.x;
    // Use per-axis thresholds because determinant thresholds reject quantized per-axis scales near 3.6e-6.
    constexpr float Eps = 1e-30f;
    if (std::abs(scale.x) > Eps) col0 /= scale.x;
    if (std::abs(scale.y) > Eps) col1 /= scale.y;
    if (std::abs(scale.z) > Eps) col2 /= scale.z;
    const quat rotation = ToQuat(mat3{col0, col1, col2});
    return {translation, Normalize(rotation), scale};
}

inline Transform ComposeLocalTransforms(const Transform &parent, const Transform &child) {
    return {parent.R * (parent.S * child.P) + parent.P, parent.R * child.R, parent.S * child.S};
}

// Reduce a possibly non-uniform or mirrored scale to one positive number.
inline float MeanScale(vec3 s) {
    const auto a = Abs(s);
    return (a.x + a.y + a.z) / 3;
}

inline vec3 TransformPoint(const Transform &t, vec3 p) { return t.R * (p * t.S) + t.P; }
inline vec3 InverseTransformPoint(const Transform &t, vec3 p) { return (Conjugate(t.R) * (p - t.P)) / t.S; }
// Rotate a world-space direction to local space while preserving its magnitude.
inline vec3 InverseTransformDir(const Transform &t, vec3 d) { return Conjugate(t.R) * d; }
