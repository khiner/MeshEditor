#pragma once

#include "gpu/Transform.h"
#include "numeric/Affine64.h"
#include "numeric/MatrixMath.h"

using numeric::I4;

inline Transform ComposeLocalTransforms(const Transform &parent, const Transform &child) {
    return {parent.R * (parent.S * child.P) + parent.P, parent.R * child.R, parent.S * child.S};
}

inline float MeanScale(vec3 s) {
    const auto a = Abs(s);
    return (a.x + a.y + a.z) / 3;
}

inline vec3 TransformPoint(const Transform &t, vec3 p) { return t.R * (p * t.S) + t.P; }
inline vec3 InverseTransformPoint(const Transform &t, vec3 p) { return (Conjugate(t.R) * (p - t.P)) / t.S; }
// Rotate a world-space direction to local space while preserving its magnitude.
inline vec3 InverseTransformDir(const Transform &t, vec3 d) { return Conjugate(t.R) * d; }

inline Affine ToAffine(const Transform &t) {
    auto m = ToMat3(Normalize(t.R));
    for (unsigned i = 0; i < 3; ++i) m[i] *= t.S[i];
    return {m, t.P};
}
inline Affine ToAffine(const mat4 &m) { return {ToMat3(m), vec3{m[3]}}; }
inline Affine ToAffine(const numeric::Matrix4 &m) {
    Affine a;
    for (int c = 0; c < 3; ++c)
        for (int row = 0; row < 3; ++row) a.Linear[c][row] = float(m[c * 4 + row]);
    a.P = {float(m[12]), float(m[13]), float(m[14])};
    return a;
}
inline numeric::Matrix4 ToMatrix64(const Affine &a) {
    auto m = numeric::Identity4;
    for (int c = 0; c < 3; ++c)
        for (int row = 0; row < 3; ++row) m[c * 4 + row] = a.Linear[c][row];
    for (int row = 0; row < 3; ++row) m[12 + row] = a.P[row];
    return m;
}
inline mat4 ToMatrix(const Affine &a) {
    auto m = ToMat4(a.Linear);
    m[3] = vec4{a.P, 1};
    return m;
}
inline vec3 TransformPoint(const Affine &t, vec3 p) { return t.Linear * p + t.P; }
inline vec3 TransformVector(const VectorTransform &t, vec3 v) {
    if (t.Change == VectorChange::None) return v;
    const auto out = TransformPoint(t.Matrix, v);
    return t.Change == VectorChange::Normalize && out != vec3{} ? out / Length(out) : out;
}
inline Affine operator*(const Affine &a, const Affine &b) { return {a.Linear * b.Linear, TransformPoint(a, b.P)}; }
inline vec3 AxisScale(const Affine &a) {
    const auto &m = a.Linear;
    return {Determinant(m) < 0 ? -Length(m[0]) : Length(m[0]), Length(m[1]), Length(m[2])};
}
inline mat4 ToMatrix(const Transform &t) { return ToMatrix(ToAffine(t)); }
inline Transform ToTransform(const mat4 &m) {
    auto a = ToAffine(m);
    const auto scale = AxisScale(a);
    // Quantized transforms can have tiny nonzero scales. Normalize each axis independently.
    for (int i = 0; i < 3; ++i)
        if (std::abs(scale[i]) > 1e-30f) a.Linear[i] /= scale[i];
    return {a.P, Normalize(ToQuat(a.Linear)), scale};
}
inline bool SameLinear(const mat3 &a, const mat3 &b) {
    for (int i = 0; i < 3; ++i)
        if (Length(a[i] - b[i]) > 2.e-6f * std::max(Length(a[i]), Length(b[i]))) return false;
    return true;
}
inline bool Invertible(const Affine &a) {
    const auto s = AxisScale(a);
    const float d = std::abs(Determinant(a.Linear));
    return std::isfinite(d) && d > 1.e-7f * std::abs(s.x * s.y * s.z);
}
inline Affine Inverse(const Affine &a) {
    const auto m = Inverse(a.Linear);
    return {m, -(m * a.P)};
}
inline vec3 InverseTransformPoint(const Affine &a, vec3 p) { return Inverse(a.Linear) * (p - a.P); }
inline vec3 InverseTransformDir(const Affine &a, vec3 d) { return Inverse(a.Linear) * d; }
inline quat RotationOf(const Affine &a) {
    const auto &m = a.Linear;
    const auto unit = [](vec3 v, vec3 fallback) { return Length2(v) > 1e-30f ? Normalize(v) : fallback; };
    const auto z = unit(m[2], unit(Cross(m[0], m[1]), vec3{0, 0, 1}));
    const auto x = unit(Cross(m[1], z), unit(Cross(std::abs(z.y) < 0.9f ? vec3{0, 1, 0} : vec3{1, 0, 0}, z), vec3{1, 0, 0}));
    return Normalize(ToQuat(mat3{x, Cross(z, x), z}));
}
inline Transform ToTransform(const Affine &a) { return {a.P, RotationOf(a), AxisScale(a)}; }
