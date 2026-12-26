#pragma once
#include "gpu/Transform.h"

inline float3 quat_rotate(float4 q, float3 v) {
    const float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

inline float3 TransformPoint(Transform t, float3 pos) {
    return float3(t.P) + quat_rotate(float4(t.R), float3(t.S) * pos);
}

inline float4 quat_conjugate(float4 q) { return float4(-q.xyz, q.w); }

inline float3 TransformNormal(Transform t, float3 normal) {
    return quat_rotate(float4(t.R), normal / float3(t.S));
}

// Transform normals with the cofactor matrix of m.
inline float3x3 NormalTransform(float3x3 m) { return float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])); }

inline float3 AxisScale(Affine t) {
    const auto m = t.Linear.Unpack();
    return float3(determinant(m) < 0.f ? -length(m[0]) : length(m[0]), length(m[1]), length(m[2]));
}
inline float3 GramOffDiagonal(float3x3 m) { return float3(dot(m[0], m[1]), dot(m[0], m[2]), dot(m[1], m[2])); }
inline float MaxStretch(Affine t) {
    const auto m = t.Linear.Unpack();
    const float3 off = abs(GramOffDiagonal(m));
    const float3 d = float3(dot(m[0], m[0]), dot(m[1], m[1]), dot(m[2], m[2])) + off.xxz + off.yzy;
    return sqrt(max(d.x, max(d.y, d.z)));
}
inline Affine MakeAffine(float3x3 linear, float3 p) {
    Affine out;
    for (uint c = 0; c < 3u; ++c) out.Linear.Columns[c] = linear[c];
    out.P = p;
    return out;
}
inline float4x4 ToMatrix(Affine t) {
    const auto m = t.Linear.Unpack();
    return float4x4(float4(m[0], 0), float4(m[1], 0), float4(m[2], 0), float4(float3(t.P), 1));
}
inline float3 TransformPoint(Affine t, float3 p) { return t.Linear.Unpack() * p + float3(t.P); }
inline float3 InverseVector(Affine t, float3 v) {
    const auto m = t.Linear.Unpack();
    const float d = determinant(m);
    return d != 0.f ? transpose(NormalTransform(m)) * v / d : float3(0);
}
inline float3 InverseTransformPoint(Affine t, float3 p) { return InverseVector(t, p - float3(t.P)); }
inline float3 TransformNormal(Affine t, float3 n) {
    const auto m = t.Linear.Unpack();
    const float3 v = NormalTransform(m) * n;
    return any(v != 0.f) ? (determinant(m) < 0.f ? -v : v) : n;
}
