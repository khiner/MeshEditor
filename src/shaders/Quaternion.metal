#pragma once
// Quaternions hold their real part last.
#include <metal_stdlib>
using namespace metal;

inline float4 QuaternionFromColumns(float3 x, float3 y, float3 z) {
    // Each row is the quaternion times four times one of its components. The row of the largest one keeps the others accurate.
    const float4 squares = 1.f + float4(x.x - y.y - z.z, y.y - x.x - z.z, z.z - x.x - y.y, x.x + y.y + z.z);
    const float3 sums = float3(y.z + z.y, z.x + x.z, x.y + y.x), differences = float3(y.z - z.y, z.x - x.z, x.y - y.x);
    const float largest = max(max(squares.x, squares.y), max(squares.z, squares.w));
    return normalize(
        largest == squares.x     ? float4(squares.x, sums.z, sums.y, differences.x) :
            largest == squares.y ? float4(sums.z, squares.y, sums.x, differences.y) :
            largest == squares.z ? float4(sums.y, sums.x, squares.z, differences.z) :
                                   float4(differences, squares.w)
    );
}

// The rotation of a quaternion of any length.
inline float3x3 QuaternionMatrix(float4 q) {
    const float n = dot(q, q);
    if (!(n > 0.f)) return float3x3(1.f);
    const float3 v = q.xyz * (2.f / n), w = q.w * v;
    const float xx = q.x * v.x, yy = q.y * v.y, zz = q.z * v.z, xy = q.x * v.y, xz = q.x * v.z, yz = q.y * v.z;
    return float3x3(
        float3(1.f - yy - zz, xy + w.z, xz - w.y),
        float3(xy - w.z, 1.f - xx - zz, yz + w.x),
        float3(xz + w.y, yz - w.x, 1.f - xx - yy)
    );
}
