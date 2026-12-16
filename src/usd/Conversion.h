#pragma once

#include "gpu/Transform.h"
#include "gpu/Types.h"
#include "numeric/Affine64.h"
#include "numeric/QuaternionMath.h"
#include "usd/Stage.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace usd {
using numeric::Identity4;
using numeric::InverseAffine;
using numeric::Matrix4;
using numeric::Multiply;
inline Matrix4 Compose(const ::Transform &t) {
    const double length = std::sqrt(double(t.R.w) * t.R.w + double(t.R.x) * t.R.x + double(t.R.y) * t.R.y + double(t.R.z) * t.R.z);
    const double w = t.R.w / length, x = t.R.x / length, y = t.R.y / length, z = t.R.z / length;
    auto m = numeric::Rotation4(x, y, z, w);
    for (int c = 0; c < 3; ++c) {
        for (int k = 0; k < 3; ++k) m[c * 4 + k] *= t.S[c];
        m[12 + c] = t.P[c];
    }
    return m;
}
// Decompose shear-free affine transforms in double precision with reflections on X.
// Recover Compose inputs by checking quaternion components within one float step of rounding.
inline ::Transform Decompose(const Matrix4 &m) {
    std::array<std::array<double, 3>, 3> c{{{m[0], m[1], m[2]}, {m[4], m[5], m[6]}, {m[8], m[9], m[10]}}};
    std::array<double, 3> s{};
    for (int k = 0; k < 3; ++k) s[k] = std::sqrt(c[k][0] * c[k][0] + c[k][1] * c[k][1] + c[k][2] * c[k][2]);
    const double det = c[0][0] * (c[1][1] * c[2][2] - c[2][1] * c[1][2]) - c[1][0] * (c[0][1] * c[2][2] - c[2][1] * c[0][2]) + c[2][0] * (c[0][1] * c[1][2] - c[1][1] * c[0][2]);
    if (det < 0) s[0] = -s[0];
    for (int k = 0; k < 3; ++k) {
        if (s[k] != 0) c[k] = {c[k][0] / s[k], c[k][1] / s[k], c[k][2] / s[k]};
    }
    const std::array<double, 4> squares{c[0][0] + c[1][1] + c[2][2], c[0][0] - c[1][1] - c[2][2], c[1][1] - c[0][0] - c[2][2], c[2][2] - c[0][0] - c[1][1]};
    const auto largest = int(std::ranges::max_element(squares) - squares.begin());
    const double big = std::sqrt(squares[largest] + 1) / 2, f = 0.25 / big;
    std::array<double, 4> q{}; // w, x, y, z
    switch (largest) {
        case 0: q = {big, (c[1][2] - c[2][1]) * f, (c[2][0] - c[0][2]) * f, (c[0][1] - c[1][0]) * f}; break;
        case 1: q = {(c[1][2] - c[2][1]) * f, big, (c[0][1] + c[1][0]) * f, (c[2][0] + c[0][2]) * f}; break;
        case 2: q = {(c[2][0] - c[0][2]) * f, (c[0][1] + c[1][0]) * f, big, (c[1][2] + c[2][1]) * f}; break;
        default: q = {(c[0][1] - c[1][0]) * f, (c[2][0] + c[0][2]) * f, (c[1][2] + c[2][1]) * f, big}; break;
    }
    const double length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const ::Transform t{vec3{float(m[12]), float(m[13]), float(m[14])}, quat{float(q[0] / length), float(q[1] / length), float(q[2] / length), float(q[3] / length)}, vec3{float(s[0]), float(s[1]), float(s[2])}};
    if (Compose(t) == m) return t;
    const std::array<float, 4> rounded{t.R.w, t.R.x, t.R.y, t.R.z};
    for (uint32_t steps = 0; steps < 81u; ++steps) {
        std::array<float, 4> r = rounded;
        for (uint32_t k = 0, code = steps; k < 4; ++k, code /= 3u) {
            if (code % 3u == 1u) r[k] = std::nextafter(r[k], INFINITY);
            else if (code % 3u == 2u) r[k] = std::nextafter(r[k], -INFINITY);
        }
        const ::Transform candidate{t.P, quat{r[0], r[1], r[2], r[3]}, t.S};
        if (Compose(candidate) == m) return candidate;
    }
    return t;
}
inline Matrix4 ToMatrix4(const mat4 &m) {
    Matrix4 result;
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) result[c * 4 + r] = m[c][r];
    return result;
}
inline mat4 ToMat4(const Matrix4 &m) {
    mat4 result;
    for (int c = 0; c < 4; ++c) result[c] = vec4{float(m[c * 4]), float(m[c * 4 + 1]), float(m[c * 4 + 2]), float(m[c * 4 + 3])};
    return result;
}

// C = s A for unit scale s and rotation A from stage up to Y.
struct Conversion {
    double Scale{1};
    bool ZUp{false};

    // Map Z-up to Y-up as (x, z, -y).
    template<typename T> std::array<T, 3> Rotate(std::array<T, 3> v) const { return ZUp ? std::array<T, 3>{v[0], v[2], -v[1]} : v; }
    vec3 Point(const Float3 &p) const {
        const auto r = Rotate(p);
        return vec3{float(r[0] * Scale), float(r[1] * Scale), float(r[2] * Scale)};
    }
    vec3 Direction(const Float3 &n) const {
        const auto r = Rotate(n);
        return vec3{r[0], r[1], r[2]};
    }
    // The diagonal of A S Aᵀ for the scale factors S.
    vec3 ScaleFactors(const Float3 &s) const { return ZUp ? vec3{s[0], s[2], s[1]} : vec3{s[0], s[1], s[2]}; }
    // A R Aᵀ for rotation R
    quat Rotation(const Quat<float> &q) const {
        const auto axis = Rotate(q.Imaginary);
        return quat{q.Real, axis[0], axis[1], axis[2]};
    }
    // A q maps a stage frame into MeshEditor axes.
    quat FrameRotation(quat q) const { return ZUp ? quat{std::numbers::sqrt2_v<float> / 2, -std::numbers::sqrt2_v<float> / 2, 0, 0} * q : q; }
    // C M C⁻¹ with linear part A L Aᵀ and translation C t.
    Matrix4 Transform(const Matrix4 &m) const {
        Matrix4 result = m;
        if (ZUp) {
            const auto at = [&](int c, int r) { return m[c * 4 + r]; };
            const std::array<int, 3> from{0, 2, 1};
            const std::array<double, 3> sign{1, 1, -1};
            for (int c = 0; c < 3; ++c)
                for (int r = 0; r < 3; ++r) result[c * 4 + r] = sign[c] * sign[r] * at(from[c], from[r]);
            result[12] = m[12], result[13] = m[14], result[14] = -m[13];
        }
        for (int r = 0; r < 3; ++r) result[12 + r] *= Scale;
        return result;
    }
};
} // namespace usd
