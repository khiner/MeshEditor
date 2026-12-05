#pragma once

#include "gpu/Transform.h"
#include "gpu/Types.h"
#include "numeric/QuaternionMath.h"
#include "usd/Stage.h"

#include <algorithm>
#include <cmath>
#include <numbers>

// The conversion of a stage's values into the meters and Y up of MeshEditor's scene.
namespace usd {
// A 4x4 matrix of doubles in column-major order, which is the row-major order of a USD row-vector matrix.
using Matrix4 = std::array<double, 16>;
inline constexpr Matrix4 Identity4{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

inline Matrix4 Multiply(const Matrix4 &a, const Matrix4 &b) {
    Matrix4 m{};
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k) m[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
    return m;
}
// The inverse of an affine matrix.
inline Matrix4 InverseAffine(const Matrix4 &m) {
    const double a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (det == 0) return Identity4;
    const double s = 1.0 / det;
    const std::array<double, 9> l{(e * i - f * h) * s, (c * h - b * i) * s, (b * f - c * e) * s, (f * g - d * i) * s, (a * i - c * g) * s, (c * d - a * f) * s, (d * h - e * g) * s, (b * g - a * h) * s, (a * e - b * d) * s};
    Matrix4 inverse{l[0], l[3], l[6], 0, l[1], l[4], l[7], 0, l[2], l[5], l[8], 0, 0, 0, 0, 1};
    for (int r = 0; r < 3; ++r) inverse[12 + r] = -(inverse[r] * m[12] + inverse[4 + r] * m[13] + inverse[8 + r] * m[14]);
    return inverse;
}
// The matrix of a transform, composed in double precision so that Decompose returns the transform's floats.
inline Matrix4 Compose(const ::Transform &t) {
    const double length = std::sqrt(double(t.R.w) * t.R.w + double(t.R.x) * t.R.x + double(t.R.y) * t.R.y + double(t.R.z) * t.R.z);
    const double w = t.R.w / length, x = t.R.x / length, y = t.R.y / length, z = t.R.z / length;
    const std::array<std::array<double, 3>, 3> r{{
        {1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)},
        {2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)},
        {2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)},
    }};
    const std::array<double, 3> s{t.S.x, t.S.y, t.S.z};
    Matrix4 m{};
    for (int c = 0; c < 3; ++c)
        for (int k = 0; k < 3; ++k) m[c * 4 + k] = r[c][k] * s[c];
    m[12] = t.P.x, m[13] = t.P.y, m[14] = t.P.z, m[15] = 1;
    return m;
}
// The translation, rotation and scale of an affine matrix without shear, in double precision until they round to float.
// A reflection is the sign of the X scale.
// A matrix that Compose wrote returns the floats it was composed from, whose rotation lies within a float step of each rounded component.
inline ::Transform Decompose(const Matrix4 &m) {
    std::array<std::array<double, 3>, 3> c{{{m[0], m[1], m[2]}, {m[4], m[5], m[6]}, {m[8], m[9], m[10]}}};
    std::array<double, 3> s{};
    for (int k = 0; k < 3; ++k) s[k] = std::sqrt(c[k][0] * c[k][0] + c[k][1] * c[k][1] + c[k][2] * c[k][2]);
    const double det = c[0][0] * (c[1][1] * c[2][2] - c[2][1] * c[1][2]) - c[1][0] * (c[0][1] * c[2][2] - c[2][1] * c[0][2]) + c[2][0] * (c[0][1] * c[1][2] - c[1][1] * c[0][2]);
    if (det < 0) s[0] = -s[0];
    for (int k = 0; k < 3; ++k) {
        if (s[k] != 0) c[k] = {c[k][0] / s[k], c[k][1] / s[k], c[k][2] / s[k]};
    }
    // The rotation's largest quaternion component divides the others, as in ToQuat.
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

// The stage's conversion C = s A, with A the rotation of its up axis onto Y.
struct Conversion {
    double Scale{1};
    bool ZUp{false};

    // A x, which takes Z up to Y up as (x, z, -y).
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
    // A R Aᵀ for the rotation R, whose axis A turns.
    quat Rotation(const Quat<float> &q) const {
        const auto axis = Rotate(q.Imaginary);
        return quat{q.Real, axis[0], axis[1], axis[2]};
    }
    // A q, which turns a frame of the stage's axes into MeshEditor's.
    quat FrameRotation(quat q) const { return ZUp ? quat{std::numbers::sqrt2_v<float> / 2, -std::numbers::sqrt2_v<float> / 2, 0, 0} * q : q; }
    // C M C⁻¹, whose linear part is A L Aᵀ and whose translation is C t.
    Matrix4 Transform(const Matrix4 &m) const {
        Matrix4 result = m;
        if (ZUp) {
            // Columns and rows both permute by A.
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
