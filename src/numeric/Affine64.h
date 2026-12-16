#pragma once
#include <array>
#include <span>
namespace numeric {
// Column-major storage matches USD row-major storage for row vectors.
using Matrix4 = std::array<double, 16>;
inline constexpr Matrix4 Identity4{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

inline Matrix4 ExpandMatrix(std::span<const double> v) {
    auto m = Identity4;
    for (size_t i = 0; i < v.size(); ++i) m[v.size() == 16 ? i : i + i / 3] = v[i];
    return m;
}
inline Matrix4 Rotation4(double x, double y, double z, double w) {
    return {1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y), 0, 2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x), 0, 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y), 0, 0, 0, 0, 1};
}
inline Matrix4 Multiply(const Matrix4 &a, const Matrix4 &b) {
    Matrix4 m{};
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k) m[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
    return m;
}
inline Matrix4 InverseAffine(const Matrix4 &m, bool *singular = nullptr) {
    const double a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (det == 0) {
        if (singular) *singular = true;
        return Identity4;
    }
    const double s = 1.0 / det;
    const std::array<double, 9> l{(e * i - f * h) * s, (c * h - b * i) * s, (b * f - c * e) * s, (f * g - d * i) * s, (a * i - c * g) * s, (c * d - a * f) * s, (d * h - e * g) * s, (b * g - a * h) * s, (a * e - b * d) * s};
    Matrix4 inverse{l[0], l[3], l[6], 0, l[1], l[4], l[7], 0, l[2], l[5], l[8], 0, 0, 0, 0, 1};
    for (int r = 0; r < 3; ++r) inverse[12 + r] = -(inverse[r] * m[12] + inverse[4 + r] * m[13] + inverse[8 + r] * m[14]);
    return inverse;
}
} // namespace numeric
