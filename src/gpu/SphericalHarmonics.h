#pragma once

#include "gpu/SplatLayers.h"

// Real spherical harmonics in the order and with the signs that splat files share.
inline GpuArray<float, MaxHarmonics> HarmonicsAt(float x, float y, float z) {
    const float xx = x * x, yy = y * y, zz = z * z;
    return {{
        0.28209479177387814f,
        -0.4886025119029199f * y,
        0.4886025119029199f * z,
        -0.4886025119029199f * x,
        1.092548430592079f * x * y,
        -1.092548430592079f * y * z,
        0.31539156525252005f * (3.f * zz - 1.f),
        -1.092548430592079f * x * z,
        0.5462742152960395f * (xx - yy),
        -0.5900435899266435f * y * (3.f * xx - yy),
        2.890611442640554f * x * y * z,
        -0.4570457994644658f * y * (5.f * zz - 1.f),
        0.3731763325901154f * z * (5.f * zz - 3.f),
        -0.4570457994644658f * x * (5.f * zz - 1.f),
        1.445305721320277f * z * (xx - yy),
        -0.5900435899266435f * x * (xx - 3.f * yy),
    }};
}

// Rotate the function of direction that `coefficients` weigh.
// `inverse(x, y, z)` returns the direction that the rotation moves to its argument.
// The 24 directions integrate every product of two harmonics exactly.
template<class Color, class Inverse>
inline GpuArray<Color, MaxHarmonics> RotateHarmonics(GpuArray<Color, MaxHarmonics> coefficients, uint32_t count, Inverse inverse) {
    GpuArray<Color, MaxHarmonics> rotated{};
    rotated[0] = coefficients[0];
    const GpuArray<float, 3> parts{{0.8662468181078206f, 0.42251865376111153f, 0.2666354015167047f}};
    for (uint32_t i = 0u; i < 24u; ++i) {
        const uint32_t first = i % 3u;
        const bool swapped = i >= 12u;
        const uint32_t second = (first + (swapped ? 2u : 1u)) % 3u;
        const uint32_t signs = i / 3u % 4u;
        const float a = signs & 1u ? -1.f : 1.f, b = signs & 2u ? -1.f : 1.f;
        GpuArray<float, 3> d{};
        d[first] = parts[0] * a;
        d[second] = parts[1] * b;
        d[3u - first - second] = parts[2] * (swapped ? -a * b : a * b);
        const auto from = inverse(d[0], d[1], d[2]);
        const auto source = HarmonicsAt(from.x, from.y, from.z);
        const auto target = HarmonicsAt(d[0], d[1], d[2]);
        Color value = coefficients[1] * source[1];
        for (uint32_t k = 2u; k < count; ++k) value = value + coefficients[k] * source[k];
        value = value * (3.14159265358979f / 6.f);
        for (uint32_t k = 1u; k < count; ++k) rotated[k] = rotated[k] + value * target[k];
    }
    return rotated;
}
