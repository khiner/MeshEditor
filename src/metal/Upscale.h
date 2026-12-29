#pragma once

#include "metal/Extent2D.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace mtl {
struct Context;

// MetalFX spatial upscaler. Four linear floats per texel, rows from the top.
// Color is clamped to non-negative 16-bit floats and upscaled in HDR mode. The fourth component is resampled bilinearly.
std::vector<float> Upscaled(const Context &, std::span<const float> texels, Extent2D from, uint32_t scale);
// Bilinear between four texels, whose centers are at whole numbers. `at` returns a texel's value by its column and row.
auto Bilinear(float x, float y, auto &&at) {
    const int left = int(std::floor(x)), top = int(std::floor(y));
    // Exact between equal values
    const auto mix = [](auto from, auto to, float part) { return from + (to - from) * part; };
    const auto along = [&](int row) { return mix(at(left, row), at(left + 1, row), x - float(left)); };
    return mix(along(top), along(top + 1), y - float(top));
}
// Clamped at the edges; one float per texel
inline std::vector<float> Resampled(std::span<const float> plane, Extent2D from, Extent2D to) {
    std::vector<float> out(size_t(to.Width) * to.Height);
    for (uint32_t y = 0u; y < to.Height; ++y) {
        const float v = std::clamp((float(y) + .5f) * float(from.Height) / float(to.Height) - .5f, 0.f, float(from.Height - 1u));
        for (uint32_t x = 0u; x < to.Width; ++x) {
            const float u = std::clamp((float(x) + .5f) * float(from.Width) / float(to.Width) - .5f, 0.f, float(from.Width - 1u));
            out[size_t(y) * to.Width + x] = Bilinear(u, v, [&](int column, int row) { return plane[size_t(std::min(row, int(from.Height) - 1)) * from.Width + size_t(std::min(column, int(from.Width) - 1))]; });
        }
    }
    return out;
}
} // namespace mtl
