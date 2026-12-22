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
// Bilinear, clamped at the edges; one float per texel
inline std::vector<float> Resampled(std::span<const float> plane, Extent2D from, Extent2D to) {
    std::vector<float> out(size_t(to.Width) * to.Height);
    for (uint32_t y = 0u; y < to.Height; ++y) {
        const float v = std::clamp((float(y) + .5f) * float(from.Height) / float(to.Height) - .5f, 0.f, float(from.Height - 1u));
        const auto top = uint32_t(v), bottom = std::min(top + 1u, from.Height - 1u);
        for (uint32_t x = 0u; x < to.Width; ++x) {
            const float u = std::clamp((float(x) + .5f) * float(from.Width) / float(to.Width) - .5f, 0.f, float(from.Width - 1u));
            const auto left = uint32_t(u), right = std::min(left + 1u, from.Width - 1u);
            const auto at = [&](uint32_t row, uint32_t column) { return plane[size_t(row) * from.Width + column]; };
            const float above = std::lerp(at(top, left), at(top, right), u - float(left)), below = std::lerp(at(bottom, left), at(bottom, right), u - float(left));
            out[size_t(y) * to.Width + x] = std::lerp(above, below, v - float(top));
        }
    }
    return out;
}
} // namespace mtl
