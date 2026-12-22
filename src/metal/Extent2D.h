#pragma once

#include <cstdint>

namespace mtl {
struct Extent2D {
    uint32_t Width, Height;
    bool operator==(const Extent2D &) const = default;
    // Number of blocks needed to cover the image with square blocks of this size.
    constexpr Extent2D Blocks(uint32_t size) const { return {(Width + size - 1u) / size, (Height + size - 1u) / size}; }
};
} // namespace mtl
