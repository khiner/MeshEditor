#pragma once
#include "CameraTypes.h"

// Aliases and products share one linear record per pixel, followed by an optional packed display plane.
struct OutputLayout {
    uint64_t Mask{};
    uint32_t Words{}, Color{InvalidOffset};
    bool Display{};
    struct Placement {
        OutputField Field;
        uint32_t Word;
    };
    std::vector<Placement> Fields;
    uint32_t Add(OutputField field) {
        if (auto it = std::ranges::find(Fields, field, &Placement::Field); it != Fields.end()) return it->Word;
        // RGB and alpha share a pair of half2 words wherever the first of them occurs.
        const bool rgba = field.Mask() & ColorPlanes;
        const auto word = rgba && Color != InvalidOffset ? Color : Words;
        if (rgba) Color = word;
        Words = std::max(Words, word + (rgba ? 2u : AttributeComponents(field.Type)));
        Mask |= field.Mask();
        Fields.emplace_back(std::move(field), word);
        return word;
    }
    uint64_t RowBytes(uint32_t width) const { return uint64_t(width) * (Words + Display) * sizeof(uint32_t); }
    uint32_t Rows(uint32_t width, uint32_t height) const {
        constexpr uint64_t Budget = 16u << 20;
        return std::min(height, uint32_t(std::max<uint64_t>(1, Budget / (16 * RowBytes(width)))) * 16);
    }
};
