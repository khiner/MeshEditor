#pragma once

#include "Range.h"
#include "audio/AudioSchema.h"

#include <ranges>

// Unique mesh handles with a sample, a modal impact point, or both. Indices here are not modal shape indices.
struct SoundVertices {
    Range Vertices{};
    uint32_t SampleCount{}; // Sorted sample keys come first, followed by modal-only handles.
};

inline std::optional<uint32_t> FindSoundVertexIndex(std::span<const uint32_t> vertices, uint32_t vertex) {
    if (const auto it = std::ranges::find(vertices, vertex); it != vertices.end()) {
        return uint32_t(std::ranges::distance(vertices.begin(), it));
    }
    return {};
}

struct VertexForce {
    uint32_t Vertex;
    float Force;
    float ContactSpeed{1.f}; // Normal impact speed in m/s for Hertz duration per collision.
};
