#pragma once

#include "Range.h"
#include "audio/AudioSchema.h"

#include <ranges>

// AudioSystem derives the mesh store's only copy from VertexSamples::PathByVertex keys or ModalModes::Vertices.
// Edit the source components and let AudioSystem rebuild this range.
struct SoundVertices {
    Range Vertices{};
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
