#pragma once

#include "gpu/PolygonTriangulation.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

// Triangulate each face as mesh records do and return three indices into `corners` per triangle.
// `sizes` are per-face corner counts, and each corner indexes a vertex of `positions`, three floats each.
inline std::vector<uint32_t> TriangulatedFaces(std::span<const float> positions, std::span<const uint32_t> sizes, std::span<const uint32_t> corners) {
    if (std::ranges::fold_left(sizes, size_t{0}, std::plus{}) > corners.size() || std::ranges::any_of(corners, [&](uint32_t corner) { return corner >= positions.size() / 3u; })) return {};
    std::vector<uint32_t> triangles, links;
    std::vector<float> values;
    for (uint32_t face = 0u, first = 0u; face < sizes.size(); first += sizes[face++]) {
        const uint32_t n = sizes[face];
        links.resize(PolygonTriangulationWords * n);
        values.resize(PolygonTriangulationWords * n);
        const auto position = [&](uint32_t i) {
            const float *p = &positions[3u * corners[first + i]];
            return vec3{p[0], p[1], p[2]};
        };
        TriangulatePolygon(n, position, links.data(), values.data(), [&](uvec3 t, uint32_t) { triangles.insert(triangles.end(), {first + t.x, first + t.y, first + t.z}); });
    }
    return triangles;
}
inline std::vector<uint32_t> TriangulatedVertices(std::span<const float> positions, std::span<const uint32_t> sizes, std::span<const uint32_t> corners) {
    auto triangles = TriangulatedFaces(positions, sizes, corners);
    for (auto &at : triangles) at = corners[at];
    return triangles;
}
