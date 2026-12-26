#pragma once

#include "mesh/MeshAttributes.h"

#include <functional>

struct MeshSource;

// Reads of a cloud's splats, which can run concurrently.
// Absent ones give no rotation, unit scales, full opacity and gray.
struct SplatSource {
    uint32_t Count{}, HarmonicCount{}, Flags{};
    std::function<vec3(uint32_t)> Position{};
    std::function<quat(uint32_t)> Rotation{}; // Of any length
    std::function<vec3(uint32_t)> Scale{};
    std::function<float(uint32_t)> Opacity{};
    std::function<void(uint32_t, std::span<vec3>)> Harmonics{};
    std::function<vec3(uint32_t)> Place{}; // Orders the splats in place of their positions
    std::vector<CustomAttribute> Attributes{}; // Others
};

// Build a Gaussian cloud with its splats in spatial order and unit rotations.
// Leave out splats with an infinite or undefined value, which have no place or size to draw.
MeshSource SplatCloud(const SplatSource &);
