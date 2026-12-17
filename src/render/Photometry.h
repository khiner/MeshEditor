#pragma once

#include <expected>
#include <filesystem>
#include <vector>

struct Photometry {
    // Type, vertical and horizontal counts, tilt geometry and count, then axes, planes and tilt pairs.
    std::vector<float> Table;
    float Gain{};
};
std::expected<Photometry, std::string> ReadPhotometry(const std::filesystem::path &);
