#pragma once

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace usd {
// Both axes use the source stage's native time codes. Only the first column follows the timeline.
using ClipPoint = std::array<double, 2>;
using ClipPoints = std::vector<ClipPoint>;
inline double PointTime(const ClipPoint &p) { return p[0]; }
inline size_t ClipIndex(const ClipPoints &points, double time) {
    const auto it = std::ranges::upper_bound(points, time, {}, PointTime);
    return it == points.begin() ? 0 : size_t(it - points.begin() - 1);
}
struct ClipSet {
    std::string Name{"default"}, Prim;
    std::vector<std::string> Files;
    ClipPoints Active, Times;
    std::string Manifest;
    bool InterpolateMissing{};
    double First() const { return Times.empty() ? Active.front()[0] : std::min(Active.front()[0], Times.front()[0]); }
    double Last() const { return Times.empty() ? Active.back()[0] : std::max(Active.back()[0], Times.back()[0]); }
    auto &Points(this auto &self, bool timing) { return timing ? self.Times : self.Active; }
    void ForEachAsset(this auto &self, auto visit) {
        for (auto &file : self.Files) visit(file);
        if (!self.Manifest.empty()) visit(self.Manifest);
    }
    bool operator==(const ClipSet &) const = default;
};
using ClipSets = std::vector<ClipSet>; // Strongest first
} // namespace usd
