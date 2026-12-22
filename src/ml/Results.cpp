#include "ml/Geometry.h"
#include "ml/Models.h"

#include <limits>

// Also built without the models, for results stored in a document
namespace ml {
std::vector<uint32_t> PartLabels(std::span<const uint32_t> joins, uint32_t count) {
    const size_t faces = joins.size() / 2u + 1u;
    std::vector<uint32_t> part_of(2u * faces - 1u), number(part_of.size(), ~0u), labels(faces);
    std::ranges::iota(part_of, 0u);
    // Applying all but the last count - 1 joins leaves count parts.
    for (size_t join = faces - std::clamp<size_t>(count, 1u, faces); join-- > 0u;) part_of[joins[2u * join]] = part_of[joins[2u * join + 1u]] = part_of[faces + join];
    uint32_t next = 0u;
    for (uint32_t face = 0u; face < faces; ++face) {
        auto &part = number[part_of[face]];
        if (part == ~0u) part = next++;
        labels[face] = part;
    }
    return labels;
}

std::vector<uint32_t> NearestPoints(std::span<const float> points, std::span<const float> queries) {
    // Sort the points along the longest axis, then search from each query outward until the distance along the axis alone is too far.
    const auto [low, high] = Bounds(Points(points));
    const size_t axis = LongestAxis(high - low);
    std::vector<uint32_t> order(points.size() / 3u), nearest(queries.size() / 3u);
    std::iota(order.begin(), order.end(), 0u);
    const auto along = [&](uint32_t point) { return points[size_t(point) * 3u + axis]; };
    std::ranges::sort(order, {}, along);
    ParallelEach(nearest.size(), [&](size_t q) {
        const float *query = &queries[q * 3u];
        std::pair best{std::numeric_limits<float>::max(), 0u};
        // Return whether a farther point along the axis may be nearer.
        const auto reads = [&](uint32_t index) {
            const float *point = &points[size_t(index) * 3u];
            const float dx = point[0] - query[0], dy = point[1] - query[1], dz = point[2] - query[2], reach = point[axis] - query[axis];
            best = std::min(best, {dx * dx + dy * dy + dz * dz, index});
            return reach * reach <= best.first;
        };
        const auto middle = std::ranges::lower_bound(order, query[axis], {}, along);
        for (auto at = middle; at != order.end() && reads(*at);) ++at;
        for (auto at = middle; at != order.begin() && reads(*--at);) {}
        nearest[q] = best.second;
    });
    return nearest;
}
} // namespace ml
