#include "ml/Geometry.h"
#include "ml/Models.h"

#include "File.h"

#include <limits>
#include <ranges>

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

std::optional<Motion> ReadMotion(const std::filesystem::path &file) {
    const auto bytes = File::Read(file).value_or({});
    auto left = std::span{bytes};
    if (left.size() < 2u * sizeof(uint32_t)) return {};
    const auto counts = File::Take<uint32_t>(left, 2u);
    const size_t bones = counts[0], keys = counts[1];
    if (bones == 0u || keys == 0u || keys > left.size() / bones || left.size() != bones * sizeof(uint32_t) + (bones * keys * 4u + keys * 3u) * sizeof(float)) return {};
    return Motion{File::Take<uint32_t>(left, bones), File::Take<float>(left, bones * keys * 4u), File::Take<float>(left, keys * 3u)};
}

bool WriteImages(const std::filesystem::path &file, std::span<const ModelImage> images) {
    std::vector<std::byte> bytes;
    for (const auto &[extent, components, texels] : images) {
        const std::array<uint32_t, 3> header{extent.Width, extent.Height, components};
        const auto halves = texels | std::views::transform([](float value) { return _Float16(value); }) | std::ranges::to<std::vector>();
        bytes.append_range(std::as_bytes(std::span{header}));
        bytes.append_range(std::as_bytes(std::span{halves}));
    }
    return File::WriteAtomic(file, bytes).has_value();
}
std::vector<ModelImage> ReadImages(const std::filesystem::path &file) {
    const auto bytes = File::Read(file).value_or({});
    std::vector<ModelImage> images;
    constexpr uint32_t MostTexels{16384}; // Along a side of a texture
    for (auto left = std::span{bytes}; !left.empty();) {
        if (left.size() < 3u * sizeof(uint32_t)) return {};
        const auto header = File::Take<uint32_t>(left, 3u);
        const auto width = header[0], height = header[1], components = header[2];
        const auto most = left.size() / sizeof(_Float16);
        if (width == 0u || height == 0u || std::max(width, height) > MostTexels || components == 0u || components > 4u || width > most / height || size_t(width) * height > most / components) return {};
        const auto halves = File::Take<_Float16>(left, size_t(width) * height * components);
        images.push_back({{width, height}, components, {halves.begin(), halves.end()}});
    }
    return images;
}

std::vector<float> ReadFace(const std::filesystem::path &file) {
    const auto bytes = File::Read(file).value_or({});
    if (bytes.size() % (FaceShapes.size() * sizeof(float)) != 0u) return {};
    auto left = std::span{bytes};
    return File::Take<float>(left, bytes.size() / sizeof(float));
}
} // namespace ml
