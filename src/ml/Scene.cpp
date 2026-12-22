#include "ml/Scene.h"

#include "numeric/QuaternionMath.h"

#include <ranges>

namespace ml {
namespace {
using numeric::quat, numeric::vec3, numeric::dvec3;

// Unit length with w >= 0, or identity for zero or non-finite length
// Double precision keeps the squared length of any float from overflowing or underflowing.
quat Unit(quat q) {
    const double length = std::sqrt(double(q.w) * q.w + double(q.x) * q.x + double(q.y) * q.y + double(q.z) * q.z);
    if (!std::isfinite(length) || length == 0.0) return {};
    q = {float(q.w / length), float(q.x / length), float(q.y / length), float(q.z / length)};
    return q.w < 0.f ? -q : q;
}

// To or from the model's axes (y down, z away from the viewer), which are MeshEditor's rotated a half turn about x
ImageCamera Flipped(const ImageCamera &camera) {
    const auto &[place, turn, fov] = camera;
    return {{place.x, -place.y, -place.z}, {turn.w, turn.x, -turn.y, -turn.z}, fov};
}

ImageCamera Within(const ImageCamera &first, const ImageCamera &camera) {
    const auto back = Conjugate(Unit(first.Turn));
    return {Rotate(back, camera.Place - first.Place), Unit(back * Unit(camera.Turn)), camera.Fov};
}

double Spread(std::span<const ImageCamera> cameras) {
    dvec3 middle{};
    for (const auto &camera : cameras) middle += dvec3{camera.Place} / double(cameras.size());
    double sum{};
    for (const auto &camera : cameras) sum += Length2(dvec3{camera.Place} - middle);
    return sum;
}
} // namespace

std::vector<ImageCamera> ModelCameras(std::span<const ImageCamera> cameras) {
    auto known = cameras | std::views::transform([&](const auto &camera) { return Flipped(Within(cameras.front(), camera)); }) | std::ranges::to<std::vector>();
    if (known.empty()) return known;
    auto distances = known | std::views::transform([](const auto &camera) { return Length(dvec3{camera.Place}); }) | std::ranges::to<std::vector>();
    // Use the lower median for an even count, as the model's code does.
    const auto middle = distances.begin() + ptrdiff_t((distances.size() - 1u) / 2u);
    std::ranges::nth_element(distances, middle);
    for (auto &camera : known) camera.Place = camera.Place / float(std::max(*middle, .1));
    return known;
}

SceneMesh SceneSurfaces(std::span<const float> pictures, Extent2D grid, std::span<const float> estimate, std::vector<ImageCamera> &cameras) {
    constexpr float Step{1.f / 25.f};
    constexpr uint32_t None{~0u};
    const uint32_t width = grid.Width, height = grid.Height;
    const size_t texels = size_t(width) * height, count = pictures.size() / 4u;
    const auto depth = estimate.first(count), confidence = estimate.subspan(count, count);
    std::vector<ImageCamera> found(count / texels);
    std::memcpy(found.data(), &estimate[2u * count], found.size() * sizeof(ImageCamera));
    for (auto &camera : found) camera = Flipped(camera);
    const double of_known = Spread(cameras), of_found = Spread(found);
    const float scale = of_known > 0.0 && of_found > 0.0 ? float(std::sqrt(of_known / of_found)) : 1.f;
    if (cameras.empty()) {
        // The model's reference image need not be the first.
        for (const auto &camera : found) cameras.push_back(Within(found.front(), camera));
    }
    SceneMesh mesh;
    std::vector<uint32_t> vertex_of(count, None);
    for (size_t view = 0u; view < cameras.size(); ++view) {
        const auto &camera = cameras[view];
        const size_t first = view * texels;
        const auto turn = Unit(camera.Turn);
        const double reach_down = std::tan(.5 * double(camera.Fov.x)), reach_across = std::tan(.5 * double(camera.Fov.y));
        const auto vertex = [&](size_t texel) {
            if (vertex_of[texel] != None) return vertex_of[texel];
            const auto row = uint32_t((texel - first) / width), column = uint32_t(texel % width);
            const double across = (2.0 * column + 1.0 - width) / width, down = (2.0 * row + 1.0 - height) / height, away = double(depth[texel]) * scale;
            const auto point = Rotate(turn, vec3{away * across * reach_across, -away * down * reach_down, -away}) + camera.Place;
            for (uint32_t axis = 0u; axis < 3u; ++axis) {
                mesh.Positions.push_back(point[axis]);
                mesh.Colors.push_back(std::clamp(pictures[texel * 4u + axis], 0.f, 1.f));
            }
            mesh.Confidence.push_back(confidence[texel]);
            mesh.View.push_back(int32_t(view));
            mesh.Coordinates.push_back({(float(column) + .5f) / float(width), 1.f - (float(row) + .5f) / float(height)});
            return vertex_of[texel] = uint32_t(mesh.View.size() - 1u);
        };
        for (size_t texel = first; texel + width < first + texels; ++texel) {
            if ((texel + 1u) % width == 0u) continue;
            // Counter-clockwise as the camera sees them
            for (const auto &corners : {std::array{texel, texel + width, texel + 1u}, std::array{texel + 1u, texel + width, texel + width + 1u}}) {
                const auto [near, most] = std::minmax({depth[corners[0]], depth[corners[1]], depth[corners[2]]});
                if (!std::isfinite(most) || !(near > 0.f) || !(most <= near * (1.f + Step))) continue;
                for (const auto corner : corners) mesh.Indices.push_back(vertex(corner));
            }
        }
    }
    return mesh;
}
} // namespace ml
