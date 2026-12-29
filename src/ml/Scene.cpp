#include "ml/Scene.h"

#include "File.h"
#include "Parallel.h"
#include "gpu/SphericalHarmonics.h"
#include "image/ImageDecode.h"
#include "numeric/QuaternionMath.h"

#include <format>
#include <numeric>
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

// Return the scale of the estimated depths, by the spread of known cameras. Fill `cameras` with the estimated ones if none is known.
float Placed(std::span<const ImageCamera> estimated, std::vector<ImageCamera> &cameras) {
    const auto found = estimated | std::views::transform(Flipped) | std::ranges::to<std::vector>();
    const double of_known = Spread(cameras), of_found = Spread(found);
    if (!cameras.empty()) return of_known > 0.0 && of_found > 0.0 ? float(std::sqrt(of_known / of_found)) : 1.f;
    // The model's reference image need not be the first.
    for (const auto &camera : found) cameras.push_back(Within(found.front(), camera));
    return 1.f;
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
    const float scale = Placed(EstimatedCameras(estimate, count / texels), cameras);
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

SplatSource SceneSplats(SplatEstimate estimate, Extent2D grid, std::vector<ImageCamera> &cameras, float minimum_opacity) {
    constexpr uint32_t Harmonics{9u};
    struct TexelSplat {
        _Float16 Across, Down, Scale[3], Rotation[4], Color[3][Harmonics], Away, Opacity;
    };
    static_assert(sizeof(TexelSplat) == 38u * sizeof(_Float16));
    struct View {
        vec3 Place;
        quat Turn; // From the camera's axes as the model has them
        float Across, Down; // Half the image plane at distance one
        std::array<GpuArray<float, Harmonics>, Harmonics> Turned; // Each harmonic after the turn, with the model's scale
    };
    struct Texels {
        SplatEstimate Estimate;
        Extent2D Grid;
        float Scale;
        std::vector<View> Views{};
        std::vector<uint32_t> Kept{};

        const TexelSplat *Splats() const { return reinterpret_cast<const TexelSplat *>(Estimate.Splats.data()); }
        size_t PerView() const { return size_t(Grid.Width) * Grid.Height; }
        const TexelSplat &Splat(uint32_t at) const { return Splats()[Kept[at]]; }
        const View &ViewOf(uint32_t at) const { return Views[Kept[at] / PerView()]; }
        float Away(uint32_t at) const { return (Estimate.Scene[Kept[at]] + float(Splat(at).Away)) * Scale; }
    };
    const size_t count = estimate.Splats.size() * sizeof(_Float16) / sizeof(TexelSplat), views = count / (size_t(grid.Width) * grid.Height);
    const float scale = Placed(EstimatedCameras(estimate.Scene, views), cameras);
    const auto texels = std::make_shared<Texels>(std::move(estimate), grid, scale);
    for (const auto &[place, turn, fov] : cameras) {
        auto &view = texels->Views.emplace_back(place, Unit(turn) * quat{0.f, 1.f, 0.f, 0.f}, std::tan(.5f * fov.y), std::tan(.5f * fov.x));
        for (uint32_t k = 0u; k < Harmonics; ++k) {
            GpuArray<float, Harmonics> unit{};
            unit[k] = k == 0u ? 1.f : k < 4u ? .025f :
                                               .00625f;
            view.Turned[k] = RotateHarmonics(unit, Harmonics, [&](float x, float y, float z) { return Rotate(Conjugate(view.Turn), vec3{x, y, z}); });
        }
    }
    const auto share = [](float value) { return 1.f / (1.f + std::exp(-value)); };
    const auto keeps = [&, splats = texels->Splats()](uint32_t i) { return !(share(splats[i].Opacity) < minimum_opacity); };
    constexpr uint32_t RunTexels{1u << 14u};
    std::vector<std::vector<uint32_t>> runs(count / RunTexels + 1u);
    ParallelRuns(count, RunTexels, [&](uint32_t run, size_t first, size_t last) { runs[run] = std::views::iota(uint32_t(first), uint32_t(last)) | std::views::filter(keeps) | std::ranges::to<std::vector>(); });
    auto &kept = texels->Kept;
    kept.reserve(count);
    for (const auto &run : runs) kept.append_range(run);
    std::vector<uint32_t> confidence(kept.size()), view_of(kept.size());
    ParallelEach(kept.size(), [&](size_t at) {
        confidence[at] = std::bit_cast<uint32_t>(texels->Estimate.Scene[count + kept[at]]);
        view_of[at] = uint32_t(kept[at] / texels->PerView());
    });
    return {
        .Count = uint32_t(kept.size()),
        .HarmonicCount = Harmonics,
        .Position = [texels](uint32_t at) {
            const auto &made = texels->Splat(at);
            const auto &view = texels->ViewOf(at);
            const auto [width, height] = texels->Grid;
            const auto i = texels->Kept[at] % texels->PerView();
            const vec3 toward{
                view.Across * (2.f * (float(i % width) + .5f + float(made.Across)) / float(width) - 1.f),
                view.Down * (2.f * (float(i / width) + .5f + float(made.Down)) / float(height) - 1.f),
                1.f,
            };
            return view.Place + Rotate(view.Turn, Normalize(toward) * texels->Away(at)); },
        .Rotation = [texels](uint32_t at) {
            const auto &[x, y, z, w] = texels->Splat(at).Rotation;
            return texels->ViewOf(at).Turn * Unit({w, x, y, z}); },
        .Scale = [texels, share](uint32_t at) {
            constexpr float LeastSize{1e-5f}, MostSize{30.f};
            const auto &size = texels->Splat(at).Scale;
            const auto &view = texels->ViewOf(at);
            // The model scales by a tenth of the sum of a texel's sides.
            return (vec3{share(size[0]), share(size[1]), share(size[2])} * (MostSize - LeastSize) + LeastSize) *
                (texels->Away(at) * .2f * (view.Across / float(texels->Grid.Width) + view.Down / float(texels->Grid.Height))); },
        .Opacity = [texels, share](uint32_t at) { return share(texels->Splat(at).Opacity); },
        .Harmonics = [texels](uint32_t at, std::span<vec3> values) {
            const auto &color = texels->Splat(at).Color;
            const auto &turned = texels->ViewOf(at).Turned;
            // A turn mixes the harmonics of one degree.
            for (uint32_t first = 0u, end = 1u, step = 3u; first < Harmonics; first = end, end += step, step += 2u) {
                for (uint32_t to = first; to < end; ++to) {
                    values[to] = {};
                    for (uint32_t from = first; from < end; ++from) values[to] += vec3{color[0][from], color[1][from], color[2][from]} * turned[from][to];
                }
            } },
        .Attributes = {{AttributeNameOf("confidence"), AttributeType::Float, std::move(confidence)}, {AttributeNameOf("view"), AttributeType::Int, std::move(view_of)}},
    };
}

float EstimatedFov(std::span<const float> picture, Extent2D grid, float aspect) {
    std::vector<float> estimate(SceneEstimateFloats(grid, 1u));
    // Without the model, use the lens that the splat model's code assumes.
    return SceneDepth(picture, grid, 1u, {}, true, estimate) ? EstimatedCameras(estimate, 1u)[0].Fov.x : FilmFieldOfView(30.f, aspect);
}

namespace {
constexpr std::array CameraProperties{"x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3", "fov_y", "fov_x"};
} // namespace

std::pair<std::string, std::vector<float>> CameraElement(std::span<const ImageCamera> cameras) {
    auto header = std::format("element camera {}\n", cameras.size());
    for (const auto *name : CameraProperties) header += std::format("property float {}\n", name);
    std::vector<float> rows;
    for (const auto &[p, q, fov] : cameras) rows.append_range(std::array{p.x, p.y, p.z, q.w, q.x, q.y, q.z, fov.x, fov.y});
    return {std::move(header), std::move(rows)};
}

std::vector<ImageCamera> ReadCameras(const std::filesystem::path &file, size_t count) {
    using Row = std::array<float, CameraProperties.size()>;
    const auto mapped = File::Map(file);
    if (!mapped || mapped->Bytes.size() < count * sizeof(Row)) return {};
    auto rows = mapped->Bytes.last(count * sizeof(Row));
    return File::Take<Row>(rows, count) | std::views::transform([](const Row &v) { return ImageCamera{{v[0], v[1], v[2]}, {v[3], v[4], v[5], v[6]}, {v[7], v[8]}}; }) | std::ranges::to<std::vector>();
}
} // namespace ml
