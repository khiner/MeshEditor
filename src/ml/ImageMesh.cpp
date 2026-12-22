#include "ml/Compiled.h"
#include "ml/Geometry.h"
#include "ml/Models.h"

#include "FlatKeyMap.h"
#include "image/ImageEncode.h"
#include "mesh/TriangulatedFaces.h"

#include <format>
#include <limits>
#include <ranges>

namespace ml {
namespace {
using numeric::vec2;
constexpr float Infinity{std::numeric_limits<float>::infinity()};
constexpr uint32_t MeshImageSide{512}, PaintedSide{2048};
// The model's input: MeshImageSide rows of MeshImageSide texels of three sRGB-encoded floats from 0 to 1, with the object filling it on black
std::optional<std::vector<float>> ObjectImage(std::span<const std::byte> rgba, Extent2D extent) {
    const int width = int(extent.Width), height = int(extent.Height);
    const size_t texels = size_t(extent.Width) * extent.Height;
    if (texels == 0u || rgba.size() != texels * 4u) return {};
    std::vector<float> mask(texels);
    for (size_t i = 0u; i < texels; ++i) mask[i] = float(rgba[i * 4u + 3u]) / 255.f;
    if (std::ranges::min(mask) == 1.f && !SubjectMask(rgba, extent, mask)) return {};

    // Mask threshold for the object, as the object model was trained
    constexpr float Least{.8f};
    vec2 low{Infinity}, high{-Infinity};
    for (size_t i = 0u; i < texels; ++i) {
        const vec2 at{i % extent.Width, i / extent.Width};
        if (mask[i] > Least) low = Min(low, at), high = Max(high, at);
    }
    if (high.x < low.x) return {};
    const auto box = high - low + 1.f;
    const float side = std::max(box.x, box.y);
    const auto origin = low + .5f * (box - side);
    const auto texel = [&](int x, int y) -> vec3 {
        if (x < 0 || y < 0 || x >= width || y >= height) return {};
        const size_t at = size_t(y) * width + x;
        return vec3{float(rgba[at * 4u]), float(rgba[at * 4u + 1u]), float(rgba[at * 4u + 2u])} / 255.f * std::clamp(mask[at], 0.f, 1.f);
    };
    const auto between = [&](vec2 at) {
        const int x = int(std::floor(at.x - .5f)), y = int(std::floor(at.y - .5f));
        const auto past = at - .5f - vec2{x, y};
        return Mix(Mix(texel(x, y), texel(x + 1, y), past.x), Mix(texel(x, y + 1), texel(x + 1, y + 1), past.x), past.y);
    };
    // Average a grid of bilinear taps over each output texel's footprint.
    const float step = side / float(MeshImageSide);
    const int taps = std::clamp(int(std::ceil(step)), 1, 8);
    std::vector<float> image;
    for (uint32_t i = 0u; i < MeshImageSide * MeshImageSide; ++i) {
        vec3 sum{};
        for (int tap = 0; tap < taps * taps; ++tap) sum += between(origin + (vec2{i % MeshImageSide, i / MeshImageSide} + (vec2{tap % taps, tap / taps} + .5f) / float(taps)) * step);
        image.append_range(Floats(std::array{sum / float(taps * taps)}));
    }
    return image;
}

// From MeshEditorML's models/trellis2-4b/export.py and native.py
constexpr int ObjectSteps{8}, StructureSide{16}, StructureChannels{8}, LatentChannels{32}, CoarseSide{32};
// Stretch crowds the steps toward the start. A strength of 1 is no guidance.
struct Flow {
    std::string_view Part;
    float Strength, Rescale, Stretch;
};
constexpr Flow Structure{"structure", 7.5f, .7f, 5.f}, Shape{"shape", 7.5f, .5f, 3.f}, Texture{"texture", 1.f, 0.f, 3.f};

// A function of the object model. It is freed after its use: its traces, and the mapping of its weights, whose pages return to the file cache.
struct ObjectFunction {
    const Function &Call;
    explicit ObjectFunction(std::string_view part) : Call(FunctionOf(std::format("image2mesh.trellis/{}.mlx", part))) {}
    ObjectFunction(const ObjectFunction &) = delete;
    ~ObjectFunction() { FreeFunction(Call); }
};
// Euler steps from time 1 to 0, guided against an all-zero condition until time 0.6
mx::array Sampled(const Flow &flow, mx::array x, const mx::array &coords, const mx::array &cond, const mx::array *beside = nullptr) {
    constexpr float Least{1e-5f};
    const ObjectFunction velocity_of{flow.Part};
    const auto keys = Evaluated(velocity_of.Call({cond}));
    const auto time_at = [&](int step) {
        const float t = 1.f - float(step) / float(ObjectSteps);
        return flow.Stretch * t / (1.f + (flow.Stretch - 1.f) * t);
    };
    for (int step = 0; step < ObjectSteps; ++step) {
        const float now = time_at(step), after = time_at(step + 1);
        const auto read = beside ? mx::concatenate({x, *beside}, 1) : x;
        const mx::array time(std::initializer_list<float>{1000.f * now});
        auto velocity = velocity_of.Call({read, time, coords, keys[0], keys[1]})[0];
        if (flow.Strength != 1.f && now >= .6f) {
            const auto guided = flow.Strength * velocity + (1.f - flow.Strength) * velocity_of.Call({read, time, coords})[0];
            // Scale the guided end prediction to the unguided one's standard deviation.
            const float reach = Least + (1.f - Least) * now;
            const auto from = (1.f - Least) * x, end = from - reach * velocity, guided_end = from - reach * guided;
            const auto scaled = guided_end * (mx::sqrt(mx::var(end)) / mx::sqrt(mx::var(guided_end)));
            velocity = (from - (flow.Rescale * scaled + (1.f - flow.Rescale) * guided_end)) / reach;
        }
        x = x - (now - after) * velocity;
        mx::eval(x);
    }
    return x;
}
// ImageNet's mean and standard deviation, as the encoder was trained
mx::array Encoded(std::span<const float> image) {
    const int side = int(MeshImageSide);
    const auto pixels = (View(image, {1, side, side, 3}) - mx::array({.485f, .456f, .406f})) / mx::array({.229f, .224f, .225f});
    return Evaluated(ObjectFunction{"encoder"}.Call({pixels}))[0];
}
mx::array Rows(std::span<const int32_t> values, int width) { return mx::array(values.data(), {int(values.size()) / width, width}, mx::int32); }
mx::array Indices(std::span<const int32_t> values) { return mx::array(values.data(), {int(values.size())}, mx::int32); }
// Per level of the decoders and shape encoder, from the latent's level
constexpr std::array<uint32_t, 5> LevelChannels{1024u, 512u, 256u, 128u, 64u}, LevelBlocks{4u, 16u, 8u, 4u, 0u};
// Maximum voxels times channels per call: a convolution gathers every voxel's 27 neighbors at once, 0.75 GB for this many 16-bit values.
// A part of a larger level includes the voxels within one neighbor step per convolution.
constexpr size_t CallValues{14u << 20u};
// `part` receives consecutive rows and returns sorted rows that contain them, and their results. Only the given rows are kept, so the rest are freed before concatenation.
std::vector<mx::array> InParts(size_t count, size_t values, auto &&part) {
    const size_t calls = std::max<size_t>(1u, (values + CallValues - 1u) / CallValues);
    std::vector<std::vector<mx::array>> parts;
    for (size_t call = 0u; call < calls; ++call) {
        const auto rows = std::views::iota(int32_t(count * call / calls), int32_t(count * (call + 1u) / calls)) | std::ranges::to<std::vector>();
        const auto [within, results] = part(rows);
        const auto at = int(std::ranges::lower_bound(within, rows.front()) - within.begin());
        parts.resize(results.size());
        for (size_t r = 0u; r < results.size(); ++r) parts[r].push_back(Evaluated(mx::take(results[r], mx::arange(at, at + int(rows.size()), mx::int32), 0)));
    }
    std::vector<mx::array> joined;
    for (const auto &each : parts) joined.push_back(mx::concatenate(each, 0));
    return Evaluated(std::move(joined));
}

// One level of the decoders and the shape encoder: the kept rows of the eight-fold features of the level above, those voxels, and their neighbor table
struct VoxelLevel {
    std::vector<int32_t> Rows, Coords, Table;
};
// `levels` starts with the latent's level. The shape decoder's logits choose each level that is not given, which is added.
std::vector<float> Decoded(std::string_view decoder, const mx::array &latent, std::vector<VoxelLevel> &levels) {
    auto out = Evaluated(ObjectFunction{std::format("{}.0", decoder)}.Call({latent, Rows(levels[0].Table, 27)}));
    for (size_t level = 1u; level < 5u; ++level) {
        if (levels.size() == level) {
            auto &below = levels.emplace_back();
            KeptChildren(levels[level - 1u].Coords, Values(out[0]), below.Rows, below.Coords);
            if (below.Rows.empty()) throw std::runtime_error{"no voxels"};
            below.Table = VoxelNeighbors(below.Coords);
        }
        const auto &rows = levels[level].Rows, &table = levels[level].Table;
        // One convolution for the previous level's split, one per block, and one for the next level's split
        const uint32_t steps = 1u + LevelBlocks[level] + (level < 4u ? 1u : 0u);
        const ObjectFunction next{std::format("{}.{}", decoder, level)};
        out = InParts(rows.size(), rows.size() * LevelChannels[level], [&](std::span<const int32_t> part) {
            auto within = RowsWithin(part, table, 27u, steps);
            const auto kept = within | std::views::transform([&](int32_t at) { return rows[at]; }) | std::ranges::to<std::vector>();
            auto results = next.Call({out[out.size() - 2u], out.back(), Indices(kept), Rows(TableAmong(within, within, table, 27u, rows.size()), 27)});
            return std::pair{std::move(within), std::move(results)};
        });
    }
    return Values(out[0]);
}
// The mesh's voxels, as from MeshVoxels, with the texture decoder's values for each
auto ObjectSurface(std::span<const float> image, std::span<const float> positions, std::span<const uint32_t> triangles, uint64_t seed) {
    return Run([&] {
        std::pair<std::vector<int32_t>, std::vector<float>> surface;
        const auto cond = Encoded(image);
        std::vector<VoxelLevel> levels(5u);
        std::vector<float> features;
        MeshVoxels(positions, triangles, levels[4].Coords, features);
        if (levels[4].Coords.empty()) return surface;
        levels[4].Table = VoxelNeighbors(levels[4].Coords);
        mx::array x(features.data(), {int(features.size() / 6u), 6}, mx::float32);
        for (size_t level = 4u; level > 0u; --level) {
            auto &[rows, coords, table] = levels[level];
            auto &above = levels[level - 1u];
            VoxelParents(coords, above.Coords, rows);
            above.Table = VoxelNeighbors(above.Coords);
            const size_t parents = above.Coords.size() / 3u, count = rows.size();
            // `count` for a missing child
            std::vector children(parents * 8u, int32_t(count));
            for (size_t row = 0u; row < count; ++row) children[rows[row]] = int32_t(row);
            // One convolution per block, one more over the level's own voxels, and one over the coarser level's
            const ObjectFunction stage{std::format("shape-encoder.{}", 4u - level)};
            x = InParts(parents, count * LevelChannels[level], [&](std::span<const int32_t> part) {
                auto over = RowsWithin(part, above.Table, 27u, 1u);
                std::vector<int32_t> under;
                for (const auto parent : over) {
                    for (const auto row : std::span{children}.subspan(size_t(parent) * 8u, 8u)) {
                        if (size_t(row) < count) under.push_back(row);
                    }
                }
                std::ranges::sort(under);
                const auto within = RowsWithin(under, table, 27u, LevelBlocks[level] + 1u);
                auto results = stage.Call({mx::take(x, Indices(within), 0), Rows(TableAmong(within, within, table, 27u, count), 27), Rows(TableAmong(over, within, children, 8u, count), 8), Rows(TableAmong(over, over, above.Table, 27u, parents), 27)});
                return std::pair{std::move(over), std::move(results)};
            })[0];
        }
        const auto shape = Evaluated(ObjectFunction{"shape-encoder.4"}.Call({x, Rows(levels[0].Table, 27)}))[0];
        const auto noise = mx::random::normal({int(levels[0].Coords.size() / 3u), LatentChannels}, mx::float32, mx::random::key(seed));
        const auto texture = Sampled(Texture, noise, Rows(levels[0].Coords, 3), cond, &shape);
        surface.second = Decoded("texture-decoder", texture, levels), surface.first = std::move(levels.back().Coords);
        return surface;
    }, LargeCacheBytes);
}

// Call `texel(x, y, a, b, c)` with barycentric weights for each texel of the triangle in rows [first_row, last_row) until it returns false. Coordinates wrap as in a repeating texture read.
void OverTriangle(const std::array<double, 3> &x, const std::array<double, 3> &y, uint32_t first_row, uint32_t last_row, auto &&texel) {
    const double area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
    const auto far = [](double at) { return std::abs(at) > double(1u << 30u); };
    if (area == 0. || !std::isfinite(area) || std::ranges::any_of(x, far) || std::ranges::any_of(y, far)) return;
    const double over = 1. / area;
    const double slope_b = (y[2] - y[0]) * over, slope_c = -(y[1] - y[0]) * over;
    const auto wrapped = [&](int64_t at) { return uint32_t((at % PaintedSide + PaintedSide) % PaintedSide); };
    const auto bottom = int64_t(std::floor(std::ranges::max(y)));
    for (auto row = int64_t(std::ceil(std::ranges::min(y))); row <= bottom; ++row) {
        // Skip to the next row in the range.
        if (const auto v = wrapped(row); v < first_row || v >= last_row) row += wrapped(int64_t(first_row) - v);
        if (row > bottom) return;
        const double b0 = -x[0] * slope_b - (x[2] - x[0]) * (double(row) - y[0]) * over, c0 = -x[0] * slope_c + (x[1] - x[0]) * (double(row) - y[0]) * over;
        // Pad the span by a texel at each end for rounding.
        double first = std::ranges::min(x), last = std::ranges::max(x);
        for (const auto &[at_zero, slope] : {std::pair{b0, slope_b}, std::pair{c0, slope_c}, std::pair{1. - b0 - c0, -slope_b - slope_c}}) {
            if (slope > 0.) first = std::max(first, -at_zero / slope);
            else if (slope < 0.) last = std::min(last, -at_zero / slope);
        }
        for (auto column = int64_t(std::ceil(first)) - 1; column <= int64_t(std::floor(last)) + 1; ++column) {
            const double b = b0 + slope_b * double(column), c = c0 + slope_c * double(column), a = 1. - b - c;
            if (a >= 0. && b >= 0. && c >= 0. && !texel(wrapped(column), wrapped(row), float(a), float(b), float(c))) return;
        }
    }
}

// One pass of a squared distance transform, over a line of texels `stride` apart: each texel takes the source of the texel that minimizes the squared distance to it plus its `distance`.
void NearestAlong(size_t line, size_t stride, std::span<float> distance, std::span<uint32_t> source) {
    // A texel, its values, and where along the line it starts to be the nearest
    struct Hull {
        float At, Distance, Start;
        uint32_t Source;
    };
    std::vector<Hull> hulls;
    for (uint32_t i = 0u; i < PaintedSide; ++i) {
        Hull next{float(i), distance[line + i * stride], -Infinity, source[line + i * stride]};
        if (!std::isfinite(next.Distance)) continue;
        for (; !hulls.empty(); hulls.pop_back()) {
            const auto &last = hulls.back();
            next.Start = ((next.Distance + next.At * next.At) - (last.Distance + last.At * last.At)) / (2.f * next.At - 2.f * last.At);
            if (next.Start > last.Start) break;
        }
        hulls.push_back(next);
    }
    for (size_t i = 0u, hull = 0u; i < PaintedSide && !hulls.empty(); ++i) {
        while (hull + 1u < hulls.size() && hulls[hull + 1u].Start <= float(i)) ++hull;
        const float along = float(i) - hulls[hull].At;
        distance[line + i * stride] = along * along + hulls[hull].Distance, source[line + i * stride] = hulls[hull].Source;
    }
}
} // namespace

std::optional<ColoredMesh> ObjectMesh(std::span<const std::byte> rgba, Extent2D extent, uint64_t seed) {
    const auto image = ObjectImage(rgba, extent);
    if (!image) return {};
    return Run([&] -> std::optional<ColoredMesh> {
        const auto keys = mx::random::split(mx::random::key(seed), 3);
        const auto noise = [&](int key, mx::Shape shape) { return mx::random::normal(shape, mx::float32, mx::take(keys, key, 0)); };
        const auto cond = Encoded(*image);
        // Cells are in grid order, z outermost.
        const auto cells = [](int32_t side, auto &&kept) {
            std::vector<int32_t> coords;
            for (int32_t cell = 0; cell < side * side * side; ++cell) {
                if (kept(size_t(cell))) coords.append_range(std::array{cell / (side * side), cell / side % side, cell % side});
            }
            return coords;
        };
        const auto whole = Rows(cells(StructureSide, [](size_t) { return true; }), 3);
        const auto structure = Sampled(Structure, noise(0, {whole.shape(0), StructureChannels}), whole, cond);
        const auto occupied = Values(ObjectFunction{"structure-decoder"}.Call({structure})[0]);
        const auto coarse = cells(CoarseSide, [&](size_t cell) { return occupied.at(cell) > 0.f; });
        if (coarse.empty()) return {};
        const auto spots = Rows(coarse, 3);
        const int count = spots.shape(0);
        const auto shape = Sampled(Shape, noise(1, {count, LatentChannels}), spots, cond);
        std::vector levels{VoxelLevel{.Coords = coarse, .Table = VoxelNeighbors(coarse)}};
        const auto features = Decoded("shape-decoder", shape, levels);
        const auto &fine = levels.back().Coords;
        const auto texture = Sampled(Texture, noise(2, {count, LatentChannels}), spots, cond, &shape);
        const auto surface = Decoded("texture-decoder", texture, levels);
        auto mesh = DualGridMesh(features, fine, surface);
        const auto values = VoxelValues(surface, fine, mesh.Positions);
        const size_t vertices = mesh.Positions.size() / 3u;
        mesh.Colors.resize(vertices * 3u), mesh.Metallic.resize(vertices), mesh.Roughness.resize(vertices);
        for (size_t vertex = 0u; vertex < vertices; ++vertex) {
            const auto *at = values.data() + vertex * SurfaceValues;
            for (size_t c = 0u; c < 3u; ++c) mesh.Colors[vertex * 3u + c] = SrgbToLinear(std::clamp(at[c], 0.f, 1.f));
            mesh.Metallic[vertex] = std::clamp(at[3], 0.f, 1.f), mesh.Roughness[vertex] = std::clamp(at[4], 0.f, 1.f);
        }
        return mesh.Indices.empty() ? std::nullopt : std::optional{std::move(mesh)};
    }, LargeCacheBytes);
}

bool WritePaintedMesh(const FacedMesh &mesh, std::span<const std::byte> rgba, Extent2D extent, uint64_t seed, const std::filesystem::path &file) {
    const auto &[positions, sizes, corners, uvs] = mesh;
    // Three indices into `corners` per triangle
    const auto divided = TriangulatedFaces(positions, sizes, corners);
    if (!Installed("image2mesh") || divided.empty() || uvs.size() != corners.size() * 2u) return {};
    const auto image = ObjectImage(rgba, extent);
    if (!image) return {};

    // Merge vertices at identical positions and fit them to a unit cube, as the model's code does.
    std::vector<vec3> placed;
    std::vector<uint32_t> indices;
    {
        FlatKeyMap vertex_at;
        vertex_at.Reset(3u, uint32_t(positions.size() / 3u));
        for (const auto corner : divided) {
            const auto &place = Points(positions)[corners[corner]];
            const auto *key = reinterpret_cast<const uint32_t *>(&place);
            if (!vertex_at.Find(key)) vertex_at.Insert(key, uint32_t(placed.size())), placed.push_back(place);
            indices.push_back(*vertex_at.Find(key));
        }
    }
    const auto vertices = Fitted(placed, .99999f);
    if (vertices.empty()) return {};
    const auto [voxels, voxel_values] = ObjectSurface(*image, Floats(vertices), indices, seed);
    if (voxels.empty()) return {};

    // The first triangle to cover a texel's center wins. Each thread fills a band of rows from the triangles in order.
    constexpr size_t Texels{size_t(PaintedSide) * PaintedSide};
    // Outside the voxels, so its values are all zero
    constexpr vec3 Nowhere{1.f};
    std::vector<vec3> places(Texels, Nowhere);
    ParallelFor(Runs, [&](uint32_t band) {
        const uint32_t first_row = PaintedSide * band / Runs, last_row = PaintedSide * (band + 1u) / Runs;
        size_t left = size_t(last_row - first_row) * PaintedSide;
        for (size_t t = 0u; t < divided.size() && left > 0u; t += 3u) {
            // Texel i's center is at i.
            std::array<double, 3> x, y;
            for (size_t i = 0u; i < 3u; ++i) x[i] = uvs[2u * divided[t + i]] * float(PaintedSide) - .5f, y[i] = uvs[2u * divided[t + i] + 1u] * float(PaintedSide) - .5f;
            OverTriangle(x, y, first_row, last_row, [&](uint32_t column, uint32_t row, float a, float b, float c) {
                auto &place = places[size_t(row) * PaintedSide + column];
                if (place == Nowhere) place = vertices[indices[t]] * a + vertices[indices[t + 1u]] * b + vertices[indices[t + 2u]] * c, --left;
                return left > 0u;
            });
        }
    });
    const auto found = VoxelValues(voxel_values, voxels, Floats(places));
    places = {};
    const auto values_of = [&](size_t texel) { return std::span{found}.subspan(SurfaceValues * texel, SurfaceValues); };

    // A filtered read at a triangle's edge includes the texels outside it, so fill them from the nearest texel with values.
    std::vector<uint32_t> source(Texels);
    std::iota(source.begin(), source.end(), 0u);
    std::vector<float> distance(Texels, Infinity);
    for (size_t texel = 0u; texel < Texels; ++texel) {
        if (std::ranges::any_of(values_of(texel), [](float value) { return value != 0.f; })) distance[texel] = 0.f;
    }
    ParallelEach(PaintedSide, [&](size_t row) { NearestAlong(row * PaintedSide, 1u, distance, source); });
    ParallelEach(PaintedSide, [&](size_t column) { NearestAlong(column, PaintedSide, distance, source); });
    if (!std::isfinite(distance[0])) return {};
    distance = {};

    // glTF stores roughness in green and metallic in blue.
    std::vector<std::byte> color(4u * Texels, std::byte{255}), material(4u * Texels, std::byte{255});
    ParallelEach(Texels, [&](size_t at) {
        const auto values = values_of(source[at]);
        for (uint32_t c = 0u; c < 3u; ++c) color[4u * at + c] = std::byte(ChannelByte(values[c], false));
        material[4u * at] = std::byte{0}, material[4u * at + 1u] = std::byte(ChannelByte(values[4], false)), material[4u * at + 2u] = std::byte(ChannelByte(values[3], false));
    });
    std::expected<std::vector<std::byte>, std::string> encoded[2];
    ParallelFor(2u, [&](uint32_t which) { encoded[which] = EncodeImagePngRgba8(which ? material : color, PaintedSide, PaintedSide, which ? "metallic and roughness" : "base color"); });
    return encoded[0] && encoded[1] && WriteGlb(
        file,
        R"("materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1}}}],"textures":[{"source":0},{"source":1}],"images":[{"bufferView":0,"mimeType":"image/png"},{"bufferView":1,"mimeType":"image/png"}])",
        std::array{std::span<const std::byte>{*encoded[0]}, std::span<const std::byte>{*encoded[1]}}
    );
}
} // namespace ml
