#include "ml/Compiled.h"
#include "ml/Models.h"
#include "numeric/VectorMath.h"

namespace ml {
namespace {
using numeric::dvec3;

// The padding token of the image model, from MeshEditorML's models/flux2-klein-4b/export.py
constexpr int64_t PadToken{151643};

// The array reads `texels` in place, so they must outlive it.
mx::array ShownImage(std::span<const float> texels, Extent2D grid) {
    const int height = int(grid.Height), width = int(grid.Width), views = int(texels.size() / (4u * size_t(width) * height));
    const auto linear = mx::clip(mx::slice(View(texels, {views, height, width, 4}), {0, 0, 0, 0}, {views, height, width, 3}), mx::array{0.f}, mx::array{1.f});
    return mx::where(linear <= mx::array{.0031308f}, linear * mx::array{12.92f}, mx::array{1.055f} * mx::power(linear, mx::array{1.f / 2.4f}) - mx::array{.055f});
}

// At z 0 of the view plane, whose diagonal is 2
dvec3 OnViewPlane(Extent2D grid, uint32_t row, uint32_t column) {
    const double aspect = double(grid.Width) / double(grid.Height), diagonal = std::sqrt(1.0 + aspect * aspect);
    return {aspect / diagonal * (2.0 * column + 1.0 - grid.Width) / grid.Width, 1.0 / diagonal * (2.0 * row + 1.0 - grid.Height) / grid.Height, 0.0};
}
// Focal is in units of half the image's diagonal. Shift is added to every point's z.
struct FittedCamera {
    double Focal{1.0}, Shift{}, Cost{};
    std::vector<dvec3> Errors{};
};
// Minimize the sum of |focal * xy / (z + shift) - uv|^2 as the model's code does: closed-form focal length for each shift, and Levenberg-Marquardt on the shift.
FittedCamera FitCamera(std::span<const float> points, Extent2D grid) {
    constexpr uint32_t Side{64};
    struct Sample {
        dvec3 Seen, Across;
        double Away;
    };
    std::vector<Sample> samples;
    for (uint32_t i = 0u; i < Side * Side; ++i) {
        const uint32_t row = i / Side * grid.Height / Side, column = i % Side * grid.Width / Side;
        const auto *point = &points[4u * (size_t(row) * grid.Width + column)];
        if (point[3] > .5f) samples.push_back({OnViewPlane(grid, row, column), {point[0], point[1], 0.0}, point[2]});
    }
    const auto fit = [&](double shift) {
        double along = 0.0, squared = 0.0;
        for (const auto &s : samples) {
            const auto shown = s.Across / (s.Away + shift);
            along += Dot(shown, s.Seen);
            squared += Dot(shown, shown);
        }
        FittedCamera made{along / squared, shift};
        for (const auto &s : samples) {
            made.Errors.push_back(made.Focal * s.Across / (s.Away + shift) - s.Seen);
            made.Cost += Dot(made.Errors.back(), made.Errors.back());
        }
        return made;
    };
    auto best = fit(0.0);
    if (samples.size() < 2u || !std::isfinite(best.Cost)) return {};
    double damping = 1e-3;
    bool settled = false;
    for (uint32_t tries = 0u; !settled && tries < 100u && damping < 1e12; ++tries) {
        const double shift = best.Shift, step = 1e-7 * (1.0 + std::abs(shift));
        const auto beside = fit(shift + step);
        double slope = 0.0, curve = 0.0;
        for (size_t i = 0u; i < samples.size(); ++i) {
            const auto change = (beside.Errors[i] - best.Errors[i]) / step;
            slope += Dot(change, best.Errors[i]);
            curve += Dot(change, change);
        }
        if (!(curve > 0.0)) break;
        auto next = fit(shift - slope / (curve * (1.0 + damping)));
        const double gain = best.Cost - next.Cost;
        damping = gain > 0.0 ? std::max(damping / 10.0, 1e-12) : damping * 10.0;
        settled = gain > 0.0 && gain <= 1e-12 * best.Cost;
        if (gain > 0.0) best = std::move(next);
    }
    return best;
}
std::optional<FittedCamera> MeasuredPoints(std::span<const float> texels, Extent2D grid, std::span<float> points) {
    return Run([&] -> std::optional<FittedCamera> {
        // Output 1 is the points with their mask, and output 2 the scale to metres.
        const auto arrays = Evaluated(FunctionOf("image2normal.mlx")({ShownImage(texels, grid)}));
        const auto located = Floats(arrays.at(1), points.size());
        const std::span model{located.data<float>(), located.size()};
        const auto camera = FitCamera(model, grid);
        const double metres = Floats(arrays.at(2), 1u).item<float>();
        for (size_t at = 0u; at < points.size(); at += 4u) {
            const double depth = metres * (double(model[at + 2u]) + camera.Shift);
            const auto on = OnViewPlane(grid, uint32_t(at / 4u / grid.Width), uint32_t(at / 4u % grid.Width));
            // The model's y points down and its z away from the viewer.
            points[at] = float(depth * on.x / camera.Focal);
            points[at + 1u] = float(-depth * on.y / camera.Focal);
            points[at + 2u] = float(-depth);
            points[at + 3u] = depth > 0.0 ? model[at + 3u] : 0.f;
        }
        return camera;
    });
}
// The depth model's confidence is at least 1.
mx::array Sureness(const mx::array &confidence) { return mx::array{1.f} - mx::reciprocal(confidence); }
} // namespace

bool EstimateImage(std::string_view node, std::span<const float> texels, Extent2D grid, std::span<float> estimate) {
    if (node == "image2points") return MeasuredPoints(texels, grid, estimate).has_value();
    if (node == "image2metricdepth") {
        std::vector<float> points(estimate.size() * 4u);
        if (!MeasuredPoints(texels, grid, points)) return false;
        for (size_t texel = 0u; texel < estimate.size(); ++texel) {
            const float *point = &points[4u * texel];
            estimate[texel] = point[3] > .5f ? -point[2] : 0.f;
        }
        return true;
    }
    if (node == "image2normal") return Run([&] { return Copied(FunctionOf("image2normal.mlx")({ShownImage(texels, grid)})[0], estimate); });
    return Run([&] {
        const auto arrays = FunctionOf("image2depth.mlx")({ShownImage(texels, grid)});
        // Copied evaluates `farthest`, so item() does not compute it again.
        const auto farthest = mx::max(arrays[0]);
        return Copied(mx::stack({arrays[0] / farthest, Sureness(arrays.at(1))}, -1), estimate) && farthest.item<float>() > 0.f;
    }, CacheBytes, false);
}

std::vector<std::byte> TextImage(std::string_view node, std::string_view prompt, int32_t seed, std::span<const std::byte> picture) {
    // From MeshEditorML's models/flux2-klein-4b/export.py
    constexpr int TextTokens{512}, NoiseChannels{128}, Side{int(TextImageSide)}, NoiseSide{Side / 16};
    const auto tokens = Tokens(node, prompt);
    if (tokens.empty()) return {};
    return Run([&] {
        auto inputs = TokenRows(tokens, {1, TextTokens}, PadToken);
        // Match the Python pipeline's noise for the seed.
        inputs.push_back(mx::astype(mx::random::normal({1, NoiseChannels, NoiseSide, NoiseSide}, mx::float32, mx::random::key(uint64_t(seed))), mx::bfloat16));
        if (!picture.empty()) inputs.push_back(mx::expand_dims(mx::transpose(ByteImage(picture, TextImageSide), {2, 0, 1}), 0) * mx::array{2.f} - mx::array{1.f});
        const auto drawn = mx::reshape(FunctionOf(std::string{node} + ".mlx")(inputs)[0], {Side, Side, 3});
        const auto bytes = Evaluated(mx::contiguous(mx::pad(mx::astype(mx::round(mx::clip(drawn, mx::array{0.f}, mx::array{1.f}) * mx::array{255.f}), mx::uint8), {{0, 0}, {0, 0}, {0, 1}}, mx::array(uint8_t{255}))));
        mx::clear_cache();
        const auto *first = reinterpret_cast<const std::byte *>(bytes.data<uint8_t>());
        return std::vector(first, first + bytes.size());
    }, MediumCacheBytes);
}
} // namespace ml
