#include "Parallel.h"
#include "image/ImageEncode.h"
#include "ml/Compiled.h"
#include "ml/Scene.h"
#include "numeric/VectorMath.h"

#include <ranges>

namespace ml {
namespace {
using numeric::dvec3;

// The padding token of the image and music models, from MeshEditorML's models/flux2-klein-4b/export.py and models/ace-step-15/export.py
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
FittedCamera FitCamera(std::span<const float> points, Extent2D grid, std::optional<double> known) {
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
        FittedCamera made{known.value_or(along / squared), shift};
        for (const auto &s : samples) {
            made.Errors.push_back(made.Focal * s.Across / (s.Away + shift) - s.Seen);
            made.Cost += Dot(made.Errors.back(), made.Errors.back());
        }
        return made;
    };
    auto best = fit(0.0);
    if (samples.size() < 2u || !std::isfinite(best.Cost)) return {known.value_or(1.0)};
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
std::optional<FittedCamera> MeasuredPoints(std::span<const float> texels, Extent2D grid, std::optional<double> focal, std::span<float> points) {
    return Run([&] -> std::optional<FittedCamera> {
        // Output 1 is the points with their mask, and output 2 the scale to metres.
        const auto arrays = Evaluated(FunctionOf("image2normal.mlx")({ShownImage(texels, grid)}));
        const auto located = Floats(arrays.at(1), points.size());
        const std::span model{located.data<float>(), located.size()};
        const auto camera = FitCamera(model, grid, focal);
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
    if (node == "image2points") return MeasuredPoints(texels, grid, {}, estimate).has_value();
    if (node == "image2metricdepth") {
        std::vector<float> scene(SceneEstimateFloats(grid, 1u));
        const bool made = SceneDepth(texels, grid, 1u, {}, true, scene);
        std::ranges::copy_n(scene.begin(), ptrdiff_t(estimate.size()), estimate.begin());
        return made;
    }
    if (node == "image2normal") return Run([&] { return Copied(FunctionOf("image2normal.mlx")({ShownImage(texels, grid)})[0], estimate); });
    return Run([&] {
        const auto arrays = FunctionOf("image2depth.mlx")({ShownImage(texels, grid)});
        // Copied evaluates `farthest`, so item() does not compute it again.
        const auto farthest = mx::max(arrays[0]);
        return Copied(mx::stack({arrays[0] / farthest, Sureness(arrays.at(1))}, -1), estimate) && farthest.item<float>() > 0.f;
    },
               CacheBytes, false);
}

bool SceneDepth(std::span<const float> pictures, Extent2D grid, uint32_t views, std::span<const ImageCamera> given, bool metres, std::span<float> estimate) {
    const auto count = size_t(views) * grid.Width * grid.Height;
    const auto depth = estimate.first(count), confidence = estimate.subspan(count, count), cameras = estimate.subspan(2u * count);
    if (metres) {
        const double half_height = double(grid.Height) / std::hypot(double(grid.Width), double(grid.Height));
        std::vector<float> points(count * 4u);
        const auto fitted = MeasuredPoints(pictures, grid, !given.empty() && given[0].Fov.x > 0.f ? std::optional{half_height / std::tan(.5 * double(given[0].Fov.x))} : std::nullopt, points);
        if (!fitted) return false;
        for (size_t texel = 0u; texel < count; ++texel) {
            const float *point = &points[4u * texel];
            depth[texel] = point[3] > .5f ? -point[2] : 0.f;
            confidence[texel] = depth[texel] > 0.f ? point[3] : 0.f;
        }
        const auto fov = float(2.0 * std::atan(half_height / fitted->Focal));
        const ImageCamera camera{.Fov = {fov, FovAcross(fov, float(grid.Width) / float(grid.Height))}};
        std::memcpy(cameras.data(), &camera, sizeof camera);
        return true;
    }
    return Run([&] {
        std::vector<mx::array> inputs{ShownImage(pictures, grid)};
        if (!given.empty()) inputs.push_back(View(std::span{reinterpret_cast<const float *>(given.data()), views * size_t(SceneCameraFloats)}, {int(views), int(SceneCameraFloats)}));
        const auto arrays = FunctionOf("image2depth.mlx")(inputs);
        return Copied(arrays[0], depth) && Copied(Sureness(arrays.at(1)), confidence) && Copied(arrays.at(2), cameras);
    },
               CacheBytes, false);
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
        std::vector<float> drawn(size_t(Side) * Side * 3u);
        Copied(mx::astype(FunctionOf(std::string{node} + ".mlx")(inputs)[0], mx::float32), drawn);
        mx::clear_cache();
        std::vector<std::byte> bytes(drawn.size() / 3u * 4u, std::byte{255});
        for (size_t i = 0u; i < drawn.size(); ++i) bytes[i / 3u * 4u + i % 3u] = std::byte{ChannelByte(drawn[i], false)};
        return bytes;
    },
               MediumCacheBytes);
}

namespace {
// Pillow's bicubic resize of each line of `from` texels to the middle `count` of `to`, whose filter widens for a smaller result.
// The result has three channels and is transposed, so a second call resizes the other axis.
std::vector<uint8_t> Resized(std::span<const uint8_t> texels, int from, int to, int count, int channels) {
    const float scale = float(from) / float(to), reach = std::max(scale, 1.f);
    std::vector<int> first(count), taps(count);
    std::vector<float> weights;
    for (int at = 0; at < count; ++at) {
        const float center = (float((to - count) / 2 + at) + .5f) * scale;
        first[at] = std::max(int(center - 2.f * reach - .5f), 0);
        taps[at] = std::min(int(center + 2.f * reach + .5f), from) - first[at];
        const auto own = weights.size();
        for (int tap = first[at]; tap < first[at] + taps[at]; ++tap) {
            const float x = std::abs(float(tap) + .5f - center) / reach;
            weights.push_back(x < 1.f ? (1.5f * x - 2.5f) * x * x + 1.f : x < 2.f ? ((2.5f - .5f * x) * x - 4.f) * x + 2.f :
                                                                                    0.f);
        }
        const float sum = std::ranges::fold_left(std::span{weights}.subspan(own), 0.f, std::plus{});
        for (auto &weight : std::span{weights}.subspan(own)) weight /= sum;
    }
    const size_t lines = texels.size() / (size_t(from) * channels);
    std::vector<uint8_t> resized(size_t(count) * lines * 3u);
    constexpr size_t Block{64u};
    ParallelRanges(lines, uint32_t((lines + Block - 1u) / Block), [&](size_t begin, size_t end) {
        for (size_t line = begin; line < end; ++line) {
            const auto *weight = weights.data();
            for (int at = 0; at < count; ++at) {
                const auto *source = &texels[(line * from + first[at]) * channels];
                std::array<float, 3> values{};
                for (int tap = 0; tap < taps[at]; ++tap, ++weight, source += channels) {
                    for (size_t c = 0u; c < 3u; ++c) values[c] += *weight * float(source[c]);
                }
                for (size_t c = 0u; c < 3u; ++c) resized[(at * lines + line) * 3u + c] = uint8_t(std::clamp(values[c], 0.f, 255.f) + .5f);
            }
        }
    });
    return resized;
}
} // namespace

std::vector<ModelImage> MaterialMaps(std::string_view node, std::string_view prompt, std::span<const std::byte> picture, Extent2D extent, int32_t seed, bool tileable) {
    // From MeshEditorML's models/stable-materials/export.py
    constexpr int TextTokens{77}, PictureSide{224}, Steps{4}, NoiseSide{64}, NoiseChannels{18}, Side{512};
    constexpr std::array<uint32_t, 5> Components{3, 3, 1, 1, 1};
    const auto tokens = picture.empty() ? ClipTokens(node, prompt, TextTokens) : std::vector<int32_t>{};
    if (picture.empty() && tokens.empty()) return {};
    return Run([&] {
        std::vector<mx::array> inputs;
        if (picture.empty()) inputs.push_back(TokenRows(tokens, {1, TextTokens}, tokens.back())[0]);
        else {
            // The original resizes the shorter side, rows first and to 8 bits each time, then crops the middle.
            const int width = int(extent.Width), height = int(extent.Height), side = std::min(width, height);
            const auto columns = Resized({reinterpret_cast<const uint8_t *>(picture.data()), picture.size()}, width, int(int64_t(PictureSide) * width / side), PictureSide, 4);
            const auto resized = Resized(columns, height, int(int64_t(PictureSide) * height / side), PictureSide, 3);
            inputs.push_back(mx::array(resized.begin(), {1, PictureSide, PictureSide, 3}, mx::float32) / mx::array{255.f});
        }
        inputs.push_back(mx::random::normal({Steps, NoiseSide, NoiseSide, NoiseChannels}, mx::float32, mx::random::key(uint64_t(seed))));
        const float tile = tileable ? 1.f : 0.f;
        inputs.push_back(mx::array{&tile, {1}});
        const auto maps = Evaluated(FunctionOf(std::string{node} + ".mlx")(inputs));
        mx::clear_cache();
        std::vector<ModelImage> images;
        for (size_t i = 0u; i < Components.size(); ++i) {
            images.push_back({{uint32_t(Side), uint32_t(Side)}, Components[i], std::vector<float>(size_t(Side) * Side * Components[i])});
            Copied(maps.at(i), images.back().Texels);
        }
        std::ranges::transform(images[0].Texels, images[0].Texels.begin(), SrgbToLinear);
        return images;
    });
}

std::vector<float> TextMusic(std::string_view description, uint32_t seconds, int32_t seed) {
    // From MeshEditorML's models/ace-step-15/export.py
    constexpr int MusicTokens{192}, MusicFrames{25}, MusicChannels{64};
    const auto tokens = Tokens("text2music", description, "{seconds}", std::to_string(seconds));
    if (tokens.empty()) return {};
    return Run([&] {
        auto inputs = TokenRows(tokens, {1, MusicTokens}, PadToken);
        // Match the Python pipeline's noise. Its length selects the function's trace.
        inputs.push_back(mx::random::normal({1, int(seconds) * MusicFrames, MusicChannels}, mx::float32, mx::random::key(uint64_t(seed))));
        return Values(FunctionOf("text2music.mlx")(inputs)[0]);
    },
               CacheBytes, false);
}

std::vector<float> TextSound(std::string_view description, uint32_t seconds, int32_t seed) {
    // From MeshEditorML's models/stable-audio-3-small-sfx/native.py
    constexpr int SoundTokens{256}, SoundSteps{8}, SoundChannels{256}, SoundFrame{4096};
    // The model's tokenizer reads special token names as plain text.
    const auto tokens = Tokens("text2sfx", description, {}, {}, false);
    if (tokens.empty()) return {};
    return Run([&] {
        // Match the model's own program: each later step's noise comes from the key of seed + 1, split once per step.
        const mx::Shape shape{1, SoundChannels, (int(seconds * SoundRate) + SoundFrame - 1) / SoundFrame};
        std::vector<mx::array> noises{mx::random::normal(shape, mx::float16, 0.f, 1.f, mx::random::key(uint64_t(seed)))};
        auto key = mx::random::key(uint64_t(seed) + 1u);
        for (int step = 1; step < SoundSteps; ++step) {
            auto [next, drawn] = mx::random::split(key);
            noises.push_back(mx::random::normal(shape, mx::float16, 0.f, 1.f, drawn));
            key = next;
        }
        auto inputs = TokenRows(tokens, {1, SoundTokens}, int32_t{0});
        inputs.push_back(mx::concatenate(noises, 0));
        return Values(FunctionOf("text2sfx.mlx")(inputs)[0]);
    },
               CacheBytes, false);
}

std::vector<float> SeparateAudio(std::span<const float> stereo) {
    // From MeshEditorML's models/htdemucs/model.py
    constexpr size_t Segment{343'980}, Channels{2u * StemCount};
    const size_t frames = stereo.size() / 2u;
    if (frames == 0u) return {};
    // The model was trained on tracks normalized to zero mean and unit deviation of their mono mix.
    double sum{}, squares{};
    for (size_t i = 0u; i < frames; ++i) {
        const double mono = .5 * (double(stereo[2u * i]) + double(stereo[2u * i + 1u]));
        sum += mono;
        squares += mono * mono;
    }
    const float mean = float(sum / double(frames));
    const float deviation = float(std::sqrt(std::max(squares / double(frames) - double(mean) * double(mean), 0.))) + 1e-8f;

    std::vector<float> stems(Channels * frames), total(frames), segment(2u * Segment);
    for (size_t start = 0u; start < frames; start += Segment / 4u * 3u) {
        const size_t count = std::min(Segment, frames - start);
        std::ranges::fill(segment, 0.f);
        for (size_t i = 0u; i < 2u * count; ++i) segment[i % 2u * Segment + i / 2u] = (stereo[2u * start + i] - mean) / deviation;
        // One segment per task, so other nodes' models can run in between
        if (!Run([&] {
                // Output layout: stem, then channel, then sample
                const auto separate = Floats(FunctionOf("audio-separate.mlx")({View<float>(segment, {1, 2, int(Segment)})})[0], Channels * Segment);
                const float *values = separate.data<float>();
                for (size_t i = 0u; i < count; ++i) {
                    // Triangular window
                    const float weight = float(std::min(i + 1u, Segment - i)) / float(Segment / 2u);
                    total[start + i] += weight;
                    for (size_t channel = 0u; channel < Channels; ++channel) stems[(start + i) * Channels + channel] += weight * values[channel * Segment + i];
                }
                return true;
            },
                 LargeCacheBytes)) return {};
    }
    for (size_t i = 0u; i < stems.size(); ++i) stems[i] = stems[i] / total[i / Channels] * deviation + mean;
    return stems;
}
} // namespace ml
