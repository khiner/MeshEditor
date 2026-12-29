#pragma once

#include "metal/Extent2D.h"
#include "mlx/mlx.h"

#include <cstring>
#include <functional>
#include <numeric>
#include <span>
#include <string_view>
#include <vector>

namespace ml {
namespace mx = mlx::core;

using Function = std::function<std::vector<mx::array>(const std::vector<mx::array> &)>;

// MLX's buffer cache adds to the app's memory, and most models gain little from it.
// Models whose steps free and reallocate gigabytes use more: with 1 GB the image model takes 2.0 s instead of 2.2 s.
constexpr size_t SmallCacheBytes{64ull << 20u}, CacheBytes{256ull << 20u}, MediumCacheBytes{1ull << 30u}, LargeCacheBytes{2ull << 30u};

// The Live thread computes streams while the Jobs thread computes a result.
enum class ModelThread : uint8_t { Jobs,
                                   Live };
// The Jobs thread stops at its next operation while any exists. A stream has one until enough of its frames wait to play, and none once it falls behind.
struct JobPause {
    JobPause();
    ~JobPause();
    JobPause(const JobPause &) = delete;
};
// The thread's float32 matrix products are exact while one exists.
// MLX otherwise rounds them to about three digits on the neural accelerator, which takes as long for products of few rows.
struct ExactProducts {
    ExactProducts();
    ~ExactProducts();
    ExactProducts(const ExactProducts &) = delete;
};
// A task runs on the Jobs thread, or ended within the last second. MLX stops the Live thread while a job's operation builds a GPU kernel.
bool JobRuns();
// One task at a time per model thread. The functions below are for the model threads only, and an array for the thread that made it.
// A GPU batch ends at `batch` megabytes of arrays, or for 0 at MLX's own limit. At 1 MB step inputs are freed sooner than at that limit: 0.5 to 2.7 GB less peak memory for up to 5% more time.
void OnModelThread(const std::function<void()> &task, size_t cache, int batch, ModelThread thread);
// Return the task's result, or an empty one if it throws.
auto Run(auto &&task, size_t cache = CacheBytes, int batch = 1, ModelThread thread = ModelThread::Jobs) {
    decltype(task()) result{};
    OnModelThread([&] { result = task(); }, cache, batch, thread);
    return result;
}

// Return an installed function by its name, such as `image2depth.mlx`. It is freed after IdleTime without use.
// Its results are bit-identical to the exported function's for 32-bit chains of element-wise operations, and differ by rounding, about 0.1% per pass, for 16-bit chains.
const Function &FunctionOf(std::string_view name);
// The function's one output, of evaluated inputs in row order, whose computation has started. It is held with the function for the last five different inputs.
mx::array Recalled(std::string_view name, const std::vector<mx::array> &inputs);
// An installed function that is freed after its use: its traces, and the mapping of its weights, whose pages return to the file cache
struct ScopedFunction {
    const Function &Call;
    explicit ScopedFunction(std::string_view name) : Call(FunctionOf(name)) {}
    ScopedFunction(const ScopedFunction &) = delete;
    ~ScopedFunction();
};

template<typename Arrays> Arrays Evaluated(Arrays arrays) {
    mx::eval(arrays);
    return arrays;
}
// Evaluated, in row order. Throw unless it holds `count` 32-bit floats.
mx::array Floats(const mx::array &array, size_t count);
inline bool Copied(const mx::array &array, std::span<float> out) {
    std::memcpy(out.data(), Floats(array, out.size()).data<float>(), out.size_bytes());
    return true;
}
template<typename T = float> std::vector<T> Values(const mx::array &array, mx::Dtype type = mx::TypeToDtype<T>()) {
    const auto values = Evaluated(mx::contiguous(mx::astype(array, type)));
    return {values.data<T>(), values.data<T>() + values.size()};
}
// The values must outlive the array.
template<typename T> mx::array View(std::span<const T> values, mx::Shape shape) {
    return mx::array{const_cast<T *>(values.data()), std::move(shape), mx::TypeToDtype<T>(), [](void *) {}};
}
// One row of `count` samples, with silence after the given ones, which must outlive it
inline mx::array Padded(std::span<const float> samples, size_t count) { return mx::pad(View(samples, {1, int(samples.size())}), {1}, {0}, {int(count - samples.size())}); }
// Normal numbers. The models' Python code draws the same ones for the seed.
inline mx::array Noise(const mx::Shape &shape, uint64_t seed, mx::Dtype type = mx::float32) { return mx::random::normal(shape, type, mx::random::key(seed)); }
// The first of `tokens` that fit in `shape`, padded with `pad`, then a mask of their positions
template<typename T> std::vector<mx::array> TokenRows(std::span<const int32_t> tokens, const mx::Shape &shape, T pad) {
    std::vector<T> ids(size_t(shape.back()), pad), mask(ids.size(), T{0});
    for (size_t i = 0u; i < std::min(tokens.size(), ids.size()); ++i) ids[i] = T(tokens[i]), mask[i] = T{1};
    return {mx::array{ids.data(), shape}, mx::array{mask.data(), shape}};
}
// Up to `count` samples from `start`
inline std::span<const float> Part(std::span<const float> samples, size_t start, size_t count) { return samples.subspan(start, std::min(count, samples.size() - start)); }
inline double Energy(std::span<const float> samples) {
    return std::transform_reduce(samples.begin(), samples.end(), 0., std::plus{}, [](float x) { return double(x) * double(x); });
}
// The mean square of each window. A shorter last one counts as if silence followed.
inline std::vector<double> Energies(std::span<const float> samples, size_t window) {
    std::vector<double> energies;
    for (size_t start = 0u; start < samples.size(); start += window) energies.push_back(Energy(Part(samples, start, window)) / double(window));
    return energies;
}
// Images, rows, columns and three sRGB-encoded channels from 0 to 1, of linear images that must outlive it, with four floats a texel
mx::array ShownImage(std::span<const float> texels, mtl::Extent2D grid);
// Rows, columns and three channels from 0 to 1, of a square byte image that must outlive it
mx::array ByteImage(std::span<const std::byte> image, uint32_t side);
} // namespace ml
