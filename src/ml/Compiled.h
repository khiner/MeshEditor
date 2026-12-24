#pragma once

#include "mlx/mlx.h"

#include <cstring>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

namespace ml {
namespace mx = mlx::core;

using Function = std::function<std::vector<mx::array>(const std::vector<mx::array> &)>;

// MLX's buffer cache adds to the app's memory, and most models gain little from it.
// Models whose steps free and reallocate gigabytes use more: with 1 GB the image model takes 2.0 s instead of 2.2 s.
constexpr size_t CacheBytes{256ull << 20u}, MediumCacheBytes{1ull << 30u}, LargeCacheBytes{2ull << 30u};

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
// `often` ends a GPU batch at 1 MB of arrays, which frees step inputs sooner: 0.5 to 2.7 GB less peak memory for up to 5% more time.
void OnModelThread(const std::function<void()> &task, size_t cache, bool often, ModelThread thread);
// Return the task's result, or an empty one if it throws.
auto Run(auto &&task, size_t cache = CacheBytes, bool often = true, ModelThread thread = ModelThread::Jobs) {
    decltype(task()) result{};
    OnModelThread([&] { result = task(); }, cache, often, thread);
    return result;
}

// Return an installed function by its name, such as `image2depth.mlx`. It is freed after IdleTime without use.
// Its results are bit-identical to the exported function's for 32-bit chains of element-wise operations, and differ by rounding, about 0.1% per pass, for 16-bit chains.
const Function &FunctionOf(std::string_view name);
void FreeFunction(const Function &);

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
inline std::vector<float> Values(const mx::array &array) {
    const auto values = Floats(mx::astype(array, mx::float32), array.size());
    return {values.data<float>(), values.data<float>() + values.size()};
}
// The values must outlive the array.
template<typename T> mx::array View(std::span<const T> values, mx::Shape shape) {
    return mx::array{const_cast<T *>(values.data()), std::move(shape), mx::TypeToDtype<T>(), [](void *) {}};
}
// The first of `tokens` that fit in `shape`, padded with `pad`, then a mask of their positions
template<typename T> std::vector<mx::array> TokenRows(std::span<const int32_t> tokens, const mx::Shape &shape, T pad) {
    std::vector<T> ids(size_t(shape.back()), pad), mask(ids.size(), T{0});
    for (size_t i = 0u; i < std::min(tokens.size(), ids.size()); ++i) ids[i] = T(tokens[i]), mask[i] = T{1};
    return {mx::array{ids.data(), shape}, mx::array{mask.data(), shape}};
}
// Rows, columns and three channels from 0 to 1, of a square byte image that must outlive it
mx::array ByteImage(std::span<const std::byte> image, uint32_t side);
} // namespace ml
