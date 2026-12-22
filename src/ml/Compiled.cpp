#include "ml/Compiled.h"
#include "ml/Models.h"
#include "mlx/config.h"

#include <simdjson.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <condition_variable>
#include <future>
#include <map>
#include <mutex>
#include <queue>
#include <thread>

// Build this file with RTTI, unlike the rest of the app: mlx::core::compile reads the type of the function passed to it, which fails for a function built without RTTI.
namespace ml {
namespace {
namespace fs = std::filesystem;

// The tensors of a safetensors file, read in place from a mapping of it, so they take no time to load and no memory beyond the file's cached pages.
// Each tensor must start on a multiple of its item size, as MeshEditorML's common/standalone/exported.py writes them.
mx::Kwargs MappedWeights(const fs::path &file) {
    const size_t page = size_t(getpagesize()), size = fs::file_size(file), length = (size + page - 1u) / page * page;
    const int descriptor = open(file.c_str(), O_RDONLY);
    // Shared: for a private mapping the kernel copies every page the GPU reads, into memory that no process's footprint counts.
    void *mapped = mmap(nullptr, length, PROT_READ, MAP_SHARED, descriptor, 0);
    close(descriptor);
    if (mapped == MAP_FAILED) throw std::runtime_error{"unmapped weights"};
    // MLX wraps page-aligned memory without copying it.
    const mx::array whole{mapped, {int(length / page), int(page)}, mx::uint8, [length](void *at) { munmap(at, length); }};

    // File layout: the header's length as 8 little-endian bytes, the header as JSON, then the tensors' bytes.
    uint64_t header{};
    std::memcpy(&header, mapped, sizeof header);
    if (size < sizeof header || header > size - sizeof header) throw std::runtime_error{"invalid weights"};
    const size_t data = sizeof header + header;
    static const std::map<std::string_view, mx::Dtype> Types{{"F16", mx::float16}, {"BF16", mx::bfloat16}, {"F32", mx::float32}, {"I32", mx::int32}, {"U32", mx::uint32}};
    simdjson::dom::parser parser;
    mx::Kwargs weights;
    for (const auto [name, entry] : simdjson::dom::object(parser.parse(whole.data<char>() + sizeof header, header))) {
        if (name == "__metadata__") continue;
        mx::Shape shape;
        for (const auto side : simdjson::dom::array(entry["shape"])) shape.push_back(mx::ShapeElem(int64_t(side)));
        mx::array tensor{std::move(shape), Types.at(std::string_view(entry["dtype"])), nullptr, {}};
        const size_t first = data + uint64_t(entry["data_offsets"].at(0)), last = data + uint64_t(entry["data_offsets"].at(1));
        if (last > size || last - first != tensor.nbytes() || first % tensor.itemsize() != 0u) throw std::runtime_error{"invalid weights"};
        const bool column = tensor.size() <= 1u || std::ranges::contains(tensor.shape(), mx::ShapeElem(tensor.size()));
        tensor.copy_shared_buffer(whole, tensor.strides(), {true, true, column}, tensor.size(), int64_t(first / tensor.itemsize()));
        tensor.set_status(mx::array::Status::available);
        weights.emplace(name, std::move(tensor));
    }
    return weights;
}

// The name of a trace's file, as MeshEditorML's common/standalone/exported.py writes it: from its inputs' shapes, or from their ranks for a trace of any shape.
std::string Signature(const std::vector<mx::array> &inputs, bool any_shape) {
    std::string name;
    for (const auto &input : inputs) {
        std::string sides;
        for (const auto side : input.shape()) sides += (sides.empty() ? "" : "x") + (any_shape ? "n" : std::to_string(side));
        name += (name.empty() ? "" : "_") + (sides.empty() ? "-" : sides);
    }
    return name;
}
// A folder holds `weights.safetensors` and one function file per trace, each imported at its first call. A trace of the inputs' shapes is used before one of any shape.
// Compiling a trace fuses each chain of element-wise operations into one kernel, up to a third faster.
// Each new input shape compiles again, and a shape's kernels take some seconds to build the first time on a machine.
Function FolderFunction(const fs::path &folder) {
    return [folder, weights = std::make_shared<const mx::Kwargs>(MappedWeights(folder / "weights.safetensors")), traces = std::make_shared<std::map<std::string, Function>>()](const std::vector<mx::array> &inputs) {
        for (const bool any_shape : {false, true}) {
            const auto name = Signature(inputs, any_shape);
            auto trace = traces->find(name);
            if (trace == traces->end()) {
                const auto file = folder / (name + ".mlxfn");
                if (!fs::exists(file)) continue;
                trace = traces->emplace(name, mx::compile(Function{[read = mx::import_function(file.string()), weights](const std::vector<mx::array> &given) { return read(given, *weights); }})).first;
            }
            return trace->second(inputs);
        }
        throw std::runtime_error{"untraced shapes"};
    };
}

using Clock = std::chrono::steady_clock;
struct Imported {
    ::ml::Function Function;
    Clock::time_point Used;
};
// Used by the model thread only, and never destroyed.
// Keyed by canonical path, so names that resolve to one file or folder share its function and weights.
auto &Functions = *new std::map<fs::path, Imported>;

// MLX evaluates an imported function only on the first thread of the process to use its GPU, so one thread runs every call.
struct Worker {
    std::mutex Mutex;
    std::condition_variable Added;
    std::queue<std::packaged_task<void()>> Tasks;

    Worker() { std::thread{&Worker::Loop, this}.detach(); }
    void Loop() {
        std::unique_lock lock{Mutex};
        while (true) {
            if (Added.wait_for(lock, std::chrono::minutes{1}, [this] { return !Tasks.empty(); })) {
                Tasks.front()();
                Tasks.pop();
            } else if (std::erase_if(Functions, [](const auto &function) { return Clock::now() - function.second.Used > IdleTime; })) mx::clear_cache();
        }
    }
};
} // namespace

const Function &FunctionOf(std::string_view name) {
    std::error_code failed;
    const auto path = fs::canonical(ModelsFolder() / name, failed);
    if (failed) throw std::runtime_error{"not installed"};
    auto found = Functions.find(path);
    if (found == Functions.end()) found = Functions.emplace(path, Imported{FolderFunction(path), {}}).first;
    found->second.Used = Clock::now();
    return found->second.Function;
}
void FreeFunction(const Function &function) {
    std::erase_if(Functions, [&](const auto &entry) { return &entry.second.Function == &function; });
    mx::clear_cache();
}

void OnModelThread(const std::function<void()> &task, size_t cache, bool often) {
    static auto &worker = *new Worker;
    std::packaged_task<void()> run{[&] {
        // MLX neither reuses nor trims its cache while the cache's size equals the limit, so the limit is a size that whole pages cannot add up to.
        mx::set_cache_limit(cache + 1u);
        const auto batches = mx::config::scoped_update(often ? mx::config::ConfigDict{{"MLX_MAX_MB_PER_BUFFER", 1}} : mx::config::ConfigDict{});
        task();
    }};
    const auto done = run.get_future();
    {
        const std::scoped_lock lock{worker.Mutex};
        worker.Tasks.push(std::move(run));
    }
    worker.Added.notify_one();
    done.wait();
}

mx::array Floats(const mx::array &array, size_t count) {
    auto values = Evaluated(mx::contiguous(array));
    if (values.dtype() != mx::float32 || values.size() != count) throw std::runtime_error{"an unexpected shape"};
    return values;
}

mx::array ByteImage(std::span<const std::byte> image, uint32_t side) {
    const int width = int(side);
    const auto bytes = View(std::span{reinterpret_cast<const uint8_t *>(image.data()), image.size()}, {width, width, 4});
    return mx::astype(mx::slice(bytes, {0, 0, 0}, {width, width, 3}), mx::float32) / mx::array{255.f};
}
} // namespace ml
