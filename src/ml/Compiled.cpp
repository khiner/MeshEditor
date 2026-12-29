#include "ml/Compiled.h"
#include "ml/Models.h"
#include "mlx/config.h"
#include "mlx/primitives.h"
#include "project/store/Hash.h"

#include <simdjson.h>

#include <cxxabi.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <format>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <thread>
#include <unordered_set>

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
    if (mapped == MAP_FAILED) throw std::runtime_error{std::format("{} cannot be mapped", file.string())};
    // MLX wraps page-aligned memory without copying it.
    const mx::array whole{mapped, {int(length / page), int(page)}, mx::uint8, [length](void *at) { munmap(at, length); }};

    // File layout: the header's length as 8 little-endian bytes, the header as JSON, then the tensors' bytes.
    uint64_t header{};
    std::memcpy(&header, mapped, sizeof header);
    const auto invalid = [&] { return std::runtime_error{std::format("{} is invalid", file.string())}; };
    if (size < sizeof header || header > size - sizeof header) throw invalid();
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
        if (last > size || last - first != tensor.nbytes() || first % tensor.itemsize() != 0u) throw invalid();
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
// MLX evaluates a primitive only on its stream's thread, and gives an imported one the process's first stream.
std::vector<mx::array> OnThisThread(std::vector<mx::array> outputs) {
    std::unordered_set<std::uintptr_t> seen;
    for (auto rest = outputs; !rest.empty();) {
        const auto array = std::move(rest.back());
        rest.pop_back();
        if (!array.has_primitive() || !seen.insert(array.id()).second) continue;
        auto &stream = const_cast<mx::Stream &>(array.primitive().stream());
        stream = mx::default_stream(stream.device);
        rest.append_range(array.inputs());
    }
    return outputs;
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
                trace = traces->emplace(name, mx::compile(Function{[read = mx::import_function(file.string()), weights](const std::vector<mx::array> &given) { return OnThisThread(read(given, *weights)); }})).first;
            }
            return trace->second(inputs);
        }
        throw std::runtime_error{std::format("{} has no trace for the shapes {}", folder.filename().string(), Signature(inputs, false))};
    };
}

using Clock = std::chrono::steady_clock;
struct Imported {
    ::ml::Function Function;
    Clock::time_point Used;
    // By the shapes and hashes of recent inputs, latest first
    std::vector<std::pair<std::string, mx::array>> Results;
};
// Each model thread's own, and never destroyed.
// Keyed by canonical path, so names that resolve to one file or folder share its function and weights.
thread_local auto &Functions = *new std::map<fs::path, Imported>;
Imported &ImportedOf(std::string_view name) {
    std::error_code failed;
    const auto path = fs::canonical(ModelsFolder() / name, failed);
    if (failed) throw std::runtime_error{std::format("{} is not installed", name)};
    auto found = Functions.find(path);
    if (found == Functions.end()) found = Functions.emplace(path, Imported{FolderFunction(path), {}, {}}).first;
    found->second.Used = Clock::now();
    return found->second;
}

// The model threads share MLX's cache, whose limit is the larger of the running tasks'.
struct CacheLimit {
    static inline std::mutex Lock;
    static inline std::array<size_t, 2> Running{};
    size_t &Own;

    CacheLimit(ModelThread thread, size_t bytes) : Own{Running[size_t(thread)]} {
        const std::scoped_lock lock{Lock};
        Own = bytes;
        // MLX neither reuses nor trims a cache whose size equals its limit, so the limit is a size that whole pages cannot reach.
        mx::set_cache_limit(std::ranges::max(Running) + 1u);
    }
    ~CacheLimit() {
        const std::scoped_lock lock{Lock};
        Own = 0u;
    }
};

thread_local ModelThread Thread{ModelThread::Jobs};
thread_local int BatchMegabytes{0};
thread_local bool Exact{false};
std::atomic<int> Pauses{0};
std::atomic<Clock::time_point> Paused{}, JobEnds{};

// MLX stops a thread after each operation while more than ten GPU batches of the process wait.
// A job keeps that many waiting, which slowed a live frame tenfold, so a job stops at its next operation during a pause.
// MLX calls this for a batch's operation limit after each operation, without holding a lock.
int MlxSetting(const char *name, int given) {
    const std::string_view setting{name};
    if (Exact && setting == "MLX_ENABLE_TF32") return 0;
    if (setting == "MLX_MAX_OPS_PER_BUFFER" && Thread == ModelThread::Jobs) {
        for (int pauses = Pauses.load(); pauses > 0; pauses = Pauses.load()) Pauses.wait(pauses);
    }
    return setting == "MLX_MAX_MB_PER_BUFFER" && BatchMegabytes ? BatchMegabytes : given;
}

struct JobRun {
    JobRun() {
        const auto now = Clock::now();
        // A stream that plays is read within 50 ms, and then pauses the job until it has the frames to play through a kernel's build.
        const bool plays = !JobRuns() && now - Paused.load() < std::chrono::milliseconds{200};
        JobEnds.store(Clock::time_point::max());
        if (plays) std::this_thread::sleep_for(std::chrono::milliseconds{50});
    }
    ~JobRun() { JobEnds.store(Clock::now() + std::chrono::seconds{1}); }
};

// The text of the exception that a `catch (...)` handles, or its type if that is not a standard one.
// A library's exception does not match `std::exception` in a handler: the linker gives the handler the type information of the files built without RTTI, which is their own.
std::string CaughtText() {
    const auto *type = abi::__cxa_current_exception_type();
    const std::string_view name{type ? type->name() : "an exception of another language"};
    if (!name.starts_with("St") && !name.starts_with("NSt")) return std::string{name};
    void *caught = abi::__cxa_current_primary_exception();
    std::string text{static_cast<const std::exception *>(caught)->what()};
    abi::__cxa_decrement_exception_refcount(caught);
    return text;
}

struct Worker {
    std::mutex Mutex;
    std::condition_variable Added;
    std::queue<std::packaged_task<void()>> Tasks;

    Worker() {
        // As large as the main thread's: MLX frees a function by recursion, which is deeper than a std::thread's stack of 512 KB for a network unrolled over a text's tokens.
        pthread_attr_t attributes;
        pthread_attr_init(&attributes);
        pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
        pthread_attr_setstacksize(&attributes, 8ull << 20u);
        pthread_t thread;
        pthread_create(&thread, &attributes, [](void *worker) -> void * { static_cast<Worker *>(worker)->Loop(); return nullptr; }, this);
        pthread_attr_destroy(&attributes);
    }
    void Loop() {
        std::unique_lock lock{Mutex};
        while (true) {
            if (Added.wait_for(lock, std::chrono::minutes{1}, [this] { return !Tasks.empty(); })) {
                auto task = std::move(Tasks.front());
                Tasks.pop();
                lock.unlock();
                task();
                lock.lock();
            } else if (std::erase_if(Functions, [](const auto &function) { return Clock::now() - function.second.Used > IdleTime; })) mx::clear_cache();
        }
    }
};
} // namespace

JobPause::JobPause() {
    Pauses.fetch_add(1);
    Paused.store(Clock::now());
}
JobPause::~JobPause() {
    if (Pauses.fetch_sub(1) == 1) Pauses.notify_all();
}
ExactProducts::ExactProducts() { Exact = true; }
ExactProducts::~ExactProducts() { Exact = false; }
bool JobRuns() { return Clock::now() < JobEnds.load(); }

const Function &FunctionOf(std::string_view name) { return ImportedOf(name).Function; }
mx::array Recalled(std::string_view name, const std::vector<mx::array> &inputs) {
    // The prompt and the four pictures that an image reads at most
    constexpr size_t Most{5};
    auto &[function, _, results] = ImportedOf(name);
    auto key = Signature(inputs, false);
    for (const auto &input : inputs) key += store::Hex(store::HashBytes({input.data<std::byte>(), input.nbytes()}));
    auto found = std::ranges::find(results, key, &std::pair<std::string, mx::array>::first);
    if (found == results.end()) {
        auto made = function(inputs)[0];
        mx::async_eval(made);
        if (results.size() == Most) results.pop_back();
        found = results.emplace(results.end(), std::move(key), std::move(made));
    }
    std::rotate(results.begin(), found, found + 1);
    return results.front().second;
}
ScopedFunction::~ScopedFunction() {
    std::erase_if(Functions, [&](const auto &entry) { return &entry.second.Function == &Call; });
    mx::clear_cache();
}

void OnModelThread(const std::function<void()> &task, size_t cache, int batch, ModelThread thread) {
    static auto &workers = [] -> auto & {
        mx::config::register_config_handler(MlxSetting);
        return *new std::array<Worker, 2>;
    }();
    auto &worker = workers[size_t(thread)];
    std::packaged_task<void()> run{[&] {
        const CacheLimit limit{thread, cache};
        Thread = thread;
        BatchMegabytes = batch;
        std::optional<JobRun> job;
        if (thread == ModelThread::Jobs) job.emplace();
        task();
    }};
    auto done = run.get_future();
    {
        const std::scoped_lock lock{worker.Mutex};
        worker.Tasks.push(std::move(run));
    }
    worker.Added.notify_one();
    try {
        done.get();
    } catch (const std::exception &error) {
        Failed("A model's run failed", error.what());
    } catch (...) {
        Failed("A model's run failed", CaughtText().c_str());
    }
}

mx::array Floats(const mx::array &array, size_t count) {
    auto values = Evaluated(mx::contiguous(array));
    if (values.dtype() != mx::float32 || values.size() != count) throw std::runtime_error{"an unexpected shape"};
    return values;
}

mx::array ShownImage(std::span<const float> texels, mtl::Extent2D grid) {
    const int height = int(grid.Height), width = int(grid.Width), views = int(texels.size() / (4u * size_t(width) * height));
    const auto linear = mx::clip(mx::slice(View(texels, {views, height, width, 4}), {0, 0, 0, 0}, {views, height, width, 3}), mx::array{0.f}, mx::array{1.f});
    return mx::where(linear <= mx::array{.0031308f}, linear * mx::array{12.92f}, mx::array{1.055f} * mx::power(linear, mx::array{1.f / 2.4f}) - mx::array{.055f});
}

mx::array ByteImage(std::span<const std::byte> image, uint32_t side) {
    const int width = int(side);
    const auto bytes = View(std::span{reinterpret_cast<const uint8_t *>(image.data()), image.size()}, {width, width, 4});
    return mx::astype(mx::slice(bytes, {0, 0, 0}, {width, width, 3}), mx::float32) / mx::array{255.f};
}
} // namespace ml
