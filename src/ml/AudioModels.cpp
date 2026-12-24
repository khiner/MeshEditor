#include "ml/Models.h"

#include "File.h"

#include <Accelerate/Accelerate.h>

#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <format>
#include <numeric>
#include <random>
#include <ranges>

namespace ml {
namespace {
// A compiled Core ML model that runs on the calling thread
struct CpuNetwork {
    struct Argument {
        std::string Name;
        std::vector<float> Values;
    };
    std::vector<Argument> Arguments;
    std::vector<bnns_graph_argument_t> Bound;
    bnns_graph_t Graph{};
    bnns_graph_context_t Context{};
    void *Workspace{};
    size_t WorkspaceSize{};
    bool Mapped{};

    ~CpuNetwork() {
        if (Context.data) BNNSGraphContextDestroy(Context);
        std::free(Workspace);
        if (Mapped && Graph.data) munmap(Graph.data, Graph.size);
        else std::free(Graph.data);
    }

    // With `mapped`, the system can drop the weights' pages, so the audio thread must not run it.
    bool Open(const std::filesystem::path &file, bool mapped) {
        auto options = BNNSGraphCompileOptionsMakeDefault();
        BNNSGraphCompileOptionsSetTargetSingleThread(options, true);
        std::error_code failed;
        auto path = (std::filesystem::temp_directory_path(failed) / "network.XXXXXX").string();
        const int weights = mapped && !failed ? mkstemp(path.data()) : -1;
        if (weights >= 0) {
            unlink(path.c_str());
            BNNSGraphCompileOptionsSetOutputFD(options, weights);
        }
        Mapped = weights >= 0;
        Graph = BNNSGraphCompileFromFile(file.c_str(), nullptr, options);
        BNNSGraphCompileOptionsDestroy(options);
        if (Mapped) close(weights);
        if (!Graph.data) return false;
        Context = BNNSGraphContextMake(Graph);
        if (!Context.data) return false;
        BNNSGraphContextSetArgumentType(Context, BNNSGraphArgumentTypePointer);
        WorkspaceSize = BNNSGraphContextGetWorkspaceSize(Context, nullptr);
        // The library requires a page-aligned workspace.
        Workspace = valloc(WorkspaceSize);
        std::vector<const char *> names(BNNSGraphGetArgumentCount(Graph, nullptr));
        if (!Workspace || BNNSGraphGetArgumentNames(Graph, nullptr, names.size(), names.data()) != 0) return false;
        for (const auto *name : names) {
            BNNSTensor tensor{};
            if (BNNSGraphContextGetTensor(Context, nullptr, name, true, &tensor) != 0) return false;
            auto &values = Arguments.emplace_back(name, std::vector<float>(std::accumulate(tensor.shape, tensor.shape + tensor.rank, size_t{1}, std::multiplies{}))).Values;
            Bound.push_back({.data_ptr = values.data(), .data_ptr_size = values.size() * sizeof(float)});
        }
        return true;
    }
    std::span<float> ValuesOf(std::string_view name, size_t size) {
        const auto found = std::ranges::find(Arguments, name, &Argument::Name);
        return found != Arguments.end() && found->Values.size() == size ? std::span{found->Values} : std::span<float>{};
    }
    bool Run() { return BNNSGraphContextExecute(Context, nullptr, Bound.size(), Bound.data(), WorkspaceSize, static_cast<char *>(Workspace)) == 0; }
};

struct PedalStream final : EffectStream {
    // Frames before a block that its output depends on, from MeshEditorML's models/audio-distort/native.py
    static constexpr uint32_t History{510};

    CpuNetwork Network;
    std::span<float> Audio, Processed;
    std::span<float> Pedal; // One for the chosen pedal, and zero for the others
    std::atomic<uint32_t> Choice{};

    bool Open() {
        if (!Network.Open(FileOf("audio-distort", ".mlmodelc"), false)) return false;
        Audio = Network.ValuesOf("audio", History + PedalBlock);
        Pedal = Network.ValuesOf("pedal", 3u);
        Processed = Network.ValuesOf("processed", PedalBlock);
        return Network.Arguments.size() == 3u && !Audio.empty() && !Pedal.empty() && !Processed.empty();
    }
    void Set(uint32_t choice, float) override { Choice = choice; }
    bool Run(std::span<const float, PedalBlock> in, std::span<float, PedalBlock> out) override {
        std::shift_left(Audio.begin(), Audio.end(), PedalBlock);
        std::ranges::copy(in, Audio.end() - PedalBlock);
        for (uint32_t i = 0u; i < Pedal.size(); ++i) Pedal[i] = i == Choice ? 1.f : 0.f;
        if (!Network.Run()) return false;
        std::ranges::copy(Processed, out.begin());
        return true;
    }
};

// A timbre's network from MeshEditorML's models/rave
struct RaveStream final : TimbreStream {
    const Timbre Model;
    CpuNetwork Network;
    std::vector<std::pair<size_t, size_t>> States; // Arguments of each state and of its next value
    std::vector<std::byte> Settled; // Every state after silence, in States' order
    std::span<float> Audio, Processed;
    std::minstd_rand Random;
    std::normal_distribution<float> Normal;
    std::uniform_real_distribution<float> Uniform;
    std::atomic<float> Mix{1.f}, Variation{1.f};
    float LastMix{1.f};

    // With every core busy, a block of 2,048 takes up to 10 ms on a WorkerStream's thread, and one of 512 up to 2.
    explicit RaveStream(const Timbre &model) : TimbreStream{{.Rate = model.Rate, .Hop = model.Block, .Inputs = 1u, .Outputs = 1u, .Ahead = model.Rate / (model.Block > 512u ? 50u : 200u)}}, Model{model} {}

    std::filesystem::path File(std::string_view extension) const { return FileOf("audio-transfer", std::format(".{}{}", Model.Name, extension)); }
    bool Open() {
        if (Network.Graph.data || !Network.Open(File(".mlmodelc"), true)) return false;
        Audio = Network.ValuesOf("audio", Model.Block);
        Processed = Network.ValuesOf("processed", Model.Block);
        if (Audio.empty() || Processed.empty()) return false;
        LastMix = Mix;
        auto &arguments = Network.Arguments;
        size_t size{0u};
        for (size_t i = 0u; i < arguments.size(); ++i) {
            const auto next = std::ranges::find(arguments, "new_" + arguments[i].Name, &CpuNetwork::Argument::Name);
            if (next == arguments.end()) continue;
            States.emplace_back(i, next - arguments.begin());
            size += std::span{arguments[i].Values}.size_bytes();
        }
        // MeshEditorML's models/rave/export.py writes the states in the order of their names.
        std::ranges::sort(States, {}, [&](const auto &state) { return std::string_view{arguments[state.first].Name}; });
        Settled = ::File::Read(File(".state")).value_or({});
        if (Settled.size() != size) return false;
        Settle();
        return true;
    }
    void Settle() {
        auto rest = std::span{Settled};
        for (const auto &[state, next] : States) {
            const auto &bound = Network.Bound[state];
            std::ranges::copy(rest.first(bound.data_ptr_size), static_cast<std::byte *>(bound.data_ptr));
            rest = rest.subspan(bound.data_ptr_size);
        }
    }
    bool Process() {
        const float variation = Variation;
        for (auto &[name, values] : Network.Arguments) {
            if (name.starts_with("normal")) std::ranges::generate(values, [&] { return variation * Normal(Random); });
            else if (name.starts_with("uniform")) std::ranges::generate(values, [&] { return Uniform(Random); });
        }
        if (!Network.Run()) return false;
        for (const auto &[state, next] : States) std::swap(Network.Bound[state], Network.Bound[next]);
        // Loud noise overflows some networks and leaves NaN in their state. Play silence and start again from the settled state.
        if (!std::ranges::all_of(Processed, [](float frame) { return std::isfinite(frame); })) {
            std::ranges::fill(Processed, 0.f);
            Settle();
        }
        return true;
    }
    void Set(TimbreSettings settings) override {
        Mix = std::clamp(settings.Mix, 0.f, 1.f);
        Variation = settings.Variation;
    }
    bool Run(std::span<const float> in, std::span<float> out) override {
        if (Audio.empty() && !Open()) return false;
        std::ranges::copy(in, Audio.begin());
        if (!Process()) return false;
        const float from = std::exchange(LastMix, Mix.load());
        for (uint32_t i = 0u; i < Model.Block; ++i) out[i] = std::lerp(in[i], Processed[i], std::lerp(from, LastMix, float(i + 1u) / float(Model.Block)));
        return true;
    }
};
} // namespace

std::shared_ptr<EffectStream> MakePedalStream() {
    auto stream = std::make_shared<PedalStream>();
    return Installed("audio-distort") && stream->Open() ? stream : nullptr;
}
std::shared_ptr<TimbreStream> MakeTimbreStream(const Timbre &timbre) {
    auto stream = std::make_shared<RaveStream>(timbre);
    std::error_code failed;
    return std::filesystem::exists(stream->File(".mlmodelc"), failed) && std::filesystem::exists(stream->File(".state"), failed) ? stream : nullptr;
}
} // namespace ml
