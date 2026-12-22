#include "ml/Models.h"

#include <Accelerate/Accelerate.h>

#include <atomic>
#include <cstdlib>

namespace ml {
namespace {
struct PedalStream final : EffectStream {
    // Frames before a block that its output depends on, from MeshEditorML's models/audio-distort/model.py
    static constexpr uint32_t History{510};

    bnns_graph_t Graph{};
    bnns_graph_context_t Context{};
    void *Workspace{};
    size_t WorkspaceSize{};
    std::array<float, History + PedalBlock> Audio{};
    std::array<float, 3> Pedal{}; // One for the chosen pedal, and zero for the others
    std::array<float, PedalBlock> Processed{};
    std::array<bnns_graph_argument_t, 3> Arguments{};
    std::atomic<uint32_t> Choice{};

    ~PedalStream() override {
        if (Context.data) BNNSGraphContextDestroy(Context);
        std::free(Workspace);
        std::free(Graph.data);
    }

    bool Open() {
        auto options = BNNSGraphCompileOptionsMakeDefault();
        BNNSGraphCompileOptionsSetTargetSingleThread(options, true);
        Graph = BNNSGraphCompileFromFile(FileOf("audio-distort", ".mlmodelc").c_str(), nullptr, options);
        BNNSGraphCompileOptionsDestroy(options);
        if (!Graph.data) return false;
        Context = BNNSGraphContextMake(Graph);
        if (!Context.data) return false;
        BNNSGraphContextSetArgumentType(Context, BNNSGraphArgumentTypePointer);
        WorkspaceSize = BNNSGraphContextGetWorkspaceSize(Context, nullptr);
        // The library requires a page-aligned workspace.
        Workspace = valloc(WorkspaceSize);
        if (!Workspace) return false;
        const auto bind = [&](const char *name, std::span<float> values) {
            const auto position = BNNSGraphGetArgumentPosition(Graph, nullptr, name);
            if (position >= Arguments.size()) return false;
            Arguments[position] = {.data_ptr = values.data(), .data_ptr_size = values.size_bytes()};
            return true;
        };
        return BNNSGraphGetArgumentCount(Graph, nullptr) == Arguments.size() && bind("audio", Audio) && bind("pedal", Pedal) && bind("processed", Processed);
    }
    void Set(uint32_t choice, float) override { Choice = choice; }
    bool Run(std::span<const float, PedalBlock> in, std::span<float, PedalBlock> out) override {
        std::shift_left(Audio.begin(), Audio.end(), PedalBlock);
        std::ranges::copy(in, Audio.end() - PedalBlock);
        for (uint32_t i = 0u; i < Pedal.size(); ++i) Pedal[i] = i == Choice ? 1.f : 0.f;
        if (BNNSGraphContextExecute(Context, nullptr, Arguments.size(), Arguments.data(), WorkspaceSize, static_cast<char *>(Workspace)) != 0) return false;
        std::ranges::copy(Processed, out.begin());
        return true;
    }
};
} // namespace

std::shared_ptr<EffectStream> MakePedalStream() {
    auto stream = std::make_shared<PedalStream>();
    return Installed("audio-distort") && stream->Open() ? stream : nullptr;
}
} // namespace ml
