#include "graph/ModelResults.h"

#include "action/Emit.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "action/Object.h"
#include "graph/AudioGraphs.h"
#include "graph/Cook.h"
#include "graph/Graph.h"
#include "graph/OpNodes.h"
#include "mesh/Mesh.h"
#include "mesh/MeshStore.h"
#include "mesh/Neighborhood.h"
#include "project/Assets.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"
#include "viewport/FrameState.h"

#include <format>
#include <ranges>

namespace graph {
namespace fs = std::filesystem;

fs::path ModelResultName(std::string_view node, std::string_view inputs, std::string_view extension) {
    const auto hash = store::HashBytes(std::as_bytes(std::span{inputs}));
    return ml::ResultsFolder() / std::format("{}.{}{}", store::Hex(hash), node, extension);
}

ModelResults::Request AnswerRequest(std::string node, std::string prompt, int32_t seed, std::vector<std::byte> picture, mtl::Extent2D size) {
    auto identity = std::format("{}\n{}", seed, prompt);
    if (!picture.empty()) identity += IdentityOf("\n", picture, std::format("\n{}x{}", size.Width, size.Height));
    return {ModelResultName(node, identity, ".txt"), [node, prompt = std::move(prompt), seed, picture = std::move(picture), size](const fs::path &file) {
        const auto answer = ml::Answer(node, prompt, seed, picture, size);
        return answer && WriteValues(file, *answer);
    }};
}

namespace {
// Playback and motion blur cook frames on the state of the last step, whose requests stay.
bool OffRecordedFrame(const state::Registry &r) {
    const auto &playback = r.get<const TimelinePlayback>(state::Document);
    return playback.Playing || r.get<const PlaybackFrame>(state::Document).Value != double(playback.CurrentFrame);
}
} // namespace

std::optional<fs::path> HeldModelResult(state::Registry &r, ResultHolder holder, ModelResults::Request request, std::string_view model) {
    DropModelRequest(r, holder);
    const auto name = request.Result.filename();
    if (auto held = HeldResultFile(r, holder); held.filename() == name) return held;
    const auto *results = r.valid(holder.Node) ? r.try_get<const HeldResults>(holder.Node) : nullptr;
    if (!ml::Installed(model) || (results && std::ranges::contains(results->Failed, std::pair<const uint32_t, std::string>{holder.Inner, name}))) return {};
    auto &pending = r.Resources.get<ModelResults>();
    if (OffRecordedFrame(r)) {
        pending.Missed = true;
        pending.Lost.insert(holder.Node);
    } else {
        request.Holder = holder;
        pending.Requests.push_back(std::move(request));
    }
    return fs::path{};
}
void DropModelRequest(state::Registry &r, ResultHolder holder) {
    if (!OffRecordedFrame(r)) std::erase_if(r.Resources.get<ModelResults>().Requests, [&](const auto &request) { return !request.Post && request.Holder == holder; });
}
fs::path HeldResultFile(const state::Registry &r, ResultHolder holder) {
    const auto *held = r.valid(holder.Node) ? r.try_get<const HeldResults>(holder.Node) : nullptr;
    const auto found = held ? held->Paths.find(holder.Inner) : decltype(held->Paths.end()){};
    return held && found != held->Paths.end() ? project::ResolveAsset(r, found->second) : fs::path{};
}

std::vector<float> PositionsOf(const Mesh &mesh) {
    const auto points = VertexPositions(mesh.GetStore(), mesh.GetStoreId(), HandleList(mesh.vertices()));
    const std::span floats{reinterpret_cast<const float *>(points.data()), points.size() * 3u}; // A vec3 is three packed floats.
    return {floats.begin(), floats.end()};
}
ml::FacedMesh FacedMeshOf(const Mesh &mesh, bool uvs) {
    const auto &connectivity = mesh.GetConnectivity();
    const auto &arenas = mesh.GetStore().Arenas();
    const auto corners = arenas.FaceCorners.Buffer.GetSpan<uint32_t>();
    const auto &uv_layer = mesh.GetStore().Get(mesh.GetStoreId()).CornerUvs[0];
    ml::FacedMesh faced{.Positions = PositionsOf(mesh)};
    for (const auto f : mesh.faces()) {
        const auto range = connectivity.FaceRange(*f);
        faced.Sizes.push_back(range.y - range.x);
        for (uint32_t h = range.x; h < range.y; ++h) {
            faced.Corners.push_back(mesh.VertexOrdinal(Mesh::VH{corners[connectivity.HalfedgeAddress(h).Value()]}));
            if (!uvs) continue;
            const auto uv = arenas.CornerUvs[0].Get(uv_layer, h);
            faced.Uvs.insert(faced.Uvs.end(), {uv.x, uv.y});
        }
    }
    return faced;
}

namespace {
std::optional<Mesh> FacedMeshObject(const state::Registry &r, state::Entity object) {
    const auto mesh = action::object::GraphMeshOf(r, object);
    const auto drawn = mesh != state::Null ? TryGetMesh(r, mesh) : std::nullopt;
    return drawn && drawn->FaceCount() > 0u ? drawn : std::nullopt;
}
} // namespace

bool CanPaint(const state::Registry &r, state::Entity object) { return FacedMeshObject(r, object) && ml::Installed("image2mesh"); }

bool TakesModelResult(const state::Registry &r, state::Entity node) {
    // The model of Distort runs on the audio thread.
    if (const auto *op = r.try_get<const Op>(node)) return TakesModelResult(op->Node);
    const auto kind = r.get<const GraphNode>(node).Kind;
    return KindSpecs[kind].Model && kind != KindOf<Distort>;
}
bool TakesModelResult(const state::Registry &r, ResultHolder holder) {
    if (!r.valid(holder.Node) || !r.all_of<GraphNode>(holder.Node)) return false;
    if (holder.Inner == 0u) return TakesModelResult(r, holder.Node);
    const auto *use = r.try_get<const SubgraphNode>(holder.Node);
    return use && UserSubgraph(use->SubgraphId) == state::Null;
}

ResultHolder HolderOf(const CookPlan &plan, uint32_t node) {
    const auto &record = plan.Nodes[node];
    if (!record.InBuiltinSubgraph) return record.Entity;
    for (auto parent = record.Parent; parent != NoNode; parent = plan.Nodes[parent].Parent) {
        if (!plan.Nodes[parent].InBuiltinSubgraph) return {plan.Nodes[parent].Entity, uint32_t(state::Integral(record.Entity))};
    }
    return {};
}

bool InvalidateMissingResults(state::Registry &r, bool opened) {
    auto &results = r.Resources.get<ModelResults>();
    results.Committed = true;
    if (r.get<const TimelinePlayback>(state::Document).Playing || !std::exchange(results.Missed, false)) return false;
    const auto misses = [&](const state::Registry &at, state::Entity node, ResultHolder holder) {
        if (!TakesModelResult(at, node)) return false;
        const auto *held = r.try_get<const HeldResults>(holder.Node);
        return opened || !held || results.Lost.contains(holder.Node) || (!held->Paths.contains(holder.Inner) && !held->Failed.contains(holder.Inner));
    };
    bool any = false;
    for (const auto [_, plan] : r.view<const CookPlan>().each()) {
        for (uint32_t n = 0u; n < plan.Nodes.size(); ++n) {
            const auto holder = HolderOf(plan, n);
            if (!plan.Demanded[n] || !misses(Authored(r, plan.Nodes[n]), plan.Nodes[n].Entity, holder)) continue;
            InvalidateNode(r, holder.Node);
            any = true;
        }
    }
    const auto audio = AudioGraphOf(r);
    if (audio == state::Null || !std::ranges::any_of(NodesOf(r, audio), [&](state::Entity node) { return misses(r, node, node); })) return any;
    InvalidateAudioGraph(r);
    return true;
}

bool ComputingModelResults(const state::Registry &r, state::Entity node) {
    const auto &results = r.Resources.get<const ModelResults>();
    const auto counts = [&](const auto &entry) { return node == state::Null || entry.Holder.Node == node; };
    return std::ranges::any_of(results.Jobs, counts) || std::ranges::any_of(results.Requests, [&](const auto &request) { return (results.Committed || request.Post) && counts(request); });
}

void PollModelResults(state::Registry &r, EventPass pass) {
    if constexpr (ml::ModelNodesBuilt) ml::ReleaseIdleModels();
    auto &results = r.Resources.get<ModelResults>();
    std::erase_if(results.Jobs, [&](auto &job) {
        const auto computed = job.Work.Poll();
        if (computed && !*computed) results.Failed.push_back(job.Result);
        return computed.has_value();
    });
    if (pass != EventPass::Frame) return;
    // An open gesture applies no posted step and may discard one, so post nothing until it ends.
    const bool posts = !r.Resources.get<const FrameState>().GestureOpen;
    std::erase_if(results.Requests, [&](ModelResults::Request &request) {
        const auto &[result, compute, holder, takes, post, failure] = request;
        if (takes ? !takes(r) : !TakesModelResult(r, holder)) return true;
        if (!post && !results.Committed) return false;
        std::error_code failed;
        if (std::ranges::contains(results.Failed, result)) {
            if (posts && post) action::Fail(r, failure);
            else if (posts) action::Post(action::nodes::FailModelResult{holder.Node, holder.Inner, result.filename().string()});
            return posts;
        }
        if (!fs::exists(result, failed)) {
            // Run one computation per holder, so a node whose inputs keep changing computes for its latest.
            if (std::ranges::any_of(results.Jobs, [&](const auto &job) { return job.Result == result || job.Holder == holder; })) return false;
            if (!compute) return true;
            results.Jobs.push_back({result, holder, {result.filename().string(), [result, compute = std::move(request.Compute)](std::monostate) {
                const auto writing = fs::path{result} += ".writing";
                std::error_code failed;
                fs::create_directories(result.parent_path(), failed);
                fs::remove_all(writing, failed);
                if (!compute(writing)) return false;
                fs::rename(writing, result, failed);
                return !failed;
            }}});
            return false;
        }
        if (!posts) return false;
        const auto bytes = File::Read(result);
        if (!bytes) return true;
        auto stored = r.Resources.get<project::Assets>().Store(result.filename().string(), *bytes);
        if (!stored) action::Fail(r, std::format("A model's result does not store: {}", stored.error()));
        else if (post) post(std::move(*stored));
        else action::Post(action::nodes::ApplyModelResult{holder.Node, holder.Inner, std::move(*stored)});
        return true;
    });
}
} // namespace graph
