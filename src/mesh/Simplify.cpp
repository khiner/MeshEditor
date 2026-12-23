#include "mesh/Simplify.h"

#include "Profile.h"
#include "gpu/MeshTopologyPushConstants.h"
#include "gpu/Simplify.h"
#include "mesh/MeshPipelines.h"
#include "mesh/MeshStore.h"
#include "metal/Dispatch.h"
#include "state/Registry.h"

namespace {
// Exit remaining pass pairs immediately after an empty election.
constexpr uint32_t ElectionPairs{16u};

struct Simplification {
    state::Registry &R;
    mtl::ComputeChain &Chain;
    uint32_t Id;
    float Tolerance, Ratio;
    std::function<void(const MeshTopologyTask &, std::function<void()>)> Decimate;
    std::function<void(bool)> Done;
    GeometrySelection Live;
    SlotOffset At{};
    SimplifyJob Job{};
    uint32_t EdgeCapacity{};
    Range EdgeWords{};
    bool Reducing{};
    bool Changed{};
    uint32_t Triangles{}, Target{};
    uint32_t Pass{};
};
using Run = std::shared_ptr<Simplification>;

void Upload(Simplification &s) { s.Chain.Scratch.Buffer.Update(std::as_bytes(std::span{&s.Job, 1u}).first(offsetof(SimplifyJob, Threshold)), uint64_t(s.At.Offset) * sizeof(uint32_t)); }
uint32_t Written(const Simplification &s, size_t offset) { return s.Chain.Scratch.Get({s.At.Offset + uint32_t(offset / sizeof(uint32_t)), 1u})[0]; }

// Refresh block, reference and edge ranges after edits that can relocate them.
void Renew(Simplification &s) {
    using Domain = MeshStore::ElementDomain;
    const auto &meshes = s.R.Resources.get<const MeshStore>();
    s.Job.Vertices = BlocksOf(meshes, s.Id, Domain::Vertex);
    s.Job.Edges = BlocksOf(meshes, s.Id, Domain::Edge);
    s.Job.Faces = BlocksOf(meshes, s.Id, Domain::Face);
    s.Job.Connectivity = meshes.GetConnectivityRef(s.Id);
    s.Job.Layers = meshes.Layers(s.Id);
    // Only the first round locks edges, so later rounds keep its attribute list.
    if (!s.EdgeCapacity) {
        std::vector<CornerValuesRef> values;
        meshes.ForEachNamedAttribute(s.Id, [&](uint32_t attribute, const NamedAttribute &entry) {
            if (entry.Domain == AttributeDomain::Corner) values.push_back({meshes.AttributeRef(attribute), entry.Type});
        });
        s.Job.CornerValueCount = uint32_t(values.size());
        s.Job.CornerValues = s.Chain.Upload(BytesOf(values));
    }
    const auto edges = meshes.Arenas().EdgeHalfedges.HandleBound(meshes.Get(s.Id).EdgeData);
    if (edges <= s.EdgeCapacity) return;
    // Each round's new edges take handles above the bound, so reserve ahead of them. Every pass of a round writes an edge's words before reading them.
    s.EdgeCapacity = edges + edges / 2u;
    auto &scratch = s.Chain.Scratch;
    scratch.Release(s.EdgeWords);
    s.EdgeWords = scratch.Allocate(6u * s.EdgeCapacity);
    s.Job.Errors = s.EdgeWords.Offset;
    s.Job.Positions = s.Job.Errors + s.EdgeCapacity;
    s.Job.Reductions = s.Job.Positions + 3u * s.EdgeCapacity;
    s.Job.Winners = s.Job.Reductions + s.EdgeCapacity;
}

void Record(Simplification &s, MeshPass pass, uint32_t tiles, uint32_t parameter) {
    const SimplifyPass job{s.At, parameter};
    mtl::GatherPass(s.Chain, GetMeshPipelines(s.R)[pass], std::span{&job, 1u}, std::array{tiles}, JobTileThreads);
}

void Read(const Run &);

void Elect(const Run &s) {
    s->Chain.Lane(s->Id, [&] {
        const auto edges = s->Job.Edges.Count;
        for (uint32_t pair = 0u; pair < ElectionPairs; ++pair) {
            ++s->Pass;
            Record(*s, MeshPass::SimplifyBlock, edges, s->Pass);
            Record(*s, MeshPass::SimplifyElect, edges, s->Pass);
        }
        const uint32_t trim = SimplifySelectWinners | ((s->Pass & 1u) ? SimplifyLastParity : 0u);
        for (uint32_t level = 0u; level < 3u; ++level) {
            Record(*s, MeshPass::SimplifyHistogram, edges, trim | level);
            Record(*s, MeshPass::SimplifySelect, 1u, trim | level);
        }
        Record(*s, MeshPass::SimplifyTrim, edges, trim);
    });
    s->Chain.AfterSubmit([s] { Read(s); });
}

void Round(const Run &s, float max_cost, float floor, uint32_t budget) {
    Renew(*s);
    s->Job.MaxCost = max_cost;
    s->Job.Budget = budget;
    s->Job.Floor = floor;
    Upload(*s);
    s->Pass = 0u;
    s->Chain.Lane(s->Id, [&] {
        const auto edges = s->Job.Edges.Count;
        // Prefer the endpoint with lower quadric error and exclude other collapses touching the same faces.
        Record(*s, MeshPass::SimplifyCandidates, edges, 0u);
        // The crossing is the lowest floored cost whose cumulative reduction reaches the budget.
        for (uint32_t level = 0u; level < 3u; ++level) {
            Record(*s, MeshPass::SimplifyHistogram, edges, level);
            Record(*s, MeshPass::SimplifySelect, 1u, level);
        }
        Record(*s, MeshPass::SimplifyElect, edges, 0u);
    });
    Elect(s);
}

// Raise costs from `floor` until reaching the triangle target.
void Reduce(const Run &s, float floor) {
    s->Reducing = true;
    if (s->Triangles > s->Target) Round(s, std::numeric_limits<float>::infinity(), floor, s->Triangles - s->Target);
    else s->Done(s->Changed);
}

void Decimated(const Run &s, uint32_t reduced, float crossing) {
    const auto &meshes = s->R.Resources.get<const MeshStore>();
    const auto &vertices = meshes.Arenas().Vertices;
    const auto entries = vertices.Entries(meshes.Get(s->Id).Vertices);
    std::erase_if(s->Live.Vertices, [&](uint32_t v) { return !vertices.Contains(entries, ElementHandle{v}); });
    s->Triangles -= std::min(reduced, s->Triangles);
    if (!reduced) {
        if (s->Reducing) s->Done(s->Changed);
        else Reduce(s, 0.f);
        return;
    }
    s->Changed = true;
    if (s->Reducing) Reduce(s, crossing);
    else Round(s, s->Tolerance * s->Tolerance, 0.f, UINT32_MAX);
}

// Apply Decimate after convergence or end the phase if no candidates remain.
void Read(const Run &s) {
    const auto counts = s->Chain.Scratch.Get({s->Job.Counts, SimplifyCountWords});
    if (counts[SimplifyElected + (s->Pass & 1u)]) return Elect(s);
    if (!counts[0]) {
        if (s->Reducing) s->Done(s->Changed);
        else Reduce(s, 0.f);
        return;
    }
    const uint32_t reduced = counts[1] > s->Job.Budget ? Written(*s, offsetof(SimplifyJob, Reduced)) : counts[1];
    const float crossing = std::bit_cast<float>(Written(*s, offsetof(SimplifyJob, Crossing)));
    s->Decimate({.SourceId = s->Id, .Op = MeshTopologyOp::Decimate, .Simplify = s->At, .Selection = s->Live}, [s, reduced, crossing] { Decimated(s, reduced, crossing); });
}
} // namespace

bool RecordSimplify(state::Registry &r, mtl::ComputeChain &chain, uint32_t id, const GeometrySelection &selection, float tolerance, float ratio, uint32_t triangles, std::function<void(const MeshTopologyTask &, std::function<void()>)> decimate, std::function<void(bool)> done) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    if (!std::isfinite(tolerance) || !std::isfinite(ratio) || (tolerance <= 0.f && ratio >= 1.f && !triangles) || !Mesh{meshes, id}.FaceCount()) return false;
    const auto s = std::make_shared<Simplification>(Simplification{.R = r, .Chain = chain, .Id = id, .Tolerance = tolerance, .Ratio = ratio, .Decimate = std::move(decimate), .Done = std::move(done), .Live = {.Vertices = selection.Vertices}});
    const auto &record = meshes.Get(id);
    const auto vertices = meshes.Arenas().Vertices.HandleBound(record.Vertices);
    auto &scratch = chain.Scratch;
    const auto zeroed = [&](uint32_t words) {
        const auto range = scratch.Allocate(words);
        std::ranges::fill(scratch.GetMutable(range), 0u);
        return range;
    };
    s->At = {scratch.Buffer.Slot, zeroed(uint32_t(sizeof(SimplifyJob) / sizeof(uint32_t))).Offset};
    s->Job.Quadrics = scratch.Allocate(SimplifyQuadricWords * vertices).Offset;
    s->Job.Flags = scratch.Allocate(vertices).Offset;
    s->Job.Counts = zeroed(SimplifyCountWords).Offset;
    s->Job.Histogram = zeroed(SimplifyHistogramBins).Offset;
    const auto selected = zeroed((vertices + 31u) / 32u);
    auto bits = scratch.GetMutable(selected);
    for (const auto v : selection.Vertices) bits[v / 32u] |= 1u << (v % 32u);
    s->Job.Arenas = TopologyPushConstants(meshes).Source;
    s->Job.Selected = {scratch.Buffer.Slot, selected.Offset};
    Renew(*s);
    Upload(*s);
    chain.Lane(id, [&] {
        Record(*s, MeshPass::SimplifyVertexSetup, s->Job.Vertices.Count, 0u);
        Record(*s, MeshPass::SimplifyEdgeLocks, s->Job.Edges.Count, 0u);
        Record(*s, MeshPass::SimplifyFaceTriangles, s->Job.Faces.Count, 0u);
    });
    chain.AfterSubmit([s, triangles] {
        s->Triangles = s->Chain.Scratch.Get({s->Job.Counts + 2u, 1u})[0];
        s->Target = uint32_t(std::ceil(double(s->Triangles) * std::max(0.f, s->Ratio)));
        if (triangles) s->Target = std::min(s->Target, triangles);
        if (s->Tolerance > 0.f) Round(s, s->Tolerance * s->Tolerance, 0.f, UINT32_MAX);
        else Reduce(s, 0.f);
    });
    return true;
}

bool SimplifyGeometry(state::Registry &r, uint32_t id, const GeometrySelection &selection, float tolerance, float ratio, const std::function<void(const MeshTopologyTask &)> &run) {
    const profile::CpuScope scope{"Simplify"};
    mtl::ComputeChain chain{r.Resources.get<const MeshStore>().BufferContext()};
    bool changed = false;
    const auto decimate = [&run](const MeshTopologyTask &task, std::function<void()> next) {
        run(task);
        next();
    };
    if (!RecordSimplify(r, chain, id, selection, tolerance, ratio, 0u, decimate, [&changed](bool simplified) { changed = simplified; })) return false;
    chain.Drain();
    return changed;
}
