#include "mesh/VertexFanBuild.h"
#include "Profile.h"
#include "gpu/MeshConnectivityJob.h"
#include "gpu/VertexFanBuildJob.h"
#include "mesh/MeshStore.h"
#include "mesh/PageFootprint.h"
#include "mesh/TiledJobBatch.h"
#include "state/Registry.h"

namespace {
using FanBatch = TiledJobBatch<VertexFanBuildJob, 3>;

void ReleaseFormerFans(MeshStore &meshes, const FanBatch &batch, std::span<const uint32_t> store_ids) {
    const profile::CpuScope scope{"VertexFanRelease"};
    const auto scratch = batch.ScratchSpan();
    std::vector<uvec2> released, zeroed;
    for (uint32_t k = 0u; k < batch.Jobs.size(); ++k) {
        const auto &job = batch.Jobs[k];
        const auto used = scratch[job.TileData + TileCount(job.VertexCount, TileElements)];
        if (used > job.HalfedgeCount) throw std::logic_error("Vertex fan counts exceed supplied incidence.");
        if (used < job.HalfedgeCount) released.emplace_back(job.FirstItem + used, job.HalfedgeCount - used);
        if (job.Fresh) continue;
        const bool created = meshes.CreatedInStep(store_ids[k]);
        // Consecutive vertices mostly hold consecutive runs, so join them here.
        const auto add = [](std::vector<uvec2> &runs, uvec2 run) {
            if (!runs.empty() && runs.back().x + runs.back().y == run.x) runs.back().y += run.y;
            else runs.push_back(run);
        };
        // Release only previously owned runs.
        for (uint32_t i = 0u; i < job.VertexCount; ++i) {
            const uvec2 former{scratch[job.Metadata + 4u * i + 2u], scratch[job.Metadata + 4u * i + 3u]};
            if (!former.y) continue;
            add(released, former);
            if (created) add(zeroed, former);
        }
    }
    std::ranges::sort(zeroed, {}, [](uvec2 run) { return run.x; });
    std::vector<Range> runs;
    for (const auto run : zeroed) AppendRange(runs, {run.x, run.y});
    for (const auto run : runs) std::ranges::fill(meshes.VertexFans().Items.GetMutable(run), uvec2{});
    std::ranges::sort(released, {}, [](uvec2 run) { return run.x; });
    meshes.VertexFans().Release(released);
}
} // namespace

void EncodeVertexFans(state::Registry &r, mtl::ComputeChain &chain, std::span<const MeshConnectivityJob> sources, std::span<const uint32_t> store_ids, std::span<const uint32_t> vertex_blocks, bool fresh) {
    const auto scratch_words = [&](const MeshConnectivityJob &source) {
        const uint64_t h = source.HalfedgeCount, v = source.VertexCount;
        return (fresh ? 1u : 4u) * v + (fresh ? 3u : 4u) * h + 16u * TileCount(h, TileElements) + 17u + TileCount(v, TileElements);
    };
    uint64_t total_words = 0u;
    for (const auto &source : sources) {
        if (source.VertexCount) total_words += scratch_words(source);
    }
    if (!total_words) return;
    if (total_words > UINT32_MAX) throw std::length_error("Vertex fan scratch exceeds its address space.");
    const auto batch = std::make_shared<FanBatch>(chain.Scratch, uint32_t(total_words));
    auto &meshes = r.Resources.get<MeshStore>();
    auto &fans = meshes.VertexFans();
    std::vector<Range> runs;
    std::vector<uint32_t> job_ids;
    batch->Begin();
    for (uint32_t s = 0u; s < sources.size(); ++s) {
        const auto &source = sources[s];
        if (!source.VertexCount) continue;
        job_ids.push_back(store_ids[s]);
        VertexFanBuildJob job{.Vertices = source.Vertices, .Halfedges = source.Halfedges, .Tables = source.Connectivity.Tables, .CornersSlot = source.Connectivity.CornersSlot, .RootsSlot = source.Connectivity.VertexCornersSlot, .ItemsSlot = fans.Items.Buffer.Slot, .FaceOwnersSlot = source.Connectivity.HalfedgeFacesSlot, .FaceCount = source.FaceCount, .VertexCount = source.VertexCount, .HalfedgeCount = source.HalfedgeCount, .Fresh = fresh ? 1u : 0u};
        if (job.Vertices.Storage.Slot == InvalidSlot) job.Vertices.Count = job.VertexCount;
        if (job.Halfedges.Storage.Slot == InvalidSlot) job.Halfedges.Count = job.HalfedgeCount;
        // Keep InvalidOffset above valid ranks after radix truncation, including power-of-two domains.
        job.VertexKeyPasses = std::max(1u, (std::bit_width(job.VertexCount) + 3u) / 4u);
        const uint64_t h = job.HalfedgeCount, v = job.VertexCount, blocks = TileCount(h, TileElements);
        if (fresh && (job.Vertices.Storage.Slot != InvalidSlot || job.Halfedges.Storage.Slot != InvalidSlot)) {
            throw std::invalid_argument("Fresh vertex fans require dense vertices and corners.");
        }
        job.Metadata = batch->AllocateScratch(uint32_t(scratch_words(source)));
        job.Keys = job.Metadata + uint32_t((fresh ? 1u : 4u) * v);
        job.Order = job.Keys + uint32_t((fresh ? 1u : 2u) * h);
        job.Temporary = job.Order + uint32_t(h);
        job.Histogram = job.Temporary + uint32_t(h);
        job.Totals = job.Histogram + uint32_t(16u * blocks);
        job.TileData = job.Totals + 16u;
        // Bound fan items by incidence because each corner belongs to at most one fan.
        if (h) {
            job.FirstItem = fans.Items.Allocate(uint32_t(h)).Offset;
            runs.push_back({job.FirstItem, uint32_t(h)});
        }
        batch->AddJob(job, {TileCount(std::max(v, h), TileElements), uint32_t(blocks), h ? 16u : 0u});
    }
    fans.Items.Buffer.CaptureWriteRanges(runs, sizeof(uvec2));
    PageFootprint roots;
    roots.Add(meshes.Arenas().VertexCorners.Buffer, vertex_blocks, BlockBytes<uvec2>);
    roots.CaptureWrites();
    std::vector<TiledPass> passes{{MeshPass::VertexFanInit, 0u}, {MeshPass::VertexFanKeys, 1u}, {MeshPass::VertexFanTileScan, 0u}, {MeshPass::VertexFanTilePrefix, PerJob}};
    // Preserve ascending corner handles within fans by sorting vertex ranks stably.
    const uint32_t key_passes = std::ranges::max(batch->Jobs, {}, &VertexFanBuildJob::VertexKeyPasses).VertexKeyPasses;
    for (uint32_t pass = 0u; pass < key_passes; ++pass) {
        passes.push_back({MeshPass::VertexFanHistogram, 1u, pass});
        passes.push_back({MeshPass::VertexFanPrefix, 2u, pass});
        passes.push_back({MeshPass::VertexFanScatter, 1u, pass});
    }
    passes.push_back({MeshPass::VertexFanEmit, 0u});
    batch->Encode(chain, GetMeshPipelines(r), VertexFanBuildPushConstants{}, passes);
    chain.AfterSubmit([&meshes, batch, job_ids = std::move(job_ids)] { ReleaseFormerFans(meshes, *batch, job_ids); });
}
