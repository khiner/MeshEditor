#include "render/MeshletBoundsRefit.h"
#include "Profile.h"
#include "gpu/MeshletBoundsJob.h"
#include "mesh/MeshPipelines.h"
#include "metal/Dispatch.h"
#include "render/ClusterLodRepair.h"
#include "render/ElementWorkOps.h"
#include "render/LodNodeRefit.h"
#include "state/Registry.h"

void RefitCanonicalMeshletBounds(state::Registry &r, mtl::ComputeChain &chain, std::span<const MeshletBoundsRefitJob> jobs) {
    if (jobs.empty()) return;
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &render = meshes.Render();
    std::vector<MeshletBoundsJob> refits;
    refits.reserve(jobs.size());
    std::vector<Range> dense;
    std::vector<uint32_t> tiles, addresses;
    std::vector<LodNodeChange> changes;
    for (const auto &job : jobs) {
        const auto first_meshlet = render.Meshlets.Base(job.Owner->MeshletData);
        std::vector<uint32_t> meshlets;
        if (!job.Storage) {
            // Canonical point meshlets are built as one dense run with no triangle LOD.
            const auto range = render.Meshlets.Dense(job.Owner->MeshletData);
            if (!range.Count) continue;
            dense.push_back(range);
            meshlets.assign_range(std::views::iota(0u, range.Count));
        } else {
            if (ElementWorkEmpty(*job.Storage, job.Meshlets)) continue;
            CheckElementWork(*job.Storage, job.Meshlets);
            ForEachWorkElement(*job.Storage, job.Meshlets, [&](uint32_t meshlet) {
                addresses.push_back(first_meshlet + meshlet);
                meshlets.push_back(meshlet);
            });
        }
        const auto count = uint32_t(meshlets.size());
        changes.push_back({job.Owner->StoreId, std::move(meshlets)});
        refits.push_back({
            .Meshlets = job.Meshlets,
            .Count = count,
            .FirstMeshlet = first_meshlet,
            .VertexBase = job.Owner->MeshletVertices.Values.Offset,
            .LocalTriangleBase = job.Owner->MeshletLocalTriangles.Values.Offset,
            .PointData = meshes.PointBinding(*job.Owner),
            .Splats = meshes.Splats(job.Owner->StoreId).Shape,
            .FirstVertex = meshes.Arenas().Vertices.Base(job.Owner->Vertices),
            .FirstCorner = meshes.Arenas().FaceCorners.Base(job.Owner->FaceCorners),
            .MeshletSlot = render.Meshlets.Buffer.Slot,
            .MeshletVertexSlot = render.MeshletVertexCorners.Buffer.Slot,
            .LocalTrianglesSlot = render.MeshletLocalTriangles.Buffer.Slot,
            .CornerSlot = meshes.Arenas().FaceCorners.Buffer.Slot,
            .VertexSlot = meshes.Slots().Vertices,
        });
        tiles.push_back(TileCount(count, MeshletBoundsTile));
    }
    if (refits.empty()) return;
    render.Meshlets.Buffer.CaptureWriteRanges(dense, sizeof(MeshletRecord));
    render.Meshlets.Buffer.CaptureWriteElements(addresses, sizeof(MeshletRecord));
    mtl::GatherPass(chain, GetMeshPipelines(r)[MeshPass::MeshletBoundsRefit], std::span{refits}, tiles, MeshletBoundsTile);
    RefitLodNodes(r, chain, changes);
}

void StageDirtyPositionMeshlets(state::Registry &r, mtl::ComputeChain &chain, std::span<const state::Entity> entities) {
    const profile::CpuScope scope{"PositionCoarseInvalidate"};
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    std::vector<ClusterGroupSeeds> seeds;
    for (const auto entity : entities) {
        const auto &owner = EditRecordOf(r, entity);
        if (!meshes.HasDirtyPositions(owner)) continue;
        const bool coarse = owner.GroupData.Count != 0u;
        auto &groups = seeds.emplace_back(ClusterGroupSeeds{.Entity = entity}).Groups;
        const auto blocks = owner.MeshletData.Blocks.Values;
        const auto live = render.Meshlets.LiveWords(owner.MeshletData);
        for (uint32_t b = 0u; b < blocks.Count; ++b) {
            const auto block = blocks.Offset + b;
            const auto dirty = render.PositionDirty.Get({block, 1u})[0] & live[b];
            if (!dirty) continue;
            render.PositionDirty.GetMutable({block, 1u})[0] = 0u;
            if (!coarse) continue;
            for (auto bits = dirty; bits; bits &= bits - 1u) {
                const auto slot = uint32_t(std::countr_zero(bits));
                if (const auto group = render.Meshlets.Get({block * RenderBlockSize + slot, 1u})[0].GroupIndex; group != InvalidOffset) groups.push_back(group);
            }
        }
        if (!coarse) seeds.pop_back();
    }
    RefitLodNodes(r, chain, InvalidateClusterGroups(r, seeds));
}
