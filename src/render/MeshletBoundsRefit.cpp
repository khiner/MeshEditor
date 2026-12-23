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
        Range range{};
        std::vector<uint32_t> meshlets;
        if (!job.Storage) {
            // Canonical point meshlets are built as one dense run with no triangle LOD.
            range = render.Meshlets.Dense(job.Owner->MeshletData);
            if (!range.Count) continue;
            dense.push_back(range);
            meshlets.assign_range(std::views::iota(0u, range.Count));
        } else {
            if (ElementWorkEmpty(*job.Storage, job.Meshlets)) continue;
            CheckElementWork(*job.Storage, job.Meshlets);
            ForEachWorkElement(*job.Storage, job.Meshlets, [&](uint32_t address) {
                addresses.push_back(address);
                meshlets.push_back(render.Meshlets.Handle(ElementAddress::Stored(address)).Value);
            });
            range.Count = uint32_t(meshlets.size());
        }
        changes.push_back({job.Owner->StoreId, std::move(meshlets)});
        refits.push_back({
            .MeshletAddresses = job.Meshlets,
            .Count = range.Count,
            .First = range.Offset,
            .VertexBase = job.Owner->MeshletVertices.Values.Offset,
            .LocalTriangleBase = job.Owner->MeshletLocalTriangles.Values.Offset,
            .PointData = meshes.PointBinding(*job.Owner),
            .VertexTable = meshes.Arenas().Vertices.TableRef(job.Owner->Vertices),
            .CornerTable = meshes.Arenas().FaceCorners.TableRef(job.Owner->FaceCorners),
            .MeshletSlot = render.Meshlets.Buffer.Slot,
            .MeshletVertexSlot = render.MeshletVertexCorners.Buffer.Slot,
            .LocalTrianglesSlot = render.MeshletLocalTriangles.Buffer.Slot,
            .CornerSlot = meshes.Arenas().FaceCorners.Buffer.Slot,
            .VertexSlot = meshes.Slots().Vertices,
        });
        tiles.push_back((range.Count + MeshletBoundsTile - 1u) / MeshletBoundsTile);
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
        const bool coarse = meshes.ClusterGroupCount(owner) != 0u;
        auto &groups = seeds.emplace_back(ClusterGroupSeeds{.Entity = entity}).Groups;
        const auto entries = render.Meshlets.Entries(owner.MeshletData);
        for (const auto block : entries) {
            if (block == InvalidOffset) continue;
            const auto &members = render.Meshlets.Blocks.Get({block, 1u})[0];
            const auto dirty = render.PositionDirty.Get({block, 1u})[0] & members.Live[0];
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
