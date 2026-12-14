#include "render/MeshletBoundsRefit.h"
#include "Profile.h"
#include "SortUnique.h"
#include "gpu/MeshletBoundsJob.h"
#include "mesh/MeshPipelines.h"
#include "metal/Dispatch.h"
#include "render/ClusterLodRepair.h"
#include "render/ElementWorkOps.h"
#include "render/LodNodeEdit.h"
#include "render/MeshletSpatial.h"
#include "state/Registry.h"

void RefitCanonicalMeshletBounds(state::Registry &r, mtl::ComputeChain &chain, std::span<const MeshletBoundsRefitJob> jobs) {
    if (jobs.empty()) return;
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &render = meshes.Render();
    std::vector<MeshletBoundsJob> refits;
    refits.reserve(jobs.size());
    std::vector<Range> dense;
    std::vector<uint32_t> tiles, addresses;
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> refitted;
    for (const auto &job : jobs) {
        Range range{};
        if (!job.Storage) {
            // Canonical point meshlets are built as one dense run with no triangle LOD.
            range = render.Meshlets.Dense(job.Owner->MeshletData);
            if (!range.Count) continue;
            dense.push_back(range);
        } else {
            if (ElementWorkEmpty(*job.Storage, job.Meshlets)) continue;
            CheckElementWork(*job.Storage, job.Meshlets);
            const auto first = addresses.size();
            ForEachWorkElement(*job.Storage, job.Meshlets, [&](uint32_t address) { addresses.push_back(address); });
            range.Count = uint32_t(addresses.size() - first);
            if (job.Owner->SpatialRoot != InvalidOffset) {
                std::vector<uint32_t> handles;
                for (const auto address : std::span{addresses}.subspan(first)) {
                    const auto &cluster = render.Meshlets.Get({address, 1u})[0];
                    if (cluster.Topology == 0u && cluster.RefinedGroup == InvalidOffset) handles.push_back(render.Meshlets.Handle(ElementAddress::Stored(address)).Value);
                }
                if (!handles.empty()) refitted.emplace_back(job.Owner->StoreId, std::move(handles));
            }
        }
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
    if (refitted.empty()) return;
    chain.AfterSubmit([&r, refitted = std::move(refitted)] {
        const auto &meshes = r.Resources.get<MeshStore>();
        for (const auto &[store_id, ids] : refitted) {
            if (const auto *owner = meshes.TryGet(store_id); owner && owner->SpatialRoot != InvalidOffset) RefitMeshletSpatial(r, *owner, ids);
        }
    });
}

void StageDirtyPositionMeshlets(state::Registry &r, mtl::ComputeChain &chain, std::span<const state::Entity> entities) {
    const profile::CpuScope scope{"PositionCoarseInvalidate"};
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    std::vector<ClusterGroupSeeds> seeds;
    std::vector<std::vector<uint32_t>> moved;
    for (const auto entity : entities) {
        const auto &owner = EditRecordOf(r, entity);
        if (!meshes.HasDirtyPositions(owner)) continue;
        const bool coarse = meshes.ClusterGroupCount(owner) != 0u;
        auto &groups = seeds.emplace_back(ClusterGroupSeeds{.Entity = entity}).Groups;
        auto &owner_moved = moved.emplace_back();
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
                owner_moved.push_back(members.Local * RenderBlockSize + slot);
                if (const auto group = render.Meshlets.Get({block * RenderBlockSize + slot, 1u})[0].GroupIndex; group != InvalidOffset) groups.push_back(group);
            }
        }
        if (!coarse) {
            seeds.pop_back();
            moved.pop_back();
        }
    }
    auto touched = InvalidateClusterGroups(r, seeds);
    std::vector<LodNodeRefit> refits;
    for (uint32_t i = 0u; i < seeds.size(); ++i) {
        // Refit leaves for moved clusters and all stale group members.
        touched[i].insert(touched[i].end(), moved[i].begin(), moved[i].end());
        SortUnique(touched[i]);
        refits.push_back(EditLodNodes(r, EditRecordOf(r, seeds[i].Entity), {}, {}, touched[i]));
    }
    RecordLodNodeRefits(r, chain, refits);
}
