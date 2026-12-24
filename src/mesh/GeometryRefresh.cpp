#include "mesh/GeometryRefresh.h"
#include "Parallel.h"
#include "Profile.h"
#include "gpu/PolygonTriangulation.h"
#include "gpu/RetessellateFacesJob.h"
#include "mesh/ElementWorkSort.h"
#include "mesh/MeshPipelines.h"
#include "mesh/MeshStore.h"
#include "mesh/NormalDeriveGpu.h"
#include "mesh/PageFootprint.h"
#include "metal/Dispatch.h"
#include "render/ElementWorkOps.h"
#include "state/Registry.h"

using Domain = MeshStore::ElementDomain;

namespace {
RetessellateFacesJob RecordJob(const MeshStore &meshes, uint32_t id) {
    const auto &a = meshes.Arenas();
    return {
        .Bases = meshes.GetElementBases(id),
        .VertexSlot = meshes.Slots().Vertices,
        .CornerSlot = a.FaceCorners.Buffer.Slot,
        .FaceRangesSlot = a.FaceRanges.Buffer.Slot,
        .FaceTrianglesSlot = a.FaceTriangles.Buffer.Slot,
        .TriangleSlot = a.Triangles.Buffer.Slot,
    };
}

void AppendRun(std::vector<Range> &ranges, Range run) {
    if (!ranges.empty() && ranges.back().Offset + ranges.back().Count == run.Offset) ranges.back().Count += run.Count;
    else ranges.push_back(run);
}

// Faces to retessellate with the storage they write.
struct FaceList {
    std::vector<uvec2> Faces; // Handle and first corner in polygon scratch
    std::vector<Range> Triangles, Tangents; // Triangle addresses and corner handles, coalesced
    uint64_t Corners{}, TriangleBlocks{};

    void Append(const FaceList &next) {
        const auto first = Faces.size();
        Faces.append_range(next.Faces);
        for (auto &face : std::span{Faces}.subspan(first)) face.y += uint32_t(Corners);
        for (const auto run : next.Triangles) AppendRun(Triangles, run);
        for (const auto run : next.Tangents) AppendRun(Tangents, run);
        Corners += next.Corners;
        TriangleBlocks += next.TriangleBlocks;
    }
};

void RecordJobs(state::Registry &r, mtl::ComputeChain &chain, std::span<const RetessellateFacesJob> jobs) {
    mtl::GatherPass(chain, GetMeshPipelines(r)[MeshPass::RetessellateFaces], jobs, &RetessellateFacesJob::Count);
}
} // namespace

std::vector<ElementWork> EncodeRetessellation(state::Registry &r, mtl::ComputeChain &chain, std::span<const MeshRetessellation> inputs) {
    const auto &meshes = r.Resources.get<MeshStore>();
    const auto &a = meshes.Arenas();
    struct Job {
        uint32_t Index;
        RetessellateFacesJob Gpu;
        FaceList List;
    };
    std::vector<Job> jobs;
    uint64_t words = 0u;
    for (uint32_t i = 0u; i < inputs.size(); ++i) {
        const auto &input = inputs[i];
        const auto &record = meshes.Get(input.StoreId);
        const auto tangents = meshes.FindTangents(input.StoreId);
        const bool has_tangents = tangents != InvalidOffset;
        Job job{.Index = i, .Gpu = RecordJob(meshes, input.StoreId)};
        const auto loops = meshes.GetHandleValues(input.StoreId, Domain::Face, a.FaceRanges);
        const auto firsts = meshes.GetHandleValues(input.StoreId, Domain::Face, a.FaceTriangles);
        const auto first_triangle = a.Triangles.Base(record.TriangleData);
        job.Gpu.ChangedVertices = input.ChangedVertices;
        if (has_tangents) job.Gpu.Tangents = meshes.AttributeRef(tangents);
        auto &list = job.List;
        const auto add = [&](FaceList &to, uint32_t face) {
            const auto loop = loops[face];
            const uint32_t n = loop.y - loop.x;
            if (n <= 3u && !has_tangents) return;
            if (has_tangents) AppendRun(to.Tangents, {loop.x, n});
            to.Faces.emplace_back(face, uint32_t(to.Corners));
            const uint32_t first = firsts[face];
            if (n > 3u) AppendRun(to.Triangles, {first_triangle + first, n - 2u});
            // Polygons beyond PolygonThreadCorners corners triangulate in scratch.
            if (n > PolygonThreadCorners) to.Corners += n;
            to.TriangleBlocks += (uint64_t(first % MeshElementBlockSize) + n - 2u + MeshElementBlockSize - 1u) / MeshElementBlockSize;
        };
        if (input.Work) ForEachWorkElement(*input.Work, input.Faces, [&](uint32_t face) { add(list, face); });
        else {
            // List block runs concurrently and join them in handle order.
            constexpr uint32_t RunWords = 64u * MeshElementBlockWords;
            const auto live = a.FaceTriangles.LiveWords(record.FaceData);
            std::vector<FaceList> runs(TileCount(uint32_t(live.size()), RunWords));
            ParallelFor(uint32_t(runs.size()), [&](uint32_t i) {
                const auto first = i * RunWords, end = std::min(first + RunWords, uint32_t(live.size()));
                runs[i].Faces.reserve((end - first) * 32u);
                for (auto w = first; w < end; ++w) {
                    for (auto bits = live[w]; bits; bits &= bits - 1u) add(runs[i], w * 32u + uint32_t(std::countr_zero(bits)));
                }
            });
            list.Faces.reserve(record.FaceData.Count);
            for (const auto &run : runs) list.Append(run);
        }
        if (list.Corners > UINT32_MAX / (2u * PolygonTriangulationWords)) throw std::length_error("Polygon tessellation scratch exceeds its address space.");
        if (list.Faces.empty()) continue;
        for (const auto corners : list.Tangents) meshes.CaptureAttributeWrite(tangents, corners);
        a.Triangles.Buffer.CaptureWriteRanges(list.Triangles, sizeof(uvec3));
        job.Gpu.Count = uint32_t(list.Faces.size());
        const auto bound = a.Triangles.HandleBound(record.TriangleData);
        words += 2ull * PolygonTriangulationWords * list.Corners + 2ull * list.Faces.size() + ElementWorkWords(bound, list.TriangleBlocks) + SortElementWorkWords(WorkCapacity(bound, list.TriangleBlocks));
        jobs.push_back(std::move(job));
    }
    std::vector<ElementWork> results(inputs.size());
    if (jobs.empty()) return results;
    const profile::CpuScope scope{"RetessellateGeometry"};
    chain.Scratch.ReserveAdditional(words);
    std::vector<ElementWork> changed;
    uint64_t faces = 0u, corners = 0u;
    for (auto &job : jobs) {
        job.Gpu.Faces = chain.Upload(BytesOf(job.List.Faces));
        job.Gpu.Scratch = {chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(2u * PolygonTriangulationWords * uint32_t(job.List.Corners)).Offset};
        job.Gpu.ChangedTriangles = AllocateElementWork(chain.Scratch, a.Triangles.HandleBound(meshes.Get(inputs[job.Index].StoreId).TriangleData), job.List.TriangleBlocks);
        changed.push_back(job.Gpu.ChangedTriangles);
        results[job.Index] = job.Gpu.ChangedTriangles;
        faces += job.Gpu.Count;
        corners += job.List.Corners;
    }
    RecordJobs(r, chain, jobs | std::views::transform(&Job::Gpu) | std::ranges::to<std::vector>());
    EncodeSortElementWork(r, chain, changed);
    profile::RecordCounter("RetessellatedFaces", faces);
    profile::RecordCounter("RetessellatedCorners", corners);
    return results;
}

NewTriangles PlanNewTriangles(const MeshStore &meshes, uint32_t id) {
    const auto &record = meshes.Get(id);
    const auto &a = meshes.Arenas();
    NewTriangles plan{.StoreId = id};
    // Missing face starts imply triangles only.
    if (!record.ConnectivityFaceStarts) return plan;
    const auto loops = a.FaceRanges.Get(a.FaceTriangles.Dense(record.FaceData));
    for (uint32_t face = 0u; face < loops.size(); ++face) {
        const uint32_t n = loops[face].y - loops[face].x;
        if (n <= PolygonThreadCorners) continue;
        plan.Polygons.emplace_back(face, plan.Corners);
        plan.Corners += n;
    }
    plan.Words = 2ull * PolygonTriangulationWords * plan.Corners + 2ull * plan.Polygons.size();
    return plan;
}

void EncodeNewTriangles(state::Registry &r, mtl::ComputeChain &chain, std::span<const NewTriangles> plans) {
    const auto &meshes = r.Resources.get<MeshStore>();
    std::vector<RetessellateFacesJob> faces, polygons;
    uint64_t words = 0u;
    for (const auto &plan : plans) {
        auto job = RecordJob(meshes, plan.StoreId);
        job.Count = meshes.Get(plan.StoreId).FaceData.Count;
        if (job.Count) faces.push_back(job);
        words += plan.Words;
    }
    chain.Scratch.ReserveAdditional(words);
    for (const auto &plan : plans) {
        if (plan.Polygons.empty()) continue;
        auto job = RecordJob(meshes, plan.StoreId);
        job.Faces = chain.Upload(BytesOf(plan.Polygons));
        job.Scratch = {chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(2u * PolygonTriangulationWords * plan.Corners).Offset};
        job.Count = uint32_t(plan.Polygons.size());
        polygons.push_back(job);
    }
    // Populate first-triangle tables before running polygon jobs.
    if (!faces.empty()) RecordJobs(r, chain, faces);
    if (!polygons.empty()) RecordJobs(r, chain, polygons);
}

std::vector<ElementWork> EncodeRecordRefresh(state::Registry &r, mtl::ComputeChain &chain, std::span<const uint32_t> ids) {
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<MeshRetessellation> tessellations;
    std::vector<MeshStore::SelectionUpdate> bounds;
    for (const auto id : ids) {
        // Absent storage covers all vertex handles.
        tessellations.push_back({.StoreId = id, .ChangedVertices = {.Count = meshes.Arenas().Vertices.HandleBound(meshes.Get(id).Vertices)}});
        auto &update = bounds.emplace_back(MeshStore::SelectionUpdate{.StoreId = id});
        update.Blocks[0] = RunBlocks(0u, meshes.Arenas().Vertices.HandleBound(meshes.Get(id).Vertices));
        update.Blocks[2] = RunBlocks(0u, meshes.Arenas().FaceTriangles.HandleBound(meshes.Get(id).FaceData));
    }
    auto retessellated = EncodeRetessellation(r, chain, tessellations);
    EncodeDeriveRecordNormals(r, chain, ids);
    meshes.UpdateSelection(r, chain, bounds);
    return retessellated;
}

std::vector<ElementWork> EncodePositionRefresh(state::Registry &r, mtl::ComputeChain &chain, std::span<const PositionRefresh> refreshes) {
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<ElementWork> results(refreshes.size());
    std::vector<uint32_t> every;
    std::vector<size_t> every_at, listed_at;
    // Mark partial refresh neighborhoods on the host.
    std::vector<MeshRetessellation> tessellations;
    std::vector<LocalNormalWork> normals;
    std::vector<MeshStore::SelectionUpdate> bounds;
    const auto count = [](std::span<const uint32_t> words) { return uint32_t(std::ranges::fold_left(words, uint64_t{0}, [](uint64_t sum, uint32_t word) { return sum + std::popcount(word); })); };
    for (size_t i = 0u; i < refreshes.size(); ++i) {
        const auto [id, change] = refreshes[i];
        if (change->Every) {
            every.push_back(id);
            every_at.push_back(i);
            continue;
        }
        const auto marks = MarkVertexNeighborhood(r, id, change->Vertices);
        const auto listed = SeedElementWorkWords(chain.Scratch, marks.Listed), vertices = SeedElementWorkWords(chain.Scratch, marks.Vertices), faces = SeedElementWorkWords(chain.Scratch, marks.Faces);
        auto &update = bounds.emplace_back(MeshStore::SelectionUpdate{.StoreId = id});
        update.Blocks[0] = WorkBlocks(chain.Scratch, listed, 0u);
        update.Blocks[2] = WorkBlocks(chain.Scratch, faces, 0u);
        tessellations.push_back({.StoreId = id, .Work = &chain.Scratch, .Faces = faces, .ChangedVertices = listed});
        normals.push_back({id, vertices, count(marks.Vertices), faces, count(marks.Faces)});
        listed_at.push_back(i);
    }
    if (!listed_at.empty()) {
        const auto retessellated = EncodeRetessellation(r, chain, tessellations);
        for (size_t k = 0u; k < listed_at.size(); ++k) results[listed_at[k]] = retessellated[k];
        EncodeDeriveMeshNormals(r, chain, chain.Scratch, normals);
        meshes.UpdateSelection(r, chain, bounds);
    }
    if (!every.empty()) {
        const auto refreshed = EncodeRecordRefresh(r, chain, every);
        for (size_t k = 0u; k < every.size(); ++k) results[every_at[k]] = refreshed[k];
    }
    return results;
}

std::optional<PositionOperationChange> ExecuteGeometryPositions(state::Registry &r, const PositionOperationTarget &target, PositionEditOp operation, float factor, uint32_t repeat, const PositionOperationOptions &options) {
    auto &meshes = r.Resources.get<MeshStore>();
    mtl::ComputeChain chain{meshes.BufferContext()};
    auto change = EncodePositionOperations(meshes, GetMeshPipelines(r), chain, target, operation, factor, repeat, options);
    if (change) EncodePositionRefresh(r, chain, std::array{PositionRefresh{target.StoreId, &*change}});
    chain.Submit();
    return change;
}
