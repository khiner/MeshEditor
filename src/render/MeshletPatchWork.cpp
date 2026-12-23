#include "render/MeshletPatchWork.h"
#include "Profile.h"

#include "render/ElementWorkOps.h"
#include "render/MeshletBuildGpu.h"
#include "render/MeshletOwners.h"
#include "state/Registry.h"

#include <map>

namespace {
bool Contains(const BufferArena<uint32_t> &storage, ElementWork work, uint32_t element) {
    return work.Storage.Slot != InvalidSlot && ElementWorkRank(storage.Get(WorkStorageRange(work)), work, element) != InvalidOffset;
}
} // namespace

std::vector<uint32_t> ChangedClusters(state::Registry &r, const MeshStore::Record &owner, const BufferArena<uint32_t> &storage, ElementWork changed, ElementWork removed, ElementWork replaced_corners, bool stable_keys) {
    std::vector<uint32_t> clusters;
    if (changed.Storage.Slot == InvalidSlot) return clusters;
    const auto &render = r.Resources.get<const MeshStore>().Render();
    const auto owners = render.ElementMeshlets[0].View(owner.ElementMeshlets[0]);
    const auto records = render.Meshlets.Buffer.GetSpan<MeshletRecord>();
    const auto meshlet_entries = render.Meshlets.Entries(owner.MeshletData);
    const auto vertex_corners = render.MeshletVertexCorners.Get(owner.MeshletVertices.Values);
    ForEachWorkElement(storage, changed, [&](uint32_t triangle) {
        const auto cluster = owners[triangle];
        if (cluster == InvalidOffset) return;
        const auto &record = records[Resolve<RenderBlockSize>(meshlet_entries, ElementHandle{cluster}).Value()];
        const auto corners = vertex_corners.subspan(record.VertexOffset, record.VertexCount);
        if (!stable_keys || Contains(storage, removed, triangle) ||
            std::ranges::any_of(corners, [&](uint32_t corner) { return Contains(storage, replaced_corners, corner); })) {
            clusters.push_back(cluster);
        }
    });
    SortUnique(clusters);
    return clusters;
}

MeshletPatch PlanMeshletPatch(state::Registry &r, MeshStore::Record &owner, const BufferArena<uint32_t> &storage, const MeshletPatchInput &input) {
    const profile::CpuScope scope{"MeshletPatchPlan"};
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &render = meshes.Render();
    const auto records = render.Meshlets.Buffer.GetSpan<MeshletRecord>();
    const auto meshlet_entries = render.Meshlets.Entries(owner.MeshletData);
    const auto record_of = [&](uint32_t cluster) -> const MeshletRecord & { return records[Resolve<RenderBlockSize>(meshlet_entries, ElementHandle{cluster}).Value()]; };
    const auto triangle_ids = render.MeshletTriangleIds.Get(owner.MeshletTriangles.Values);
    const auto triangle_entries = meshes.Arenas().Triangles.Entries(owner.TriangleData);
    MeshletPatch patch;
    // Grouped partitions precede ungrouped ones, each in ascending order.
    std::map<std::pair<bool, uint32_t>, MeshletPatchPartition> partitions;
    for (const auto cluster : input.Clusters) {
        const auto &record = record_of(cluster);
        const bool grouped = record.GroupIndex != InvalidOffset;
        // Clusters ascend, so a partition's first one is its lowest.
        partitions.try_emplace({!grouped, grouped ? record.GroupIndex : record.Primitive}, MeshletPatchPartition{.Group = record.GroupIndex, .Primitive = record.Primitive, .Near = cluster});
    }
    const auto &a = meshes.Arenas();
    const auto face_materials = a.FacePrimitives.View(owner.FacePrimitives);
    const auto corner_entries = a.FaceCorners.Entries(owner.FaceCorners);
    // Reuse the last material's partition because neighboring new triangles usually share one.
    uint32_t last_material = InvalidOffset;
    MeshletPatchPartition *unowned = nullptr;
    const auto place = [&](uint32_t triangle, uint32_t cluster) {
        if (cluster == InvalidOffset) {
            uint32_t material = 0u;
            if (owner.FacePrimitives.Count) {
                const auto corner = a.Triangles.Get({Resolve<MeshElementBlockSize>(triangle_entries, ElementHandle{triangle}).Value(), 1u})[0].x;
                material = face_materials.GetOr(a.HalfedgeFaces.Get({Resolve<MeshElementBlockSize>(corner_entries, ElementHandle{corner}).Value(), 1u})[0]);
            }
            if (!unowned || material != last_material) {
                const auto primitive = EnsureMeshletPrimitive(r, owner, material, 0u);
                unowned = &partitions[{true, primitive}];
                unowned->Primitive = primitive;
                last_material = material;
            }
            unowned->Elements.push_back(triangle);
            return;
        }
        const auto &record = record_of(cluster);
        const bool grouped = record.GroupIndex != InvalidOffset;
        partitions.at({!grouped, grouped ? record.GroupIndex : record.Primitive}).Elements.push_back(triangle);
    };
    for (const auto cluster : input.Clusters) {
        const auto &record = record_of(cluster);
        for (const auto triangle : triangle_ids.subspan(record.TriangleOffset, record.TriangleCount)) {
            if (!Contains(storage, input.Removed, triangle)) place(triangle, cluster);
        }
    }
    for (uint32_t i = 0u; const auto run : input.Added) {
        for (uint32_t t = 0u; t < run.Count; ++t) place(run.Offset + t, input.Sources[i++]);
    }
    for (auto &[key, partition] : partitions) {
        if (partition.Group != InvalidOffset) patch.Groups.push_back(partition.Group);
        if (!partition.Elements.empty()) patch.Partitions.push_back(std::move(partition));
    }
    return patch;
}

std::vector<Range> AdoptMeshletFragments(state::Registry &r, MeshStore::Record &owner, uint32_t topology, std::span<MeshStore::Record> fragments, std::span<const MeshletPatchPartition> partitions, std::span<const uint32_t> blocks, std::vector<MeshletOwnersJob> &owner_jobs) {
    const profile::CpuScope scope{"MeshletAdoptFragments"};
    auto &render = r.Resources.get<MeshStore>().Render();
    std::vector<Range> added;
    uint32_t count = 0u;
    for (uint32_t p = 0u; p < fragments.size(); ++p) {
        added.push_back(fragments[p].Meshlets);
        count += added.back().Count;
        if (topology != 0u) render.Primitives.GetMutable({render.Primitives.Address(owner.PrimitiveData, ElementHandle{partitions[p].Primitive}).Value(), 1u})[0].TriangleCount += uint32_t(partitions[p].Elements.size());
        // Transfer all payloads to the owner before exception cleanup.
        fragments[p] = {};
    }
    if (!count) return added;
    owner.Level0Count += count;
    ++owner.MeshletRevision;
    PrepareMeshletOwners(r, owner, topology, added, blocks, owner_jobs);
    return added;
}

void ReplaceGroupClusters(MeshStore &meshes, MeshStore::Record &owner, const MeshletPatch &patch, std::span<const uint32_t> retired, std::span<const Range> added) {
    if (patch.Groups.empty()) return;
    auto &render = meshes.Render();
    const auto entries = render.ClusterGroups.Entries(owner.GroupData);
    const auto members = render.GroupClusterIds.Get(owner.GroupClusters.Values);
    std::vector<uint32_t> addresses, counts, ids;
    std::vector<Range> replaced;
    for (uint32_t p = 0u; const auto group : patch.Groups) {
        addresses.push_back(Resolve<RenderBlockSize>(entries, ElementHandle{group}).Value());
        const auto &links = render.GroupLinks.Get({addresses.back(), 1u})[0];
        const auto first = ids.size();
        for (const auto id : members.subspan(links.MemberOffset, links.MemberCount)) {
            if (!std::ranges::binary_search(retired, id)) ids.push_back(id);
        }
        // Partitions follow the order of their groups, and a group left without triangles has none.
        if (p < added.size() && patch.Partitions[p].Group == group) {
            const auto run = added[p++];
            ids.append_range(std::views::iota(run.Offset, run.Offset + run.Count));
        }
        counts.push_back(uint32_t(ids.size() - first));
        replaced.push_back({links.MemberOffset, links.MemberCount});
    }
    // Replace all runs with a single append for one history capture.
    meshes.ReleasePayloadRuns(owner, RenderPayload::GroupClusters, std::move(replaced));
    auto next = meshes.AppendPayload(owner, RenderPayload::GroupClusters, uint32_t(ids.size()));
    std::ranges::copy(ids, render.GroupClusterIds.GetMutable({owner.GroupClusters.Values.Offset + next, uint32_t(ids.size())}).begin());
    render.GroupLinks.Buffer.CaptureWriteElements(addresses, sizeof(ClusterGroupLinks));
    for (uint32_t i = 0u; i < addresses.size(); ++i) {
        auto &links = render.GroupLinks.GetMutable({addresses[i], 1u})[0];
        links.MemberOffset = counts[i] ? next : 0u;
        links.MemberCount = counts[i];
        next += counts[i];
    }
}
