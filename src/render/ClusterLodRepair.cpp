#include "render/ClusterLodRepair.h"
#include "Parallel.h"
#include "Profile.h"
#include "gpu/MeshletGeometryEncoding.h"
#include "metal/Dispatch.h"
#include "render/GpuBufferOps.h"
#include "render/GpuSceneState.h"
#include "render/MeshletBuild.h"
#include "render/MeshletStorage.h"
#include "render/SceneUpdates.h"
#include "state/Registry.h"

#include <unordered_set>

std::vector<uint32_t> ClusterGroupClosure(const RenderArenas &buffers, const MeshStore::Record &owner, std::span<const uint32_t> seeds) {
    std::vector<uint32_t> closure(seeds.begin(), seeds.end());
    std::ranges::sort(closure);
    closure.erase(std::ranges::unique(closure).begin(), closure.end());
    std::unordered_set<uint32_t> visited(closure.begin(), closure.end());
    const auto groups = buffers.ClusterGroups.Entries(owner.GroupData), meshlets = buffers.Meshlets.Entries(owner.MeshletData);
    const auto links = buffers.GroupLinks.Buffer.GetSpan<ClusterGroupLinks>();
    const auto ids = buffers.GroupClusterIds.Get(owner.GroupClusters.Values);
    const auto records = buffers.Meshlets.Buffer.GetSpan<MeshletRecord>();
    for (size_t i = 0; i < closure.size(); ++i) {
        const auto link = links[Resolve<RenderBlockSize>(groups, ElementHandle{closure[i]}).Value()];
        for (const auto proxy : ids.subspan(link.ProxyOffset, link.ProxyCount)) {
            const auto parent = records[Resolve<RenderBlockSize>(meshlets, ElementHandle{proxy}).Value()].GroupIndex;
            if (parent != InvalidOffset && visited.insert(parent).second) closure.push_back(parent);
        }
    }
    std::ranges::sort(closure);
    return closure;
}

std::vector<LodNodeChange> InvalidateClusterGroups(state::Registry &r, std::span<const ClusterGroupSeeds> seeds) {
    std::vector<LodNodeChange> stale;
    const profile::CpuScope scope{"InvalidateClusterGroups"};
    auto &buffers = r.Resources.get<MeshStore>().Render();
    for (uint32_t i = 0u; i < seeds.size(); ++i) {
        const auto &owner = RecordOf(r, seeds[i].Entity);
        auto &members = stale.emplace_back(LodNodeChange{.StoreId = owner.StoreId}).Meshlets;
        if (seeds[i].Groups.empty()) continue;
        const auto entries = buffers.ClusterGroups.Entries(owner.GroupData);
        const auto closure = ClusterGroupClosure(buffers, owner, seeds[i].Groups);
        std::vector<uint32_t> addresses;
        addresses.reserve(closure.size());
        for (const auto group : closure) addresses.push_back(Resolve<RenderBlockSize>(entries, ElementHandle{group}).Value());
        std::ranges::sort(addresses);
        buffers.ClusterGroups.Buffer.CaptureWriteElements(addresses, sizeof(ClusterGroup));
        for (const auto group : closure) {
            const auto address = Resolve<RenderBlockSize>(entries, ElementHandle{group});
            buffers.ClusterGroups.GetMutable({address.Value(), 1u})[0].Error = INFINITY;
            const auto links = buffers.GroupLinks.Get({address.Value(), 1u})[0];
            const auto ids = buffers.GroupClusterIds.Get(owner.GroupClusters.Values).subspan(links.MemberOffset, links.MemberCount);
            members.insert(members.end(), ids.begin(), ids.end());
            MaskSet(buffers.DirtyGroups, address);
        }
        r.emplace_or_replace<ClusterLodDirty>(seeds[i].Entity);
    }
    return stale;
}

namespace {
// Pool retained members of stale groups by their original group levels.
struct PoolBuild {
    uint32_t Primitive{};
    float Scale{};
    // Members in level order, and each member's level relative to the lowest stale level.
    std::vector<uint32_t> Members, Levels;
    // The lowest coarse cluster the rebuild replaces.
    uint32_t Near{InvalidOffset};
    // Each member triangle's corners, in member order.
    std::vector<uvec3> Corners;
    std::vector<ClusterLodSourceCluster> Clusters;
    std::span<const MeshletTriangle> LocalTriangles;
    ClusterLodPrimitive Triangles;
    MeshletBuildInputs Inputs;
    ClusterLodBuild Build;
};

struct OwnerTables {
    std::span<const uint32_t> Meshlets, Groups, Primitives, VertexCorners, GroupClusters;
    std::span<const MeshletTriangle> LocalTriangles;
    OwnerTables(const RenderArenas &buffers, const MeshStore::Record &owner)
        : Meshlets{buffers.Meshlets.Entries(owner.MeshletData)}, Groups{buffers.ClusterGroups.Entries(owner.GroupData)}, Primitives{buffers.Primitives.Entries(owner.PrimitiveData)},
          VertexCorners{buffers.MeshletVertexCorners.Get(owner.MeshletVertices.Values)}, GroupClusters{buffers.GroupClusterIds.Get(owner.GroupClusters.Values)}, LocalTriangles{buffers.MeshletLocalTriangles.Get(owner.MeshletLocalTriangles.Values)} {}
};

void GatherPool(const RenderArenas &buffers, const OwnerTables &tables, const MeshStore &meshes, const Mesh &mesh, PoolBuild &pool) {
    const auto records = buffers.Meshlets.Buffer.GetSpan<MeshletRecord>();
    const auto record_of = [&](uint32_t id) -> const MeshletRecord & { return records[Resolve<RenderBlockSize>(tables.Meshlets, ElementHandle{id}).Value()]; };
    std::vector<uint32_t> first_triangles(pool.Members.size() + 1u);
    for (uint32_t i = 0; i < pool.Members.size(); ++i) first_triangles[i + 1u] = first_triangles[i] + record_of(pool.Members[i]).TriangleCount;
    pool.Corners.resize(first_triangles.back());
    pool.Clusters.resize(pool.Members.size());
    auto triangle_corners = meshes.GetTriangleCorners(mesh.GetStoreId());
    triangle_corners.Handles = buffers.MeshletTriangleIds.Get(meshes.Get(mesh.GetStoreId()).MeshletTriangles.Values);
    constexpr uint32_t MembersPerBlock{256u};
    ParallelFor((uint32_t(pool.Members.size()) + MembersPerBlock - 1u) / MembersPerBlock, [&](uint32_t block) {
        for (uint32_t i = block * MembersPerBlock; i < std::min(uint32_t(pool.Members.size()), (block + 1u) * MembersPerBlock); ++i) {
            const auto &record = record_of(pool.Members[i]);
            for (uint32_t t = 0; t < record.TriangleCount; ++t) {
                auto &triangle = pool.Corners[first_triangles[i] + t];
                if (record.RefinedGroup == InvalidOffset) {
                    triangle = triangle_corners.Triangle(record.TriangleOffset + t);
                    continue;
                }
                for (uint32_t c = 0; c < 3u; ++c) {
                    const auto vertex = tables.LocalTriangles[record.LocalTriangleOffset + t][c] & uint8_t(MeshletGeometryEncoding::LocalIndexMask);
                    triangle[c] = tables.VertexCorners[record.VertexOffset + vertex];
                }
            }
            const auto sphere = record.RefinedGroup == InvalidOffset ?
                ClusterGroup{.Center = record.Center, .Radius = record.Radius} :
                buffers.ClusterGroups.Get({Resolve<RenderBlockSize>(tables.Groups, ElementHandle{record.RefinedGroup}).Value(), 1u})[0];
            pool.Clusters[i] = {
                .FirstLocalTriangle = record.LocalTriangleOffset,
                .TriangleCount = record.TriangleCount,
                .Center = sphere.Center,
                .Radius = sphere.Radius,
                .Error = sphere.Error,
                .ConeCullSafe = (record.ConeAxisCutoff >> 24u) != 127u,
            };
        }
    });
    const auto &primitive = buffers.Primitives.Get({Resolve<RenderBlockSize>(tables.Primitives, ElementHandle{pool.Primitive}).Value(), 1u})[0];
    pool.Scale = primitive.SimplifyScale;
    pool.LocalTriangles = tables.LocalTriangles;
    pool.Triangles = {
        .TriangleCount = uint32_t(pool.Corners.size()),
        .ClusterCount = uint32_t(pool.Members.size()),
        .Attributes = primitive.LodAttributes,
    };
    pool.Inputs = CaptureMeshletInputs(mesh, meshes, {ElementView<uvec3>{pool.Corners}, {}, {}, triangle_corners.CornerTable});
}

// Original geometry starts at level zero and simplified groups start one level above their source groups.
// Read the common level from the first member.
uint32_t GroupLevel(const RenderArenas &buffers, const OwnerTables &tables, uint32_t group, std::unordered_map<uint32_t, uint32_t> &levels) {
    if (const auto found = levels.find(group); found != levels.end()) return found->second;
    const auto links = buffers.GroupLinks.Get({Resolve<RenderBlockSize>(tables.Groups, ElementHandle{group}).Value(), 1u})[0];
    uint32_t level = 0;
    if (links.MemberCount) {
        const auto first = tables.GroupClusters[links.MemberOffset];
        const auto refined = buffers.Meshlets.Get({Resolve<RenderBlockSize>(tables.Meshlets, ElementHandle{first}).Value(), 1u})[0].RefinedGroup;
        if (refined != InvalidOffset) level = GroupLevel(buffers, tables, refined, levels) + 1u;
    }
    levels.emplace(group, level);
    return level;
}

// Append the added clusters and those that join new groups to `changed`.
void CommitPool(MeshStore &meshes, MeshStore::Record &owner, const PoolBuild &pool, MeshStore::PayloadRuns &freed, std::vector<uint32_t> &changed) {
    auto &buffers = meshes.Render();
    const auto &build = pool.Build;
    RenderRun groups;
    const auto allocation = PublishClusterLodStorage(meshes, owner, build, std::array{pool.Primitive}, pool.Near, freed, groups);
    const OwnerTables tables{buffers, owner};
    const auto group_id = [&](uint32_t group) { return group == ClusterLodInvalid ? InvalidOffset : groups.Handle.Value + group; };
    std::vector<uint32_t> members;
    members.reserve(pool.Members.size());
    for (const auto id : pool.Members) members.push_back(Resolve<RenderBlockSize>(tables.Meshlets, ElementHandle{id}).Value());
    buffers.Meshlets.Buffer.CaptureWriteElements(members, sizeof(MeshletRecord));
    auto *meshlets = reinterpret_cast<MeshletRecord *>(buffers.Meshlets.Buffer.Contents().data());
    for (uint32_t i = 0; i < pool.Members.size(); ++i) meshlets[members[i]].GroupIndex = group_id(build.Level0Groups[i]);
    const auto record_of = [&](uint32_t id) { return id < build.Level0Count() ? pool.Members[id] : allocation.Handle.Value + id - build.Level0Count(); };

    const auto links = std::span{reinterpret_cast<ClusterGroupLinks *>(buffers.GroupLinks.Buffer.Contents().data()) + groups.Address.Value(), groups.Count};
    auto *ids = reinterpret_cast<uint32_t *>(buffers.GroupClusterIds.Buffer.Contents().data()) + owner.GroupClusters.Values.Offset;
    for (uint32_t g = 0u; g < build.Groups.size(); ++g) {
        const auto &group = build.Groups[g];
        auto &link = links[g];
        for (const auto id : std::span{build.GroupClusters}.subspan(group.FirstCluster, group.ClusterCount)) {
            ids[link.MemberOffset + link.MemberCount++] = record_of(id);
        }
    }
    changed.insert(changed.end(), pool.Members.begin(), pool.Members.end());
    for (uint32_t i = 0; i < allocation.Count; ++i) changed.push_back(allocation.Handle.Value + i);
}
} // namespace

void RepairDirtyClusterGroups(state::Registry &r, mtl::ComputeChain &chain, std::span<const state::Entity> entities) {
    auto &meshes = r.Resources.get<MeshStore>();
    auto &buffers = meshes.Render();
    struct OwnerRepair {
        state::Entity Entity;
        std::vector<uint32_t> Closure, Removed;
        std::map<uint32_t, PoolBuild> Pools;
    };
    std::vector<OwnerRepair> repairs;
    for (const auto entity : entities) {
        if (meshes.HasDirtyGroups(RecordOf(r, entity))) repairs.push_back({.Entity = entity});
    }
    if (repairs.empty()) return;
    const profile::CpuScope scope{"ClusterLodRepair"};
    {
        const profile::CpuScope stage{"LodRepairGather"};
        const auto records = buffers.Meshlets.Buffer.GetSpan<MeshletRecord>();
        for (auto &repair : repairs) {
            const auto &owner = RecordOf(r, repair.Entity);
            const OwnerTables tables{buffers, owner};
            const auto record_of = [&](uint32_t id) -> const MeshletRecord & { return records[Resolve<RenderBlockSize>(tables.Meshlets, ElementHandle{id}).Value()]; };
            const Mesh mesh{meshes, owner.StoreId};
            std::vector<uint32_t> seeds;
            buffers.ClusterGroups.ForEach(owner.GroupData, [&](ElementHandle group, ElementAddress address) {
                if (MaskHas(buffers.DirtyGroups, address)) seeds.push_back(group.Value);
            });
            std::unordered_map<uint32_t, uint32_t> levels;
            std::map<uint32_t, std::vector<uint32_t>> by_level;
            repair.Closure = ClusterGroupClosure(buffers, owner, seeds);
            for (const auto group : repair.Closure) by_level[GroupLevel(buffers, tables, group, levels)].push_back(group);
            profile::RecordCounter("LodRepairGroups", repair.Closure.size());
            const auto links_of = [&](uint32_t group) { return buffers.GroupLinks.Get({Resolve<RenderBlockSize>(tables.Groups, ElementHandle{group}).Value(), 1u})[0]; };
            // Retire stale groups together with the clusters produced by their simplification.
            for (const auto group : repair.Closure) {
                const auto links = links_of(group);
                const auto proxies = tables.GroupClusters.subspan(links.ProxyOffset, links.ProxyCount);
                repair.Removed.insert(repair.Removed.end(), proxies.begin(), proxies.end());
            }
            // Repartition as in a full build and add retained members at their original levels.
            auto &pools = repair.Pools;
            const auto first_level = by_level.begin()->first;
            const auto pool_of = [&](uint32_t id) -> PoolBuild & {
                auto &pool = pools[record_of(id).Primitive];
                pool.Primitive = record_of(id).Primitive;
                return pool;
            };
            for (const auto &[level, groups] : by_level) {
                for (const auto group : groups) {
                    const auto links = links_of(group);
                    for (const auto id : tables.GroupClusters.subspan(links.ProxyOffset, links.ProxyCount)) {
                        auto &near = pool_of(id).Near;
                        near = std::min(near, id);
                    }
                    for (const auto id : tables.GroupClusters.subspan(links.MemberOffset, links.MemberCount)) {
                        const auto refined = record_of(id).RefinedGroup;
                        if (refined != InvalidOffset && std::isinf(buffers.ClusterGroups.Get({Resolve<RenderBlockSize>(tables.Groups, ElementHandle{refined}).Value(), 1u})[0].Error)) continue;
                        auto &pool = pool_of(id);
                        pool.Members.push_back(id);
                        pool.Levels.push_back(level - first_level);
                    }
                }
            }
            std::erase_if(pools, [](const auto &entry) { return entry.second.Members.empty(); });
            for (auto &[primitive, pool] : pools) GatherPool(buffers, tables, meshes, mesh, pool);
        }
    }
    {
        const profile::CpuScope stage{"LodRepairSimplify"};
        std::vector<PoolBuild *> work;
        for (auto &repair : repairs) {
            for (auto &[primitive, pool] : repair.Pools) work.push_back(&pool);
        }
        ParallelFor(uint32_t(work.size()), [&](uint32_t i) {
            auto &pool = *work[i];
            pool.Build = RebuildClusterLod(ClusterLodMesh{
                                               .CornerVertices = pool.Inputs.Indices,
                                               .Positions = &pool.Inputs.Vertices.front().Position.x,
                                               .PositionStride = sizeof(Vertex),
                                               .VertexTable = pool.Inputs.VertexTable,
                                               .DenseVertices = pool.Inputs.DenseVertices,
                                               .Normals = pool.Inputs.Normals,
                                               .Weld = pool.Inputs.Weld,
                                               .Primitives = std::span{&pool.Triangles, 1u},
                                               .Clusters = pool.Clusters,
                                               .SourceLocalTriangles = pool.LocalTriangles,
                                           },
                                           pool.Levels, pool.Scale);
        });
    }
    const profile::CpuScope stage{"LodRepairCommit"};
    std::vector<LodNodeChange> changes;
    for (auto &repair : repairs) {
        auto &owner = EditRecordOf(r, repair.Entity);
        auto freed = RetireMeshletStorage(r, owner, repair.Removed);
        const auto entries = buffers.ClusterGroups.Entries(owner.GroupData);
        std::vector<Range> runs;
        for (const auto group : repair.Closure) {
            const auto address = Resolve<RenderBlockSize>(entries, ElementHandle{group});
            const auto links = buffers.GroupLinks.Get({address.Value(), 1u})[0];
            runs.insert(runs.end(), {Range{links.MemberOffset, links.MemberCount}, Range{links.ProxyOffset, links.ProxyCount}});
            MaskClear(buffers.DirtyGroups, address);
        }
        freed[uint32_t(RenderPayload::GroupClusters)] = meshes.ReleasePayloadRuns(owner, RenderPayload::GroupClusters, std::move(runs));
        buffers.ClusterGroups.Erase(owner.GroupData, repair.Closure);
        auto &changed = changes.emplace_back(LodNodeChange{owner.StoreId, std::move(repair.Removed)}).Meshlets;
        for (const auto &[primitive, pool] : repair.Pools) CommitPool(meshes, owner, pool, freed, changed);
        ++owner.MeshletRevision;
    }
    RefitLodNodes(r, chain, changes);
    for (const auto &repair : repairs) RetallyMesh(r, repair.Entity);
}
