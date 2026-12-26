#include "render/LodNodeRefit.h"
#include "render/MeshletBuild.h"
#include "render/SplatLod.h"
#include "state/Registry.h"

using Domain = MeshStore::ElementDomain;

// Draw bone and joint faces of extras records with instance transforms.
MeshRecord BuildMeshRecord(const MeshStore &meshes, uint32_t store_id) {
    const auto &record = meshes.Get(store_id);
    const auto &arenas = meshes.Arenas();
    const auto &render = meshes.Render();
    const MeshDisplay display{.Bases = RenderBasesOf(record), .Payloads = PayloadBasesOf(record)};
    if (record.ExtrasFaces.Count) {
        return {
            .Display = display,
            .VertexSlot = arenas.Vertices.Buffer.Slot,
            .IndexSlotOffset = {render.ExtrasFaces.Buffer.Slot, record.ExtrasFaces.Offset},
            .AuxIndices = {render.ExtrasEdges.Buffer.Slot, record.ExtrasEdges.Offset},
            .Connectivity = {.Bases = meshes.GetElementBases(store_id)},
        };
    }
    return {
        .Display = display,
        .VertexSlot = arenas.Vertices.Buffer.Slot,
        .IndexSlotOffset = {arenas.FaceCorners.Buffer.Slot, 0u},
        .TriangleSlot = record.FaceData.Count ? arenas.Triangles.Buffer.Slot : InvalidSlot,
        .CornerClassMode = meshes.GetCornerClassMode(store_id),
        .Connectivity = meshes.GetConnectivityRef(store_id),
        .FaceCount = record.FaceData.Count,
        .MorphShadingAuthored = record.MorphShadingAuthored ? 1u : 0u,
        .PrimitiveMaterialOffset = OffsetOrInvalid(record.PrimitiveMaterials),
        .Layers = meshes.Layers(store_id),
        .PointData = meshes.PointBinding(record),
        .Splats = meshes.Splats(store_id),
        .SkinShadingAuthored = record.HasAuthoredNormals || meshes.HasCustomNormals(store_id) ? 1u : 0u,
    };
}

void RefreshMeshBinding(state::Registry &r, uint32_t store_id) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto *record = meshes.TryGet(store_id);
    if (!record || record->RenderTopologies == 0u) return;
    meshes.Render().MeshRecords.GetMutable({store_id, 1u})[0] = BuildMeshRecord(meshes, store_id);
}

MeshletBuildInputs CaptureMeshletInputs(const Mesh &mesh, const MeshStore &meshes, TriangleCorners triangle_corners) {
    const uint32_t store_id = mesh.GetStoreId();
    const auto &record = meshes.Get(store_id);
    const auto &arenas = meshes.Arenas();
    MeshletBuildInputs inputs{
        .Indices = {triangle_corners, meshes.GetHandleValues(store_id, Domain::Halfedge, arenas.FaceCorners)},
        .Vertices = meshes.GetHandleValues(store_id, Domain::Vertex, arenas.Vertices),
        .DenseVertices = arenas.Vertices.LiveBound(record.Vertices) == record.Vertices.Count ? Range{0u, record.Vertices.Count} : Range{},
        .Normals = meshes.GetCornerNormalView(store_id),
        .Weld = {
            .CornerClassMode = meshes.GetCornerClassMode(store_id),
            .CornerSectors = arenas.CornerSectors.View(record.CornerSectors),
            .SharpFaces = meshes.SharpFaces(store_id),
            .TriangleFaces = {triangle_corners, meshes.GetHandleValues(store_id, Domain::Halfedge, arenas.HalfedgeFaces)},
            .CustomNormals = meshes.CustomNormals(store_id),
            .MorphShadingAuthored = meshes.Get(store_id).MorphShadingAuthored,
        },
    };
    for (const auto attribute : meshes.SurfaceAttributesOf(store_id)) {
        const auto &a = meshes.GetAttribute(attribute);
        WithAttributeValues(arenas.Named, a.Type, [&](const auto &values) {
            const auto bytes = std::as_bytes(values.Get(a.Values));
            inputs.Weld.Attributes.push_back({a.Type, a.Domain == AttributeDomain::Vertex, {reinterpret_cast<const uint32_t *>(bytes.data()), bytes.size() / sizeof(uint32_t)}});
        });
    }
    return inputs;
}

bool ClusterLodApplies(const MeshStore &meshes, const MeshStore::Record &mb) {
    return (mb.FaceData.Count || meshes.HasSplats(mb.StoreId)) && mb.Level0Count > ClusterLodPartitionSize;
}

std::vector<LodPrimitive> LodPrimitives(const MeshStore &meshes, const MeshStore::Record &mb) {
    const auto &meshlets = meshes.Render().Meshlets;
    const auto topology = mb.FaceData.Count ? 0u : 2u;
    std::vector<LodPrimitive> primitives;
    std::vector<uint32_t> ranks(meshes.Render().Primitives.HandleBound(mb.PrimitiveData));
    meshes.ForEachPrimitive(mb, [&](ElementHandle id, const PrimitiveRecord &primitive) {
        if (primitive.Topology != topology) return;
        ranks[id.Value] = uint32_t(primitives.size());
        primitives.push_back({id.Value, {}});
    });
    meshlets.ForEach(mb.MeshletData, [&](ElementHandle id, uint32_t address) {
        const auto &record = meshlets.Get({address, 1u})[0];
        if (record.Topology == topology && record.RefinedGroup == InvalidOffset) primitives[ranks[record.Primitive]].Meshlets.push_back(id.Value);
    });
    return primitives;
}

ClusterLodBuild BuildMeshletClusterLod(const MeshStore &meshes, const MeshStore::Record &mb, const MeshletBuildInputs &in, std::span<const LodPrimitive> lod_primitives) {
    if (!ClusterLodApplies(meshes, mb)) return {};
    assert(!mb.GroupData.Count);
    if (meshes.HasSplats(mb.StoreId)) return BuildSplatLod(meshes, mb, lod_primitives);
    const auto &render = meshes.Render();
    std::vector<ClusterLodPrimitive> primitives;
    std::vector<ClusterLodSourceCluster> clusters;
    clusters.reserve(mb.Level0Count);
    const auto first_meshlet = render.Meshlets.Base(mb.MeshletData);
    uint32_t first_triangle = 0u;
    for (const auto &[id, finest] : lod_primitives) {
        auto &primitive = primitives.emplace_back(ClusterLodPrimitive{
            .FirstTriangle = first_triangle,
            .FirstCluster = uint32_t(clusters.size()),
            .ClusterCount = uint32_t(finest.size()),
            .Attributes = render.Primitives.Get({render.Primitives.Base(mb.PrimitiveData) + id, 1u})[0].LodAttributes,
        });
        for (const auto meshlet : finest) {
            const auto &record = render.Meshlets.Get({first_meshlet + meshlet, 1u})[0];
            clusters.push_back({
                .FirstLocalTriangle = record.LocalTriangleOffset,
                .TriangleCount = record.TriangleCount,
                .Center = record.Center,
                .Radius = record.Radius,
                .ConeCullSafe = (record.ConeAxisCutoff >> 24u) != 127u,
            });
            primitive.TriangleCount += record.TriangleCount;
        }
        first_triangle += primitive.TriangleCount;
    }
    if (uint64_t(first_triangle) * 3u != in.Indices.size()) throw std::invalid_argument("LOD triangle handles do not cover the primitive inputs.");
    return BuildClusterLod(ClusterLodMesh{
        .CornerVertices = in.Indices,
        .Positions = &in.Vertices.front().Position.x,
        .PositionStride = sizeof(Vertex),
        .DenseVertices = in.DenseVertices,
        .Normals = in.Normals,
        .Weld = in.Weld,
        .Primitives = primitives,
        .Clusters = clusters,
        .SourceLocalTriangles = render.MeshletLocalTriangles.Get(mb.MeshletLocalTriangles.Values),
    });
}

namespace {
// Place each run of `counts` values and return the runs' record-relative offsets.
// Runs adjacent in storage join in `placed`, whose ranges are pool addresses in the runs' order.
std::vector<uint32_t> PlaceRuns(MeshStore &meshes, MeshStore::Record &owner, RenderPayload payload, MeshStore::PayloadRuns &freed, std::span<const uint32_t> counts, std::vector<Range> &placed) {
    auto offsets = meshes.PlacePayload(owner, payload, freed[uint32_t(payload)], counts);
    const auto base = WithPayload(meshes.Render(), owner, payload, [](const auto &, const ArenaRange &range) { return range.Values.Offset; });
    for (uint32_t i = 0u; i < counts.size(); ++i) AppendRange(placed, {base + offsets[i], counts[i]});
    return offsets;
}
void WriteRuns(auto &pool, std::span<const Range> placed, const auto *values) {
    for (const auto run : placed) {
        std::ranges::copy_n(values, run.Count, pool.GetMutable(run).begin());
        values += run.Count;
    }
}
} // namespace

Range PublishClusterLodStorage(MeshStore &meshes, MeshStore::Record &owner, const ClusterLodBuild &build, std::span<const uint32_t> primitive_ids, uint32_t near, MeshStore::PayloadRuns &freed, Range &groups) {
    auto &buffers = meshes.Render();
    groups = meshes.InsertElements(owner.StoreId, Domain::Group, uint32_t(build.Groups.size()));
    const auto first_group = buffers.ClusterGroups.Base(owner.GroupData) + groups.Offset;
    const auto values = buffers.ClusterGroups.GetMutable({first_group, groups.Count});
    for (uint32_t g = 0u; g < build.Groups.size(); ++g) {
        const auto &group = build.Groups[g];
        values[g] = {.Center = group.Center, .Radius = group.Radius, .Error = group.Error};
    }
    const auto group_id = [&](uint32_t id) { return id == ClusterLodInvalid ? InvalidOffset : groups.Offset + id; };
    // The build stores its clusters' corners and triangles in cluster order.
    std::vector<Range> corner_runs, triangle_runs;
    const auto corners = PlaceRuns(meshes, owner, RenderPayload::VertexCorners, freed, build.Clusters | std::views::transform(&ClusterLodCluster::VertexCount) | std::ranges::to<std::vector>(), corner_runs);
    const bool splats = !build.SplatScales.empty();
    const auto triangles = PlaceRuns(meshes, owner, splats ? RenderPayload::TriangleIds : RenderPayload::LocalTriangles, freed, build.Clusters | std::views::transform(&ClusterLodCluster::TriangleCount) | std::ranges::to<std::vector>(), triangle_runs);
    WriteRuns(buffers.MeshletVertexCorners, corner_runs, build.VertexCorners.data());
    if (splats) WriteRuns(buffers.MeshletTriangleIds, triangle_runs, reinterpret_cast<const uint32_t *>(build.SplatScales.data()));
    else WriteRuns(buffers.MeshletLocalTriangles, triangle_runs, reinterpret_cast<const MeshletTriangle *>(build.LocalTriangles.data()));
    const auto added = meshes.InsertElements(owner.StoreId, Domain::Meshlet, uint32_t(build.Clusters.size()), near);
    const auto records = buffers.Meshlets.GetMutable({buffers.Meshlets.Base(owner.MeshletData) + added.Offset, added.Count});
    for (uint32_t c = 0u; c < build.Clusters.size(); ++c) {
        const auto &cluster = build.Clusters[c];
        records[c] = {
            .TriangleOffset = splats ? triangles[c] : InvalidOffset,
            .TriangleCount = cluster.TriangleCount,
            .VertexOffset = corners[c],
            .VertexCount = cluster.VertexCount,
            .LocalTriangleOffset = splats ? InvalidOffset : triangles[c],
            .Primitive = primitive_ids[cluster.Primitive],
            .GroupIndex = group_id(cluster.GroupIndex),
            .RefinedGroup = group_id(cluster.RefinedGroup),
            .ConeAxisCutoff = cluster.ConeAxisCutoff,
            .Center = cluster.Center,
            .Radius = cluster.Radius,
            .Topology = splats ? 2u : 0u,
        };
    }
    const auto links = buffers.GroupLinks.GetMutable({first_group, groups.Count});
    std::ranges::fill(links, ClusterGroupLinks{});
    for (const auto &cluster : build.Clusters) {
        if (cluster.RefinedGroup != ClusterLodInvalid) ++links[cluster.RefinedGroup].ProxyCount;
    }
    // Each group's members and proxies share one run.
    std::vector<uint32_t> id_counts;
    for (uint32_t g = 0u; g < links.size(); ++g) id_counts.push_back(build.Groups[g].ClusterCount + links[g].ProxyCount);
    std::vector<Range> id_runs;
    const auto members = PlaceRuns(meshes, owner, RenderPayload::GroupClusters, freed, id_counts, id_runs);
    for (const auto run : id_runs) buffers.GroupClusterIds.CaptureWrite(run);
    // An empty run sits at offset zero, inside every used range.
    for (uint32_t g = 0u; g < links.size(); ++g) {
        auto &link = links[g];
        link.MemberOffset = members[g];
        link.ProxyOffset = link.ProxyCount ? members[g] + build.Groups[g].ClusterCount : 0u;
        link.ProxyCount = 0u;
    }
    auto *ids = reinterpret_cast<uint32_t *>(buffers.GroupClusterIds.Buffer.Contents().data()) + owner.GroupClusters.Values.Offset;
    for (uint32_t c = 0u; c < build.Clusters.size(); ++c) {
        const auto group = build.Clusters[c].RefinedGroup;
        if (group == ClusterLodInvalid) continue;
        auto &link = links[group];
        ids[link.ProxyOffset + link.ProxyCount++] = added.Offset + c;
    }
    return added;
}

void CommitClusterLods(state::Registry &r, mtl::ComputeChain &chain, std::span<MeshStore::Record *const> owners, std::span<const std::vector<LodPrimitive>> primitives, std::span<const ClusterLodBuild> builds) {
    auto &meshes = r.Resources.get<MeshStore>();
    auto &buffers = meshes.Render();
    // Every arena grows once for the whole batch.
    uint64_t groups = 0u, clusters = 0u, vertex_corners = 0u, local_triangles = 0u, splats = 0u, group_ids = 0u;
    for (const auto &build : builds) {
        if (build.Groups.empty()) continue;
        groups += build.Groups.size();
        clusters += build.Clusters.size();
        vertex_corners += build.VertexCorners.size();
        local_triangles += build.LocalTriangles.size();
        splats += build.SplatScales.size();
        group_ids += build.GroupClusters.size();
        for (const auto &cluster : build.Clusters) group_ids += cluster.RefinedGroup != ClusterLodInvalid;
    }
    buffers.ClusterGroups.ReserveAdditional(groups);
    buffers.GroupLinks.ReserveAdditional(groups);
    buffers.GroupClusterIds.ReserveAdditional(group_ids);
    buffers.Meshlets.ReserveAdditional(clusters);
    buffers.MeshletVertexCorners.ReserveAdditional(vertex_corners);
    buffers.MeshletLocalTriangles.ReserveAdditional(local_triangles / 3u);
    buffers.MeshletTriangleIds.ReserveAdditional(splats);
    std::vector<LodNodeChange> changes;
    for (uint32_t i = 0u; i < owners.size(); ++i) {
        auto &mb = *owners[i];
        const auto &build = builds[i];
        if (build.Groups.empty()) continue;
        assert(!mb.GroupData.Count && build.PrimitiveRanges.size() == primitives[i].size());
        Range group_run;
        MeshStore::PayloadRuns freed;
        const auto primitive_ids = primitives[i] | std::views::transform(&LodPrimitive::Primitive) | std::ranges::to<std::vector>();
        const auto added = PublishClusterLodStorage(meshes, mb, build, primitive_ids, InvalidOffset, freed, group_run);
        const auto group_links = buffers.GroupLinks.GetMutable({buffers.ClusterGroups.Base(mb.GroupData) + group_run.Offset, group_run.Count});
        auto *cluster_ids = reinterpret_cast<uint32_t *>(buffers.GroupClusterIds.Buffer.Contents().data()) + mb.GroupClusters.Values.Offset;
        const auto join = [&](uint32_t group, uint32_t cluster) {
            auto &links = group_links[group];
            cluster_ids[links.MemberOffset + links.MemberCount++] = cluster;
        };
        // Initial members retain canonical cluster order, and repair retains build order.
        for (uint32_t c = 0u; c < build.Clusters.size(); ++c) join(build.Clusters[c].GroupIndex, added.Offset + c);
        // The finest records are captured once and written in place.
        const auto first_meshlet = buffers.Meshlets.Base(mb.MeshletData);
        std::vector<uint32_t> finest;
        for (const auto &primitive : primitives[i]) {
            for (const auto id : primitive.Meshlets) finest.push_back(first_meshlet + id);
        }
        buffers.Meshlets.Buffer.CaptureWriteElements(finest, sizeof(MeshletRecord));
        auto *records = reinterpret_cast<MeshletRecord *>(buffers.Meshlets.Buffer.Contents().data());
        for (uint32_t p = 0u, next = 0u; p < primitives[i].size(); ++p) {
            const auto &[id, members] = primitives[i][p];
            buffers.Primitives.GetMutable({buffers.Primitives.Base(mb.PrimitiveData) + id, 1u})[0].SimplifyScale = build.PrimitiveRanges[p].SimplifyScale;
            for (const auto member : members) {
                const auto group = build.Level0Groups[next];
                records[finest[next++]].GroupIndex = group_run.Offset + group;
                join(group, member);
            }
        }
        for (uint32_t g = 0u; g < group_links.size(); ++g) assert(group_links[g].MemberCount == build.Groups[g].ClusterCount);
        changes.push_back({mb.StoreId, std::views::iota(0u, buffers.Meshlets.HandleBound(mb.MeshletData)) | std::ranges::to<std::vector>()});
    }
    RefitLodNodes(r, chain, changes);
}
