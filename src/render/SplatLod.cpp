#include "render/SplatLod.h"

#include "Parallel.h"
#include "gpu/SplatLayers.h"
#include "mesh/ScratchChunks.h"

namespace {
constexpr uint32_t ClusterSplats{16u};
// Members of a group, which each coarser level halves
constexpr uint32_t GroupMembers{8u};

struct LodSplat {
    uint32_t Splat;
    float Scale; // Over the scale of the original
    float Weight; // Opacity times surface area
    float Error; // Length in mesh space
};

float SurfaceArea(vec3 s) {
    constexpr float P{1.6f};
    const vec3 powers{std::pow(s.x, P), std::pow(s.y, P), std::pow(s.z, P)};
    return std::pow((powers.x * powers.y + powers.y * powers.z + powers.z * powers.x) / 3.f, 1.f / P);
}

struct LodCluster {
    Range Splats;
    uint32_t Refined; // The group that this cluster simplifies
};
struct LodGroup {
    std::span<const LodCluster> Members;
    Range Splats, Coarse; // In this level and the next one
};

struct Sphere {
    vec3 Center;
    float Radius;
};
template<class Center> Sphere Enclosing(uint32_t count, Center &&center, auto &&radius) {
    vec3 low{std::numeric_limits<float>::max()}, high{std::numeric_limits<float>::lowest()};
    for (uint32_t i = 0u; i < count; ++i) low = Min(low, center(i)), high = Max(high, center(i));
    Sphere sphere{.5f * (low + high), 0.f};
    for (uint32_t i = 0u; i < count; ++i) sphere.Radius = std::max(sphere.Radius, Length(center(i) - sphere.Center) + radius(i));
    return sphere;
}
} // namespace

ClusterLodBuild BuildSplatLod(const MeshStore &meshes, const MeshStore::Record &record, std::span<const LodPrimitive> primitives) {
    const auto &render = meshes.Render();
    const auto id = record.StoreId;
    const auto vertices = meshes.GetHandleValues(id, MeshStore::ElementDomain::Vertex, meshes.Arenas().Vertices);
    const auto scales = meshes.VertexAttribute<vec3>(id, ScaleName);
    const auto opacities = meshes.VertexAttribute<float>(id, OpacityName);
    const auto position = [&](const LodSplat &s) { return vertices[s.Splat].Position; };
    const auto handles = render.MeshletVertexCorners.Get(record.MeshletVertices.Values);
    const auto meshlets = render.Meshlets.Base(record.MeshletData);

    ClusterLodBuild build;
    build.Level0Groups.resize(record.Level0Count);
    for (uint32_t p = 0u, first_finest = 0u; p < primitives.size(); first_finest += uint32_t(primitives[p++].Meshlets.size())) {
        const auto &finest = primitives[p].Meshlets;
        const auto first_cluster = uint32_t(build.Clusters.size()), first_group = uint32_t(build.Groups.size());
        std::vector<LodCluster> clusters;
        uint32_t count = 0u;
        for (const auto meshlet : finest) {
            const auto n = render.Meshlets.Get({meshlets + meshlet, 1u})[0].VertexCount;
            clusters.push_back({{count, n}, ClusterLodInvalid});
            count += n;
        }
        std::vector<LodSplat> splats(count);
        ParallelEach(finest.size(), [&](size_t c) {
            const auto source = handles.subspan(render.Meshlets.Get({meshlets + finest[c], 1u})[0].VertexOffset);
            for (uint32_t i = 0u; i < clusters[c].Splats.Count; ++i) {
                const auto splat = source[i];
                splats[clusters[c].Splats.Offset + i] = {splat, 1.f, std::clamp(opacities.GetOr(splat, 1.f), 0.f, 1.f) * SurfaceArea(scales[splat]), 0.f};
            }
        });
        // Each pass groups the clusters of one level and makes the clusters of the next.
        for (auto level_first = ClusterLodInvalid;; ++build.LevelCount) {
            const bool last = clusters.size() == 1u, original = level_first == ClusterLodInvalid;
            const auto first_level_group = uint32_t(build.Groups.size());
            std::vector<LodGroup> groups;
            std::vector<LodCluster> coarser;
            uint32_t coarse_count = 0u;
            for (uint32_t first = 0u; first < clusters.size(); first += GroupMembers) {
                const auto id = uint32_t(build.Groups.size());
                const auto members = std::span{clusters}.subspan(first, std::min<size_t>(GroupMembers, clusters.size() - first));
                const auto begin = members.front().Splats.Offset, held = members.back().Splats.Offset + members.back().Splats.Count - begin;
                const auto half = last ? 0u : (held + 1u) / 2u;
                groups.push_back({members, {begin, held}, {coarse_count, half}});
                build.Groups.push_back({.FirstCluster = uint32_t(build.GroupClusters.size()), .ClusterCount = uint32_t(members.size()), .Primitive = p});
                for (uint32_t cluster = first; cluster < first + members.size(); ++cluster) {
                    (original ? build.Level0Groups[first_finest + cluster] : build.Clusters[level_first + cluster].GroupIndex) = id;
                    build.GroupClusters.push_back(original ? first_finest + cluster : build.Level0Count() + level_first + cluster);
                }
                for (uint32_t i = 0u; i < half; i += ClusterSplats) coarser.push_back({{coarse_count + i, std::min(ClusterSplats, half - i)}, id});
                coarse_count += half;
            }
            std::vector<LodSplat> coarse(coarse_count);
            ParallelEach(groups.size(), [&](size_t g) {
                const auto &[members, fine, halved] = groups[g];
                const auto from = std::span{splats}.subspan(fine.Offset, fine.Count);
                auto &group = build.Groups[first_level_group + g];
                float error = 0.f, squares = 0.f;
                const auto sphere = [&] {
                    if (original) return Enclosing(fine.Count, [&](uint32_t i) { return position(from[i]); }, [](uint32_t) { return 0.f; });
                    // A group contains the groups that its members simplify.
                    const auto refined = [&](uint32_t m) -> const ClusterLodGroup & { return build.Groups[members[m].Refined]; };
                    for (uint32_t m = 0u; m < members.size(); ++m) error = std::max(error, refined(m).Error);
                    return Enclosing(uint32_t(members.size()), [&](uint32_t m) { return refined(m).Center; }, [&](uint32_t m) { return refined(m).Radius; });
                }();
                group.Center = sphere.Center, group.Radius = sphere.Radius;
                for (uint32_t i = 0u; i < halved.Count; ++i) {
                    const auto &a = from[2u * i];
                    const auto &b = from[std::min(2u * i + 1u, fine.Count - 1u)];
                    auto &kept = coarse[halved.Offset + i] = a.Weight >= b.Weight ? a : b;
                    if (&a != &b) {
                        const float total = a.Weight + b.Weight, most = std::max(a.Weight, b.Weight);
                        const float share = total > 0.f ? 2.f * std::sqrt(a.Weight * b.Weight) / total : 0.f;
                        const float growth = most > 0.f ? total / most : 1.f;
                        kept.Scale *= std::sqrt(growth);
                        kept.Weight *= growth;
                        kept.Error = std::max({a.Error, b.Error, share * Length(position(a) - position(b))});
                    }
                    squares += kept.Error * kept.Error;
                }
                group.Error = last ? std::numeric_limits<float>::max() : std::max(error, std::sqrt(squares / float(halved.Count)));
            });
            if (last) break;
            level_first = uint32_t(build.Clusters.size());
            const auto first_value = uint32_t(build.VertexCorners.size());
            build.Clusters.resize(level_first + coarser.size());
            build.VertexCorners.resize(first_value + coarse.size());
            build.SplatScales.resize(first_value + coarse.size());
            ParallelEach(coarser.size(), [&](size_t c) {
                const auto [held, refined] = coarser[c];
                const auto from = std::span{coarse}.subspan(held.Offset, held.Count);
                const auto sphere = Enclosing(held.Count, [&](uint32_t i) { return position(from[i]); }, [&](uint32_t i) {
                    const auto s = scales[from[i].Splat];
                    return SplatExtent * from[i].Scale * std::max({s.x, s.y, s.z}); });
                build.Clusters[level_first + c] = {
                    .VertexOffset = first_value + held.Offset,
                    .VertexCount = held.Count,
                    .TriangleCount = held.Count,
                    .Primitive = p,
                    .ConeAxisCutoff = 127u << 24u,
                    .Center = sphere.Center,
                    .Radius = sphere.Radius,
                    .RefinedGroup = refined,
                };
                for (uint32_t i = 0u; i < held.Count; ++i) {
                    build.VertexCorners[first_value + held.Offset + i] = from[i].Splat;
                    build.SplatScales[first_value + held.Offset + i] = from[i].Scale;
                }
            });
            splats = std::move(coarse);
            clusters = std::move(coarser);
        }
        build.PrimitiveRanges.push_back({first_cluster, uint32_t(build.Clusters.size()) - first_cluster, first_group, uint32_t(build.Groups.size()) - first_group});
    }
    return build;
}
