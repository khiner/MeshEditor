#include "render/SurfaceQuery.h"
#include "mesh/Mesh.h"

#include <queue>

SurfacePoint ClosestSurfacePoint(const MeshStore &meshes, const MeshStore::Record &owner, vec3 point) {
    const auto &render = meshes.Render();
    const Mesh mesh{meshes, owner.StoreId};
    const auto vertices = mesh.VertexValues();
    const auto triangles = mesh.TriangleVertices();
    const auto triangle_ids = render.MeshletTriangleIds.Get(owner.MeshletTriangles.Values);
    const auto meshlets = render.Meshlets.Entries(owner.MeshletData);
    const auto nodes = render.LodNodes.Get(owner.LodNodes);
    const auto first_meshlet = TreeFirstItem(owner.LodNodes.Count);

    // Pair each tree position with its squared distance.
    std::priority_queue<std::pair<float, uint32_t>, std::vector<std::pair<float, uint32_t>>, std::greater<>> nearest;
    SurfacePoint best;
    float best_distance2 = std::numeric_limits<float>::max();
    uint32_t best_triangle = InvalidOffset;
    const auto add = [&](vec3 center, float radius, uint32_t position) {
        const float outside = std::max(Length(center - point) - radius, 0.f);
        if (outside * outside <= best_distance2) nearest.emplace(outside * outside, position);
    };
    const auto meshlet_at = [&](uint32_t position) -> const MeshletRecord & { return render.Meshlets.Get({Resolve<RenderBlockSize>(meshlets, ElementHandle{position - first_meshlet}).Value(), 1u})[0]; };
    if (!nodes.empty()) add(nodes[0].Center, nodes[0].Radius, 0u);
    while (!nearest.empty() && nearest.top().first <= best_distance2) {
        const auto position = nearest.top().second;
        nearest.pop();
        if (position >= first_meshlet) {
            const auto &cluster = meshlet_at(position);
            for (const auto triangle : triangle_ids.subspan(cluster.TriangleOffset, cluster.TriangleCount)) {
                const auto ids = triangles.TriangleAtHandle(triangle);
                const auto hit = ClosestPointOnTriangle(point, vertices[ids[0]].Position, vertices[ids[1]].Position, vertices[ids[2]].Position);
                const vec3 delta = hit.Position - point;
                const float value = Dot(delta, delta);
                if (value < best_distance2 || (value == best_distance2 && triangle < best_triangle)) {
                    best_distance2 = value;
                    best_triangle = triangle;
                    best = {ids, hit.Weights};
                }
            }
            continue;
        }
        for (uint32_t w = 0u; w < 2u; ++w) {
            for (auto bits = nodes[position].Live[w]; bits; bits &= bits - 1u) {
                const auto child = TreeFirstChild(position) + w * 32u + uint32_t(std::countr_zero(bits));
                if (child < first_meshlet) {
                    if (nodes[child].Finest) add(nodes[child].Center, nodes[child].Radius, child);
                } else if (const auto &cluster = meshlet_at(child); cluster.Topology == 0u && cluster.RefinedGroup == InvalidOffset) add(cluster.Center, cluster.Radius, child);
            }
        }
    }
    return best;
}
