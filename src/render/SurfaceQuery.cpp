#include "render/SurfaceQuery.h"
#include "mesh/Mesh.h"

#include <queue>

SurfacePoint ClosestSurfacePoint(const MeshStore &meshes, const MeshStore::Record &owner, vec3 point) {
    const auto &render = meshes.Render();
    const Mesh mesh{meshes, owner.StoreId};
    const auto vertices = mesh.VertexValues();
    const auto triangles = mesh.TriangleVertices();
    const auto triangle_ids = render.MeshletTriangleIds.Get(owner.MeshletTriangles.Values);
    const auto meshlets = render.Meshlets.Entries(owner.MeshletData), nodes = render.LodNodes.Entries(owner.NodeData);

    struct Candidate {
        float Distance2;
        uint32_t Id;
        bool Cluster;
        bool operator>(const Candidate &other) const { return Distance2 > other.Distance2; }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> nearest;
    SurfacePoint best;
    float best_distance2 = std::numeric_limits<float>::max();
    uint32_t best_triangle = InvalidOffset;
    const auto add = [&](vec3 center, float radius, uint32_t id, bool cluster) {
        const float outside = std::max(Length(center - point) - radius, 0.f);
        if (outside * outside <= best_distance2) nearest.push({outside * outside, id, cluster});
    };
    const auto add_cluster = [&](uint32_t id, const MeshletRecord &cluster) {
        if (cluster.Topology == 0u && cluster.RefinedGroup == InvalidOffset) add(cluster.Center, cluster.Radius, id, true);
    };
    // Node bounds omit moves since the last coarse refit, so add moved clusters directly.
    render.Meshlets.ForEachBlock(owner.MeshletData, [&](uint32_t b, const MeshElementBlock &block) {
        for (auto bits = render.PositionDirty.Get({b, 1u})[0] & block.Live[0]; bits; bits &= bits - 1u) {
            const auto slot = uint32_t(std::countr_zero(bits));
            add_cluster(block.Local * RenderBlockSize + slot, render.Meshlets.Get({b * RenderBlockSize + slot, 1u})[0]);
        }
    });
    // Enter every root because a root built without coarse levels has no bounds.
    meshes.ForEachPrimitive(owner, [&](ElementHandle, const PrimitiveRecord &primitive) {
        if (primitive.Topology == 0u && primitive.LodRootNode != InvalidOffset) nearest.push({0.f, primitive.LodRootNode, false});
    });
    while (!nearest.empty() && nearest.top().Distance2 <= best_distance2) {
        const auto [distance2, id, is_cluster] = nearest.top();
        nearest.pop();
        if (is_cluster) {
            const auto &cluster = render.Meshlets.Get({Resolve<RenderBlockSize>(meshlets, ElementHandle{id}).Value(), 1u})[0];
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
        const auto node = render.LodNodes.Get({Resolve<RenderBlockSize>(nodes, ElementHandle{id}).Value(), 1u})[0];
        for (uint32_t c = 0u; c < node.ChildCount; ++c) {
            const auto &child = render.LodNodes.Get({Resolve<RenderBlockSize>(nodes, ElementHandle{node.ChildOffset + c}).Value(), 1u})[0];
            if (child.MeshletCount) add(child.Center, child.Radius, node.ChildOffset + c, false);
        }
        if (node.ChildCount) continue;
        meshes.ForEachLodMember(owner, node, [&](uint32_t cluster) {
            const auto address = Resolve<RenderBlockSize>(meshlets, ElementHandle{cluster});
            if (!MaskHas(render.PositionDirty, address)) add_cluster(cluster, render.Meshlets.Get({address.Value(), 1u})[0]);
        });
    }
    return best;
}
