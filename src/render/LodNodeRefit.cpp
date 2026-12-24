#include "render/LodNodeRefit.h"
#include "Profile.h"
#include "SortUnique.h"
#include "gpu/LodNodeRefitJob.h"
#include "gpu/WideTree.h"
#include "mesh/MeshPipelines.h"
#include "metal/Dispatch.h"
#include "state/Registry.h"

void RefitLodNodes(state::Registry &r, mtl::ComputeChain &chain, std::span<const LodNodeChange> changes) {
    const profile::CpuScope scope{"RefitLodNodes"};
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    // Batch nodes by height above the meshlets, since each reads its children.
    std::vector<std::vector<LodNodeRefitJob>> heights;
    std::vector<uint32_t> written;
    for (const auto &[id, meshlets] : changes) {
        const auto &owner = meshes.Get(id);
        const auto bound = render.Meshlets.HandleBound(owner.MeshletData);
        const bool outgrown = TreeNodeCount(bound) > owner.LodNodes.Count;
        if (outgrown) render.LodNodes.Update(meshes.WriteRecord(id).LodNodes, std::vector<LodNode>(TreeNodeCount(std::bit_ceil(bound))));
        const auto count = owner.LodNodes.Count, first = TreeFirstItem(count);
        std::vector<uint32_t> nodes;
        if (outgrown) nodes.assign_range(std::views::iota(TreeParent(first), count));
        else {
            for (const auto meshlet : meshlets) {
                if (const auto node = TreeParent(first + meshlet); nodes.empty() || nodes.back() != node) nodes.push_back(node);
            }
        }
        for (uint32_t height = 0u; !nodes.empty(); ++height) {
            SortUnique(nodes);
            if (height == heights.size()) heights.emplace_back();
            for (const auto node : nodes) {
                written.push_back(owner.LodNodes.Offset + node);
                heights[height].push_back({
                    .Node = node,
                    .Nodes = {render.LodNodes.Buffer.Slot, owner.LodNodes.Offset},
                    .NodeCount = count,
                    .MeshletCount = bound,
                    .FirstMeshlet = render.Meshlets.Base(owner.MeshletData),
                    .FirstGroup = render.ClusterGroups.Base(owner.GroupData),
                    .MeshletLiveSlot = render.Meshlets.Live.Buffer.Slot,
                    .MeshletSlot = render.Meshlets.Buffer.Slot,
                    .GroupSlot = render.ClusterGroups.Buffer.Slot,
                });
            }
            if (nodes.back() == 0u) break;
            for (auto &node : nodes) node = TreeParent(node);
        }
    }
    render.LodNodes.Buffer.CaptureWriteElements(written, sizeof(LodNode));
    profile::RecordCounter("LodNodesRefit", written.size());
    // Each node takes one SIMD group.
    for (const auto &jobs : heights) mtl::GatherPass(chain, GetMeshPipelines(r)[MeshPass::LodNodeRefit], std::span{jobs}, std::vector<uint32_t>(jobs.size(), 1u), 32u);
}
