#include "render/LodNodeRefit.h"
#include "Profile.h"
#include "SortUnique.h"
#include "gpu/WideTree.h"
#include "mesh/MeshPipelines.h"
#include "metal/Dispatch.h"
#include "state/Registry.h"

void LodNodeRefits::Add(LodNodeRefitJob tree, uint32_t first, uint32_t last) {
    for (uint32_t level = 0;; ++level) {
        if (level == Levels.size()) Levels.emplace_back();
        auto &jobs = Levels[level];
        if (!jobs.empty() && jobs.back().Nodes.Offset == tree.Nodes.Offset && jobs.back().Node == first) ++first;
        if (first > last) return;
        for (auto i = first; i <= last; ++i) {
            tree.Node = i;
            jobs.push_back(tree);
            if (Written) Written->push_back(tree.Nodes.Offset + i);
        }
        if (!first) return;
        // A smaller cut can leave live bits in unused slots at every level.
        tree.ChildEnd = TreeParent(tree.ChildEnd - 1u) + 1u;
        first = TreeParent(first);
        last = TreeParent(last);
    }
}

void LodNodeRefits::Encode(mtl::ComputeChain &chain, const MeshPipelines &pipelines) const {
    // Each node takes one SIMD group and reads only the previous level.
    for (const auto &jobs : Levels)
        mtl::GatherPass(chain, pipelines[MeshPass::LodNodeRefit], std::span{jobs}, std::vector<uint32_t>(jobs.size(), 1u), 32u);
}

void RefitLodNodes(state::Registry &r, mtl::ComputeChain &chain, std::span<const LodNodeChange> changes) {
    const profile::CpuScope scope{"RefitLodNodes"};
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    std::vector<uint32_t> written;
    LodNodeRefits refits{.Written = &written};
    for (const auto &[id, meshlets] : changes) {
        const auto &owner = meshes.Get(id);
        const auto bound = render.Meshlets.HandleBound(owner.MeshletData);
        const bool outgrown = TreeNodeCount(bound) > owner.LodNodes.Count;
        if (outgrown) render.LodNodes.Update(meshes.WriteRecord(id).LodNodes, std::vector<LodNode>(TreeNodeCount(std::bit_ceil(bound))));
        const auto count = owner.LodNodes.Count, first = TreeFirstItem(count);
        const LodNodeRefitJob tree{
            .Nodes = {render.LodNodes.Buffer.Slot, owner.LodNodes.Offset},
            .FirstItem = first,
            .ChildEnd = first + bound,
            .FirstMeshlet = render.Meshlets.Base(owner.MeshletData),
            .FirstGroup = render.ClusterGroups.Base(owner.GroupData),
            .MeshletLiveSlot = render.Meshlets.Live.Buffer.Slot,
            .MeshletSlot = render.Meshlets.Buffer.Slot,
            .GroupSlot = render.ClusterGroups.Buffer.Slot,
        };
        if (outgrown) refits.Add(tree, TreeParent(first), count - 1);
        else {
            std::vector<uint32_t> nodes;
            for (auto meshlet : meshlets)
                if (const auto node = TreeParent(first + meshlet); nodes.empty() || nodes.back() != node) nodes.push_back(node);
            SortUnique(nodes);
            for (auto node : nodes) refits.Add(tree, node, node);
        }
    }
    render.LodNodes.Buffer.CaptureWriteElements(written, sizeof(LodNode));
    profile::RecordCounter("LodNodesRefit", written.size());
    if (!refits.Levels.empty()) refits.Encode(chain, GetMeshPipelines(r));
}
