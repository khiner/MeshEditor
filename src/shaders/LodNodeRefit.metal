#include "Bindless.metal"
#include "BoundsShared.metal"
#include "gpu/ClusterGroup.h"
#include "gpu/LodNode.h"
#include "gpu/LodNodeRefitJob.h"
#include "gpu/MeshletRecord.h"
#include "gpu/WideTree.h"

// A child's bounds, and those of the group it simplifies into for a meshlet.
struct RefitChild {
    float4 Sphere, Group;
    float Error;
    uint Finest;
    bool Live;
};

inline RefitChild ReadRefitChild(device const BindlessSet &b, LodNodeRefitJob job, uint child) {
    const uint first_meshlet = TreeFirstItem(job.NodeCount);
    if (child < first_meshlet) {
        if (child >= job.NodeCount) return {};
        const LodNode node = BindlessBuffer(LodNode, b, job.Nodes.Slot)[job.Nodes.Offset + child];
        const float4 sphere = float4(float3(node.Center), node.Radius);
        return {sphere, sphere, node.Error, node.Finest, any(node.Live != 0u)};
    }
    const uint handle = child - first_meshlet, address = job.FirstMeshlet + handle;
    if (handle >= job.MeshletCount || !(BindlessBuffer(uint, b, job.MeshletLiveSlot)[address / RenderBlockSize] >> (address % RenderBlockSize) & 1u)) return {};
    const MeshletRecord meshlet = BindlessBuffer(MeshletRecord, b, job.MeshletSlot)[address];
    const float4 sphere = float4(float3(meshlet.Center), meshlet.Radius);
    const uint finest = meshlet.RefinedGroup == InvalidOffset;
    if (meshlet.GroupIndex == InvalidOffset) return {sphere, sphere, INFINITY, finest, true};
    const ClusterGroup group = BindlessBuffer(ClusterGroup, b, job.GroupSlot)[job.FirstGroup + meshlet.GroupIndex];
    return {sphere, float4(float3(group.Center), group.Radius), group.Error, finest, true};
}

// One SIMD group reads two children per lane.
kernel void LodNodeRefit(JOB_TABLE_ARGS(LodNodeRefitJob)) {
    const LodNodeRefitJob job = jobs[group];
    RefitChild children[2];
    float3 lo = AabbEmptyMin, hi = AabbEmptyMax;
    float error = 0.f;
    uint finest = 0u;
    uint2 live = 0u;
    for (uint i = 0u; i < 2u; ++i) {
        const RefitChild child = children[i] = ReadRefitChild(b, job, TreeFirstChild(job.Node) + i * 32u + lane);
        if (!child.Live) continue;
        lo = min(lo, min(child.Sphere.xyz - child.Sphere.w, child.Group.xyz - child.Group.w));
        hi = max(hi, max(child.Sphere.xyz + child.Sphere.w, child.Group.xyz + child.Group.w));
        error = max(error, child.Error);
        finest |= child.Finest;
        live[i] = 1u << lane;
    }
    live = simd_or(live);
    LodNode node{};
    if (any(live != 0u)) {
        node.Live = live;
        node.Finest = simd_or(finest);
        // Rounding slack keeps a node from pruning a meshlet that exceeds the projected-error budget.
        constexpr float Slack = 1.f + 1e-5f;
        node.Error = simd_max(error) * Slack;
        const float3 center = (simd_min(lo) + simd_max(hi)) * 0.5f;
        float radius = 0.f;
        for (thread const RefitChild &child : children) {
            if (child.Live) radius = max(radius, max(distance(center, child.Sphere.xyz) + child.Sphere.w, distance(center, child.Group.xyz) + child.Group.w));
        }
        node.Center = packed_float3(center);
        node.Radius = simd_max(radius) * Slack;
    }
    if (lane == 0u) BindlessBufferMutable(LodNode, b, job.Nodes.Slot)[job.Nodes.Offset + job.Node] = node;
}
