#pragma once
#include "EditSelection.metal"
#include "Frustum.metal"
#include "MeshletShared.metal"
#include "PyramidOcclusion.metal"
#include "TransformUtils.metal"
#include "gpu/SelectionAggregate.h"
#include "gpu/VertexBlockPushConstants.h"

constant uint VertexBlockLanes = MeshElementBlockSize / VertexBlockGroups;
constant uint VertexBlockSimdGroups = VertexBlockLanes / 32u;

struct VertexBlockLane {
    InstanceRecord Instance;
    DrawData Draw;
    uint ActiveVertex;
    // InvalidOffset marks an unused slot or culled block.
    uint VertexId;
};

// Whether the block's live positions, placed by the instance, can reach the view.
// A block without known bounds stays visible.
inline bool VertexBlockVisible(
    const thread Scene &scene, constant VertexBlockPushConstants &pc, uint block, Affine world, float margin
) {
    AABB bounds;
    if (pc.Boxes.Slot != InvalidSlot) bounds = BindlessBuffer(AABB, scene.B, pc.Boxes.Slot)[pc.Boxes.Offset + block];
    else if (pc.Leaves.Slot != InvalidSlot) bounds = BindlessBuffer(SelectionAggregate, scene.B, pc.Leaves.Slot)[pc.Leaves.Offset + block].Bounds;
        else return true;
    const OrientedBounds box = TransformBounds(bounds, world);
    if (!box.Valid) return true;
    if (!in_frustum(scene.ViewProj(), box.Center, box.Ax, box.Ay, box.Az)) return false;
    if (pc.MinDiameterPixels > 0.0f &&
        ProjectedDiameterPixels(scene, box.Center, length(box.Ax) + length(box.Ay) + length(box.Az)) < pc.MinDiameterPixels) return false;
    return pc.PyramidSamplerSlot == InvalidSlot ||
        !BoxPastPyramid(scene, pc.PyramidSamplerSlot, box.Center, box.Ax, box.Ay, box.Az, margin);
}

// Apply block visibility and live masks to each threadgroup's quarter block.
inline VertexBlockLane ResolveVertexBlockLane(
    const thread Scene &scene, constant VertexBlockPushConstants &pc, uint group, uint lane, float margin = 0.0f
) {
    const uint block = pc.FirstBlock + group / VertexBlockGroups;
    const InstanceRecord instance = scene.InstanceRecords(scene.View.InstanceRecordSlot)[pc.Instance];
    const MeshRecord mesh = scene.MeshRecords(scene.View.MeshRecordSlot)[instance.Mesh];
    const DrawData draw = ComposeDraw(mesh, instance, pc.Instance);
    uint visible = 0u;
    // An instance hidden in the view's scene shows none of its vertices.
    if (simd_is_first()) visible = (scene.InstanceState(draw) & InstancePrimaryHidden) == 0u && VertexBlockVisible(scene, pc, block, MeshletWorld(scene, draw), margin) ? 1u : 0u;
    visible = simd_broadcast_first(visible);
    const uint handle = block * MeshElementBlockSize + (group % VertexBlockGroups) * VertexBlockLanes + lane;
    const bool present = visible != 0u && MaskBit(BindlessBuffer(uint, scene.B, pc.LiveSlot), scene.VertexAddress(draw, handle)) &&
        !EditElementHidden(scene, draw, Element::Vertex, handle);
    return {instance, draw, mesh.Display.ActiveVertex, present ? handle : InvalidOffset};
}
