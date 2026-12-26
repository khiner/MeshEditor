#pragma once
// Draw a wire box around each brick and tile of a volume.
#include "BoxWire.metal"
#include "LineQuad.metal"
#include "SceneUBO.metal"
#include "gpu/VolumeDraw.h"

constant uint VolumeGroupBoxes = 4u, VolumeGroupLines = VolumeGroupBoxes * 12u;
using VolumeBricksOutput = metal::mesh<EdgeQuadVaryings, void, VolumeGroupLines * 4u, VolumeGroupLines * 2u, metal::topology::triangle>;

[[mesh]] void VolumeBricksMesh(
    VolumeBricksOutput output, SCENE_ARGS, constant VolumeBricksPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    uint thread_index [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]
) {
    const Scene scene{bindless, view, theme, workspace};
    device const VolumeLattice &lattice = BindlessBuffer(VolumeLattice, bindless, pc.Store.Lattices)[pc.Lattice];
    const uint first = (pc.FirstGroup + group.x) * VolumeGroupBoxes, count = min(lattice.BrickCount + lattice.TileCount - first, VolumeGroupBoxes);
    output.set_primitive_count(count * 24u);
    if (thread_index >= count * 12u) return;
    const uint box = first + thread_index / 12u, line = thread_index % 12u;
    const bool brick = box < lattice.BrickCount;
    device const int *corner = reinterpret_cast<device const int *>(BindlessBuffer(uint, bindless, pc.Store.Index)) + (brick ? lattice.Bricks + 3u * box : lattice.Tiles + sizeof(VolumeTile) / sizeof(uint) * (box - lattice.BrickCount));
    // Voxels extend half a voxel around their centers.
    const float3 low = float3(corner[0], corner[1], corner[2]) - .5f;
    const float side = brick ? 8.f : float(corner[3]);
    const auto model = scene.Model(pc.Instance);
    const auto clip = [&](uint end) {
        const uint c = BoxEdgeCorners[line * 2u + end];
        const float3 voxel = low + side * float3(c & 1u, c >> 1u & 1u, c >> 2u & 1u);
        return scene.ViewProj() * float4(TransformPoint(model, TransformPoint(pc.ObjectFromVoxel, voxel)), 1.f);
    };
    const uint state = uint(scene.InstanceStates(view.InstanceStateSlot)[pc.Instance]);
    EmitStroke(output, thread_index, scene, clip(0u), clip(1u), scene.ObjectSelectionColor(state, WireBaseColor(scene)), true);
}
