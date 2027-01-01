#include "SelectionObjectQuery.metal"
#include "VisibilityCoverage.metal"
#include "gpu/VisibilitySelectionPushConstants.h"

// The outlined owner's object ID, or zero.
inline uint OutlinedObjectId(uint id, device const BindlessSet &bindless, constant SceneViewUBO &view, VisibilityShadingPushConstants pc) {
    if (id == VisibilityBackground) return 0u;
    const uint visible_index = (id >> uint(VisibilityId::TriangleBits)) & VisibilityIndexMask;
    const VisibleMeshlet visible = BindlessBuffer(VisibleMeshlet, bindless, pc.VisibleMeshletSlot)[visible_index];
    const uint slot = BindlessBuffer(uint, bindless, pc.InstanceMapSlot)[visible.Instance];
    device const MeshDisplay &display = SceneRow<MeshRecord>(bindless, view.MeshRecordSlot, view.SurfaceMeshes, visible.Mesh)->Display;
    const uint state = uint(BindlessBuffer(uchar, bindless, view.InstanceStateSlot)[slot]);
    const uint flags = InstanceFlags(display.Flags, display.PrimaryEditInstanceIndex, slot, state);
    return (flags & uint(MeshletInstanceFlag::Silhouette)) != 0u ? BindlessBuffer(InstanceRecord, bindless, pc.InstanceSlot)[slot].ObjectId : 0u;
}

// Writes each 2x2 block's nearest unoutlined depth to the occluder pyramid's first level.
kernel void OutlineOccluderSeedKernel(
    uint2 block [[thread_position_in_grid]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    texture2d<float, access::read> depth [[texture(1)]],
    texture2d<float, access::write> occluders [[texture(2)]],
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]],
    constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const uint2 extent{visibility.get_width(), visibility.get_height()};
    if (any(block * 2u >= extent)) return;
    float nearest = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        const uint2 pixel = block * 2u + uint2(i & 1u, i >> 1u);
        if (all(pixel < extent) && OutlinedObjectId(visibility.read(pixel).r, bindless, view, pc) == 0u) nearest = max(nearest, depth.read(pixel).r);
    }
    occluders.write(float4(nearest), block);
}

struct VisibilitySilhouetteTarget {
    float2 DepthObject [[color(0)]];
    float Depth [[depth(any)]];
};

fragment VisibilitySilhouetteTarget SilhouetteSeedFragment(
    float4 position [[position]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    texture2d<float, access::read> depth [[texture(1)]],
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]],
    constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const uint2 pixel = uint2(position.xy);
    const uint object_id = OutlinedObjectId(visibility.read(pixel).r, bindless, view, pc);
    if (object_id == 0u) discard_fragment();
    const float z = depth.read(pixel).r;
    return {{z, float(object_id)}, z};
}

fragment VisibilitySilhouetteTarget MeshletSilhouetteFragment(
    float4 position [[position]],
    uint primitive_id [[primitive_id]],
    bool front_facing [[front_facing]],
    SCENE_ARGS,
    constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const uint slot = CoveredMeshletSlot(Scene{bindless, view, theme, workspace}, pc, primitive_id, position, front_facing, false);
    return {{position.z, float(BindlessBuffer(InstanceRecord, bindless, pc.InstanceSlot)[slot].ObjectId)}, position.z};
}

// Decodes visibility IDs only within the host-provided pick or box rectangle.
kernel void VisibilityObjectSelectionKernel(
    uint2 gid [[thread_position_in_grid]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    texture2d<float, access::read> depth [[texture(1)]],
    SCENE_ARGS,
    constant VisibilitySelectionPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    if (any(gid >= pc.Extent)) return;
    const uint2 pixel = pc.Origin + gid;
    const uint sample = visibility.read(pixel).r;
    if (pc.Object.MaxId == 0u) {
        BindlessBufferMutable(float, bindless, pc.Object.BestKeySlot)[0] = sample == VisibilityBackground ? -1.f : depth.read(pixel).r;
        return;
    }
    const auto resolved = ResolveVisibilityPrimitive(sample, bindless, view, pc.Visibility);
    if (resolved.Valid) WriteObjectSelect(bindless, pc.Object, pixel, DepthRank(view, depth.read(pixel).r), resolved.Draw.FirstInstance + 1u);
}

// Depth testing is disabled: each overlapping object contributes its nearest raster hit.
fragment void MeshletObjectPickFragment(
    float4 position [[position]],
    uint primitive_id [[primitive_id]],
    bool front_facing [[front_facing]],
    SCENE_ARGS,
    constant VisibilitySelectionPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const uint slot = CoveredMeshletSlot(
        Scene{bindless, view, theme, workspace}, pc.Visibility, primitive_id, position, front_facing, false
    );
    WriteObjectSelect(bindless, pc.Object, uint2(position.xy), DepthRank(view, position.z), slot + 1u);
}
