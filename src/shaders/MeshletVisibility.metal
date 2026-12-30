#include "VisibilityCoverage.metal"
#include "gpu/MeshletVisibilityConstant.h"
constant bool MotionLayer [[function_constant(uint(MeshletVisibilityConstant::MotionLayer))]];

fragment uint MeshletVisibilityOpaqueFragment(uint primitive_id [[primitive_id]]) {
    return primitive_id;
}

struct SurfaceVisibility {
    uint Id [[color(0)]];
    float Depth [[depth(any)]];
};

fragment SurfaceVisibility MeshletVisibilityPrimitiveFragment(
    float4 position [[position]],
    uint primitive_id [[primitive_id]],
    bool front_facing [[front_facing]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &draw_pc [[buffer(BufferIndex_PushConstants)]]
) {
    // Raster-time coverage decodes IDs against the current draw's list.
    const VisibilityShadingPushConstants pc{
        .PrimitiveSlot = draw_pc.PrimitiveSlot,
        .InstanceSlot = draw_pc.InstanceSlot,
        .InstanceMapSlot = draw_pc.InstanceMapSlot,
        .MeshletSlot = draw_pc.MeshletSlot,
        .Payloads = draw_pc.Payloads,
        .VisibleMeshletSlot = draw_pc.VisibleMeshletSlot,
    };
    const Scene scene{bindless, view, theme, workspace};
    CoveredMeshletSlot(scene, pc, primitive_id, position, front_facing, draw_pc.VisibilityTransmission == 1u, false, false, true, draw_pc.VisibilityTransmission == 2u);
    return {primitive_id, position.z};
}

fragment SurfaceVisibility MeshletVisibilityLayerFragment(
    float4 position [[position]],
    uint primitive_id [[primitive_id]],
    bool front_facing [[front_facing]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &draw_pc [[buffer(BufferIndex_PushConstants)]]
) {
    const VisibilityShadingPushConstants pc{
        .PrimitiveSlot = draw_pc.PrimitiveSlot,
        .InstanceSlot = draw_pc.InstanceSlot,
        .InstanceMapSlot = draw_pc.InstanceMapSlot,
        .MeshletSlot = draw_pc.MeshletSlot,
        .Payloads = draw_pc.Payloads,
        .VisibleMeshletSlot = draw_pc.VisibleMeshletSlot,
    };
    const Scene scene{bindless, view, theme, workspace};
    CoveredMeshletSlot(scene, pc, primitive_id, position, front_facing, false, true, MotionLayer);
    return {primitive_id, position.z};
}
