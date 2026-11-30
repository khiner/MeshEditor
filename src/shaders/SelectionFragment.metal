#pragma once
#include "SelectionObjectQuery.metal"
#include "EdgeQuad.metal"
#include "gpu/ObjectSelectionPushConstants.h"

fragment void SelectionFragment(
    ObjectIdFragmentVaryings in [[stage_in]],
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]],
    constant ObjectSelectionPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    WriteObjectSelect(bindless, pc.Query, uint2(in.Position.xy), DepthRank(view, in.Position.z), in.ObjectId);
}

fragment void SelectionStrokeFragment(
    EdgeQuadVaryings in [[stage_in]],
    SCENE_ARGS,
    constant ObjectSelectionPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    ShadeEdgeQuad(in, scene, false, false);
    WriteObjectSelect(bindless, pc.Query, uint2(in.Position.xy), DepthRank(view, OverlayDepth(scene, in.Position.z)), in.ObjectId);
}
