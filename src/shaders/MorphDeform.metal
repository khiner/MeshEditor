#pragma once
#include "ArmatureDeform.metal"

// Each captured pose carries its own active layer list and count.
template<bool Shading = false, typename SetT>
inline float3 DeformPoint(const thread SceneT<SetT> &scene, DrawData draw, float3 p, uint vertex_index, thread float3 &normal_delta) {
    if (draw.Morph.Slot != InvalidSlot && draw.MorphWeightsOffset != InvalidOffset) {
        device const float *entries = scene.MorphWeights(scene.View.MorphWeightsSlot) + draw.MorphWeightsOffset;
        const uint count = as_type<uint>(entries[0]);
        for (uint i = 0; i < count; ++i) {
            const uint layer = as_type<uint>(entries[1 + 2 * i]);
            const float w = entries[2 + 2 * i];
            const auto target = scene.MorphTargets(draw.Morph.Slot)[LayerEntryIndex(draw.Morph, vertex_index, layer, draw.MorphTargetCount)];
            p += w * float3(target.PositionDelta);
            if (Shading && draw.MorphShadingAuthored) normal_delta += w * float3(target.NormalDelta);
        }
    }
    return ApplyArmatureDeform(scene, draw, p, vertex_index);
}
