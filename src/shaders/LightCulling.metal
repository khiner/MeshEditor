#pragma METAL fp math_mode(relaxed)
// EEVEE tile bitmasks, one 32-lane Metal SIMD group per word.
#include "AreaLight.h"
#include "LightCullingLib.h"

kernel void LightCull(device const BindlessSet &bindless [[buffer(0)]], device uint *words [[buffer(1)]], constant SceneViewUBO &view [[buffer(2)]], uint index [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint words_per_tile = (view.DomeStart + 31u) / 32u;
    if (words_per_tile == 0u) return;
    const uint tiles_x = (uint(view.ViewportSize.x) + LightTileSize - 1u) / LightTileSize;
    const uint tiles_y = (uint(view.ViewportSize.y) + LightTileSize - 1u) / LightTileSize;
    const uint word = index / 32u, tile_index = word / words_per_tile;
    if (tile_index >= tiles_x * tiles_y) return;
    const uint light_index = (word % words_per_tile) * 32u + lane;
    bool visible = false;
    if (light_index < view.DomeStart) {
        const auto light = LightAt(bindless, view, light_index);
        visible = true;
        if (light.Source.Type != LightType::Directional && light.Source.Range > 0.0f && isfinite(light.Source.Range)) {
            const auto transform = BindlessBuffer(Affine, bindless, view.ModelSlot)[light.Instance.Transform];
            visible = LightSphereInTile(float3(transform.P), light.Source.Range, view.ViewProj.Unpack(), uint2(tile_index % tiles_x, tile_index / tiles_x), float2(view.ViewportSize));
        }
    }
    const uint mask = uint((simd_vote::vote_t)simd_ballot(visible));
    if (lane == 0u) words[word] = mask;
}

kernel void LightPrepare(device const BindlessSet &bindless [[buffer(0)]], device PreparedAreaLight *prepared [[buffer(1)]], constant SceneViewUBO &view [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    if (index >= view.LightCount) return;
    const auto light = LightAt(bindless, view, index);
    if (!IsAreaLight(light.Source.Type) && !light.Source.Sampled) {
        prepared[index] = {};
        return;
    }
    const auto world = BindlessBuffer(Affine, bindless, view.ModelSlot)[light.Instance.Transform];
    prepared[index] = PrepareAreaLight(light, world, index);
}
