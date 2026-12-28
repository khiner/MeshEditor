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

#include "MeshLightGeometry.h"

kernel void MeshLightReduce(SCENE_ARGS, constant MeshLightBuild &job [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    device auto *raw = BindlessBufferMutable(float4, bindless, view.MeshLightSlot);
    device const auto *children = reinterpret_cast<device const MeshLightNode *>(raw + job.Children) + 4 * i;
    const uint n = min(4u, job.Count - i * 4u);
    reinterpret_cast<device MeshLightNode *>(raw + job.First)[i] = MeshLightCluster(children, n);
}

// Only normalized lights under a non-similarity need a second integral of the transformed triangles.
kernel void MeshLightPlace(SCENE_ARGS, constant MeshLightBuild &job [[buffer(1)]], uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const Scene scene{bindless, view, theme, workspace};
    device auto *raw = BindlessBufferMutable(float4, bindless, view.MeshLightSlot);
    const uint index = reinterpret_cast<device const uint *>(raw + job.Children)[i];
    device auto &header = reinterpret_cast<device MeshLightTree *>(raw)[index + 1];
    const auto record = MeshLightAt(scene, index);
    const auto slot = record.Instance.Transform;
    const auto world = scene.Model(slot);
    const float3x3 m = world.Linear.Unpack();
    const float a = dot(m[0], m[0]), b = dot(m[1], m[1]), c = dot(m[2], m[2]);
    const auto local = header.Count ? *reinterpret_cast<device const MeshLightNode *>(raw + header.Root) : MeshLightNode{};
    const float scale2 = LightScaleSquared(m);
    float area = local.Area * scale2;
    if (record.Source.Normalize && !(a == b && a == c && dot(m[0],m[1]) == 0 && dot(m[0],m[2]) == 0 && dot(m[1],m[2]) == 0)) {
        const auto draw = scene.InstanceDraw(slot);
        float sum = 0;
        for (uint t = lane; t < (header.Count >> (2 * header.Subdivision)); t += 32) {
            if (!LightTriangleLive(scene, draw, job.Live, t)) continue;
            const auto tri = LightTriangleOf(scene, draw, t);
            sum += TriangleArea(m * tri.E, m * tri.F);
        }
        area = simd_sum(sum);
    }
    if (lane == 0) {
        const float3 color = record.Source.Color;
        const float gain = max3(color.x, color.y, color.z) * record.Source.Intensity;
        const float weight = area > 0 && gain > 0 ? gain * local.Weight * (record.Source.Normalize ? 1.f / local.Area : scale2) : 0;
        header.Area = area;
        reinterpret_cast<device MeshLightNode *>(raw + job.First)[i] = {
            TransformPoint(world, local.Center), local.Radius * sqrt(scale2), weight, area, record.Instance.Receivers, uint(weight > 0)
        };
    }
}
