#pragma once
#include "BoneUtils.metal"
#include "MeshletResolve.metal"
#include "ScreenSpace.metal"
#include "Varyings.metal"

inline BoneSolidVaryings BoneSolidMeshVertexAt(const thread Scene &scene, DrawData draw, uint object_id, uint vertex_id) {
    const uint idx = scene.ExtrasVertex(draw, vertex_id);
    const Vertex vert = scene.Vertices(draw.VertexSlot)[scene.VertexAddress(draw, idx)];
    const Transform world = scene.Models(draw.ModelSlot)[draw.FirstInstance];

    const float4x4 M = trs_to_mat4(world);
    const float3 world_pos = (M * float4(float3(vert.Position), 1.0f)).xyz;
    const float3x3 M3 = float3x3(M[0].xyz, M[1].xyz, M[2].xyz);
    const float3 view_normal = scene.View.ViewRotation.Unpack() * normalize(M3 * scene.GetVertexNormal(draw, idx));

    const bool is_object_mode = scene.View.InteractionMode == InteractionMode::Object;
    const float3 bone_color = float3(scene.Theme.Colors.BoneSolid);
    const float3 hint_color = is_object_mode ? bone_color : bone_wire_color(scene, scene.InstanceState(draw));
    const float3 state_color = hint_color * hint_color * 0.1f; // Matches Blender's bone_hint_color_shade.

    const float3 light = normalize(float3(0.1f, 0.1f, 0.8f));
    const float fac = clamp(dot(view_normal, light) * 0.8f + 0.2f, 0.0f, 1.0f);
    const float alpha = scene.View.BoneXRay != 0u ? 0.6f : 1.0f;

    return {
        .Position = scene.ViewProj() * float4(world_pos, 1.0f),
        .Color = float4(mix(state_color, bone_color, fac * fac), alpha),
        .Inverted = int(dot(cross(M[0].xyz, M[1].xyz), M[2].xyz) < 0.0f),
        .ObjectId = object_id,
    };
}

using BoneSolidMeshOutput = metal::mesh<BoneSolidVaryings, void, 24u, 8u, metal::topology::triangle>;

[[mesh]] void BoneSolidMesh(
    BoneSolidMeshOutput output,
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threadgroup_position [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant MeshletDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc, threadgroup_position.x);
    if (!work.Valid) {
        if (thread_index == 0u) output.set_primitive_count(0u);
        return;
    }
    output.set_primitive_count(8u);
    if (thread_index >= 24u) return;

    output.set_vertex(thread_index, BoneSolidMeshVertexAt(scene, work.Draw, work.Instance.ObjectId, thread_index));
    output.set_index(thread_index, thread_index);
}

fragment OverlayTargetsDepth BoneSolidFragment(
    BoneSolidVaryings in [[stage_in]],
    bool front_facing [[front_facing]],
    constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]],
    constant ViewportThemeUbo &theme [[buffer(BufferIndex_ViewportTheme)]],
    constant WorkspaceLights &workspace [[buffer(BufferIndex_WorkspaceLights)]]
) {
    // The fill's depth sits behind its outline strokes, which reach this many pixels across it.
    const float stroke_reach = theme.EdgeWidth + 1.0f;
    const float depth = in.Position.z * (1.0f - DepthRounding) - stroke_reach * (abs(dfdx(in.Position.z)) + abs(dfdy(in.Position.z)));
    // Account for mirrored instances during manual backface culling.
    if ((in.Inverted == 1) == front_facing) discard_fragment();

    return {.Color = in.Color, .Depth = depth};
}
