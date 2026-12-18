#pragma once
#include "ArmatureDeform.metal"
#include "ConnectivityRead.metal"
#include "CornerNormalOffset.metal"
#include "MeshletShared.metal"
#include "MorphDeform.metal"
#include "SceneUBO.metal"
#include "TransformUtils.metal"
#include "Varyings.metal"
#include "gpu/CornerClassMode.h"

// Decode in the deformed corner frame to follow current local geometry.
inline float3 ApplyNormalOffset(const thread Scene &scene, DrawData draw, uint vertex_id, float3 normal, float2 offset) {
    const uint h = vertex_id;
    const ConnectivityView conn{scene.B, draw.Connectivity};
    const auto position = [&](uint corner) { return scene.GetLocalPosition(draw, scene.CornerVertex(draw, corner)); };
    return DecodeNormalOffset(offset, ComputeCornerFrame(normal, position(h), position(conn.Next(h)), position(conn.Previous(h))));
}

inline float3 CornerNormal(
    const thread Scene &scene, DrawData draw, uint vertex_id, uint idx, uint face_id,
    bool coarse, float3 coarse_normal
) {
    const bool authored = draw.MorphShadingAuthored != 0u || (draw.SkinGroups && draw.Skin.Slot != InvalidSlot && draw.SkinShadingAuthored);
    if (authored) {
        draw.VertexNormalNamespace = draw.FaceNormalNamespace = draw.SectorNamespace = draw.PositionNamespace = InvalidOffset;
    }
    const bool mixed = draw.CornerClassMode == uint(CornerClassMode::Mixed);
    const uint source_face = mixed ? scene.CornerFace(draw, vertex_id) : InvalidOffset;
    const bool flat = draw.CornerClassMode == uint(CornerClassMode::UniformFace) ||
        (mixed && BindlessBuffer(uchar, scene.B, scene.View.FaceSharpnessSlot)[scene.FaceAddress(draw, source_face)] != 0u);
    const uint root = mixed && !flat ? CornerSectorRoot(scene.B, draw.CornerSectors, vertex_id) : InvalidOffset;
    float3 normal;
    if (flat) {
        if (coarse) return coarse_normal; // Already computed from posed vertices.
        normal = scene.GetFaceNormal(draw, face_id);
    } else if (root == InvalidOffset) {
        normal = scene.GetVertexNormal(draw, idx);
    } else {
        const uint posed = PoseAttributeIndex(scene.B, scene.View.PosedSectorNodesSlot, draw.SectorNamespace, scene.CornerAddress(draw, root));
        normal = posed != InvalidOffset ?
            float3(BindlessBuffer(packed_float3, scene.B, scene.View.PosedSectorValuesSlot)[posed]) :
            float3(BindlessBuffer(NormalSector, scene.B, draw.NormalSectors.Slot)[draw.NormalSectors.Offset + root].Normal);
    }
    if (draw.CustomNormals.Slot != InvalidSlot) {
        const float2 offset = CustomNormalOffset(scene.B, draw.CustomNormals, vertex_id);
        if (offset.x >= 0.f) normal = ApplyNormalOffset(scene, draw, vertex_id, normal, offset);
    }
    // The glTF morphed normal is normalize(N0 + sum(w_t * NormalDelta_t)).
    if (draw.MorphShadingAuthored != 0u) {
        normal = NormalizeOrZero(normal + float3(scene.PosedMorphNormalDeltas(scene.View.PosedMorphNormalDeltaSlot)[PoseAttributeIndex(scene.B, scene.View.PosedMorphNormalNodesSlot, draw.MorphNormalNamespace, scene.VertexAddress(draw, idx))]));
    }
    return authored ? NormalizeOrZero(ApplyArmatureDeform<SkinVector::Normal>(scene, draw, normal, idx)) : normal;
}

// Fetch the vertex channels shared by raster and ray triangle hits.
// Material, selection and scale belong to the face or instance.
inline MeshVaryings TransformCorner(
    const thread Scene &scene, DrawData draw, uint corner, uint idx, uint uv_sets,
    bool flat = false, bool coarse = false, float3 coarse_normal = float3(0)
) {
    const auto world = MeshletWorld(scene, draw);
    const float3 world_pos = TransformPoint(world, scene.GetLocalPosition(draw, idx));
    float3 normal(0.f);
    if (!flat) {
        const uint face = coarse ? InvalidOffset : scene.CornerFace(draw, corner);
        normal = TransformNormal(world, CornerNormal(scene, draw, corner, idx, face, coarse, coarse_normal));
    }
    float4 world_tangent = float4(0, 0, 0, 1);
    if (uv_sets && draw.CornerTangent.Slot != InvalidSlot) {
        const float4 t = scene.CornerTangent(draw.CornerTangent, corner);
        if (dot(t.xyz, t.xyz) > 1e-8f) {
            if (!draw.SkinGroups && draw.MorphWeightsOffset == InvalidOffset) world_tangent = float4(normalize(TransformNormal(world, normalize(t.xyz))), t.w);
            else {
                const float3 tangent = world.Linear.Unpack() * ApplyArmatureDeform<SkinVector::Direction>(scene, draw, t.xyz, idx);
                world_tangent = float4(NormalizeOrZero(tangent - normal * dot(normal, tangent)), determinant(world.Linear.Unpack()) < 0 ? -t.w : t.w);
            }
        }
    }
    return {
        .Position = scene.ViewProj() * float4(world_pos, 1.0f),
        .WorldNormal = normal,
        .WorldPosition = world_pos,
        .TexCoord0 = uv_sets > 0u && draw.CornerUvs[0].Slot != InvalidSlot ? scene.CornerUv(draw.CornerUvs[0], corner) : float2(0),
        .TexCoord1 = uv_sets > 1u && draw.CornerUvs[1].Slot != InvalidSlot ? scene.CornerUv(draw.CornerUvs[1], corner) : float2(0),
        .TexCoord2 = uv_sets > 2u && draw.CornerUvs[2].Slot != InvalidSlot ? scene.CornerUv(draw.CornerUvs[2], corner) : float2(0),
        .TexCoord3 = uv_sets > 3u && draw.CornerUvs[3].Slot != InvalidSlot ? scene.CornerUv(draw.CornerUvs[3], corner) : float2(0),
        .VertexColor = draw.CornerColor.Slot != InvalidSlot ?
            scene.CornerColor(draw.CornerColor, corner) :
            float4(1.0f),
        .WorldTangent = world_tangent,
    };
}
