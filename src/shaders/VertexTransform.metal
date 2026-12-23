#pragma once
#include "ConnectivityRead.metal"
#include "CornerNormalOffset.metal"
#include "MeshletShared.metal"
#include "MorphDeform.metal"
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
        draw.FirstNormalBlock = draw.FirstPositionBlock = InvalidOffset;
    }
    const bool mixed = draw.CornerClassMode == uint(CornerClassMode::Mixed);
    const uint source_face = mixed ? scene.CornerFace(draw, vertex_id) : InvalidOffset;
    const bool flat = draw.CornerClassMode == uint(CornerClassMode::UniformFace) ||
        (mixed && LayerBit(scene.B, draw.SharpFaces, source_face));
    const uint root = mixed && !flat ? CornerSectorRoot(scene.B, draw.CornerSectors, vertex_id) : InvalidOffset;
    float3 normal;
    if (flat) {
        if (coarse) return coarse_normal; // Already computed from posed vertices.
        normal = scene.GetFaceNormal(draw, face_id);
    } else if (root == InvalidOffset) {
        normal = scene.GetVertexNormal(draw, idx);
    } else {
        normal = draw.FirstNormalBlock != InvalidOffset ?
            scene.PosedNormal(scene.View.CornerPlacesSlot, draw.FirstNormalBlock, scene.CornerAddress(draw, root)) :
            float3(BindlessBuffer(NormalSector, scene.B, draw.NormalSectors.Slot)[draw.NormalSectors.Offset + root].Normal);
    }
    if (draw.CustomNormals.Slot != InvalidSlot) {
        const float2 offset = CustomNormalOffset(scene.B, draw.CustomNormals, vertex_id);
        if (offset.x >= 0.f) normal = ApplyNormalOffset(scene, draw, vertex_id, normal, offset);
    }
    // The glTF morphed normal is normalize(N0 + sum(w_t * NormalDelta_t)).
    if (draw.MorphShadingAuthored != 0u) {
        normal = NormalizeOrZero(normal + scene.PosedNormal(scene.View.VertexPlacesSlot, draw.FirstMorphNormalBlock, scene.VertexAddress(draw, idx)));
    }
    return authored ? NormalizeOrZero(ApplyArmatureDeform<SkinVector::Normal>(scene, draw, normal, idx)) : normal;
}

// Fetch the position, normal and tangent shared by raster and ray triangle hits. Pass no tangents to leave the frame to its default.
// Material, selection and scale belong to the face or instance.
inline MeshVaryings TransformCorner(
    const thread Scene &scene, DrawData draw, uint corner, uint idx, OpAttributeRef tangents,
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
    if (Held(tangents)) {
        const float4 t = scene.TangentAt(draw, tangents, corner);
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
        .WorldTangent = world_tangent,
    };
}
