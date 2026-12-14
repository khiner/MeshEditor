#pragma once
// Metal matches shared vertex-fragment fields by `user` name and permits fragment-stage subsets.
#include "ScreenSpace.metal"

struct MeshVaryings {
    float4 Position;
    float3 WorldNormal;
    float3 FlatWorldNormal;
    float3 WorldPosition;
    float4 Color;
    uint FaceOverlayFlags;
    float2 TexCoord0;
    float2 TexCoord1;
    float2 TexCoord2;
    float2 TexCoord3;
    uint MaterialIndex;
    float4 VertexColor;
    float4 WorldTangent;
    float WorldScale;
};

inline float3 ShadingWorldNormal(const thread MeshVaryings &v) {
    return (v.FaceOverlayFlags & 4u) != 0u ? v.FlatWorldNormal : v.WorldNormal;
}

struct MeshletPositionVaryings {
    float4 Position [[position]];
};

struct MeshletVisibilityPrimitiveVaryings {
    uint Id [[primitive_id]];
};

struct QuadVaryings {
    float4 Position [[position]];
    float2 TexCoord [[user(TexCoord)]];
};

struct NdcVaryings {
    float4 Position [[position]];
    float2 Ndc [[user(Ndc)]];
};

struct GridVaryings {
    float4 Position [[position]];
};

// A pick ID is the instance slot plus one, and zero for a primitive no pick reports.
struct PickIdFragmentVaryings {
    float4 Position [[position]];
    uint PickId [[user(PickId)]] [[flat]];
};

struct PointVaryings {
    float4 Position [[position]];
    float PointSize [[point_size]];
    float4 Color [[user(Color)]];
};

struct EdgeQuadVaryings {
    float4 Position [[position]];
    float2 EdgeCoord [[user(EdgeCoord)]] [[center_no_perspective]];
    float EdgeLength [[user(EdgeLength)]] [[flat]];
    uint PickId [[user(PickId)]] [[flat]];
    float4 Color [[user(Color)]];
    float4 OuterColor [[user(OuterColor)]] [[flat]];
};

// Bone-fill output includes the winding sign for mirrored-instance culling.
struct BoneSolidVaryings {
    float4 Position [[position]];
    float4 Color [[user(Color)]];
    int Inverted [[user(Inverted)]] [[flat]];
    uint PickId [[user(PickId)]] [[flat]];
};

struct BoneSphereVaryings {
    float4 Position [[position]];
    float3 SphereCenter [[user(SphereCenter)]] [[flat]];
    uint PickId [[user(PickId)]] [[flat]];
    float3 ViewPos [[user(ViewPos)]];
    float4 BoneColor [[user(BoneColor)]] [[flat]];
    float4 StateColor [[user(StateColor)]] [[flat]];
    float SphereRadius [[user(SphereRadius)]] [[flat]];
};

struct ElementIdVaryings {
    float4 Position [[position]];
    float PointSize [[point_size]];
    uint ElementId [[user(ElementId)]] [[flat]];
};

struct ElementIdFragmentVaryings {
    float4 Position [[position]];
    uint ElementId [[user(ElementId)]] [[flat]];
};

struct FaceIdFragmentVaryings {
    float4 Position [[position]];
    uint ElementId [[user(ElementId)]] [[flat]];
    int Facing [[user(Facing)]] [[flat]]; // Zero accepts both sides, positive accepts front faces, negative accepts back faces.
};

inline bool FaceCulled(int facing, bool front_facing) {
    return facing != 0 && front_facing != (facing > 0);
}

struct OverlayTargets {
    float4 Color [[color(0)]];
};

struct OverlayTargetsDepth {
    float4 Color [[color(0)]];
    float Depth [[depth(any)]];
};
