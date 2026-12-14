#pragma once
#include "gpu/VisibilityShadingPushConstants.h"
#include "MeshletNonTriangle.metal"
#include "VertexTransform.metal"
#include "gpu/VisibilityId.h"

constant uint VisibilityBackground = InvalidOffset;
constant uint VisibilityTriangleMask = (1u << uint(VisibilityId::TriangleBits)) - 1u;
constant uint VisibilityIndexMask = (1u << uint(VisibilityId::IndexBits)) - 1u;

// Position and UV derivatives are with respect to screen pixels or ray-hit barycentrics.
struct DecodedSurface {
    MeshVaryings V;
    float3 GeometricNormal;
    float3 PositionDx, PositionDy;
    float2 UvDx[4];
    float2 UvDy[4];
    uint ObjectId;
    uint InstanceSlot;
    uint ElementId;
    uint Topology;
    float2 PointCoord;
    bool Valid;
};

struct ResolvedVisibility {
    InstanceRecord Instance;
    MeshletRecord Meshlet;
    PrimitiveRecord Primitive;
    DrawData Draw;
    MeshletPayloads Payloads;
    uint Triangle;
    uint ElementId;
    uint LocalTriangle;
    bool Valid;
};

template<typename T>
inline T PerspectiveValue(float3 weights, T a, T b, T c) {
    return weights.x * a + weights.y * b + weights.z * c;
}

struct PerspectiveWeights {
    float3 Value;
    float3 Dx;
    float3 Dy;
};

inline PerspectiveWeights TriangleWeights(float2 pixel, float4 c0, float4 c1, float4 c2, float2 viewport_size) {
    const float2 p0 = ndc_to_uv(c0.xy / c0.w) * viewport_size;
    const float2 p1 = ndc_to_uv(c1.xy / c1.w) * viewport_size;
    const float2 p2 = ndc_to_uv(c2.xy / c2.w) * viewport_size;
    const float denominator = (p1.y - p2.y) * (p0.x - p2.x) + (p2.x - p1.x) * (p0.y - p2.y);
    const float inv_denominator = 1.0f / denominator;
    const float3 lambda = {
        ((p1.y - p2.y) * (pixel.x - p2.x) + (p2.x - p1.x) * (pixel.y - p2.y)) * inv_denominator,
        ((p2.y - p0.y) * (pixel.x - p2.x) + (p0.x - p2.x) * (pixel.y - p2.y)) * inv_denominator,
        0.0f,
    };
    const float3 l = {lambda.x, lambda.y, 1.0f - lambda.x - lambda.y};
    const float3 lx = {
        (p1.y - p2.y) * inv_denominator,
        (p2.y - p0.y) * inv_denominator,
        (p0.y - p1.y) * inv_denominator,
    };
    const float3 ly = {
        (p2.x - p1.x) * inv_denominator,
        (p0.x - p2.x) * inv_denominator,
        (p1.x - p0.x) * inv_denominator,
    };
    const float3 inv_w = {1.0f / c0.w, 1.0f / c1.w, 1.0f / c2.w};
    const float d = dot(l, inv_w);
    const float dx = dot(lx, inv_w);
    const float dy = dot(ly, inv_w);
    const float inv_d2 = 1.0f / (d * d);
    return {
        l * inv_w / d,
        (lx * inv_w * d - l * inv_w * dx) * inv_d2,
        (ly * inv_w * d - l * inv_w * dy) * inv_d2,
    };
}

inline void DecodeUv(
    thread float2 &value, thread float2 &dx, thread float2 &dy,
    PerspectiveWeights weights, float2 a, float2 b, float2 c
) {
    value = PerspectiveValue(weights.Value, a, b, c);
    dx = PerspectiveValue(weights.Dx, a, b, c);
    dy = PerspectiveValue(weights.Dy, a, b, c);
}

struct VisibilityCoverageValues {
    PerspectiveWeights Weights;
    float4 VertexColor;
    float2 PointCoord;
    float3 WorldNormal;
    float3 WorldPosition, PositionDx, PositionDy;
    float3 GeometricNormal;
    float Depth;
};

struct VisibilityTextureCoordinates {
    float2 Value;
    float2 Dx;
    float2 Dy;
};

inline VisibilityCoverageValues DecodeVisibilityCoverage(
    const thread Scene &scene, const thread ResolvedVisibility &resolved, float2 pixel,
    constant SceneViewUBO &view
) {
    const uint topology = MeshletPrimitiveTopology(resolved.Meshlet);
    if (resolved.Draw.PointData.Slot != InvalidSlot) {
        const auto hit = TracePoint(scene, resolved.Draw, resolved.Triangle, pixel);
        const float footprint = abs(view.ScreenPixelScale) * (scene.ViewProj() * float4(hit.Position, 1)).w;
        const float3x3 axes = transpose(view.ViewRotation.Unpack());
        return {{}, hit.Color, float2(.5f), hit.Normal, hit.Position, axes[0] * footprint, -axes[1] * footprint, hit.GeometricNormal, hit.Valid ? hit.Depth : -1.f};
    }
    const bool triangle_topology = topology == uint(MeshPrimitiveTopology::Triangle);
    const uint logical_element = resolved.LocalTriangle / 2u;
    const Transform world = MeshletWorld(scene, resolved.Draw);
    const uint3 corner_ids = triangle_topology ?
        MeshletCornerIds(scene.B, resolved.Payloads, resolved.Meshlet, resolved.Draw, resolved.Triangle, resolved.LocalTriangle) : uint3(0u);
    struct Corner {
        float4 Clip;
        uint Handle;
        float2 Point;
        float3 Normal, Position;
    };
    const auto load = [&](uint corner) {
        const uint q = line_quad_corner((resolved.LocalTriangle & 1u) * 3u + corner);
        const uint handle = triangle_topology ? corner_ids[corner] :
            NonTriangleVertexId(resolved.Payloads, resolved.Meshlet, topology, logical_element, q);
        const uint v = triangle_topology ? scene.CornerVertex(resolved.Draw, handle) : handle;
        const float3 p = apply_object_pending_transform(scene, resolved.Draw, trs_transform_point(world, scene.GetLocalPosition(resolved.Draw, v)));
        return Corner{
            triangle_topology ? scene.ViewProj() * float4(p, 1.f) : NonTrianglePosition(scene, resolved.Payloads, resolved.Draw, resolved.Meshlet, topology, logical_element, q),
            handle, triangle_topology ? float2(0) : PointQuadCorner(q) * .5f + .5f,
            triangle_topology ? float3(0) : trs_transform_normal(world, scene.GetVertexNormal(resolved.Draw, v)), p
        };
    };
    const auto a = load(0), b = load(1), c = load(2);
    const auto weights = TriangleWeights(pixel, a.Clip, b.Clip, c.Clip, float2(view.ViewportSize));
    const auto color = resolved.Draw.CornerColor;
    return {
        weights,
        color.Slot != InvalidSlot ?
            PerspectiveValue(weights.Value, scene.CornerColor(color, a.Handle), scene.CornerColor(color, b.Handle), scene.CornerColor(color, c.Handle)) : float4(1.f),
        PerspectiveValue(weights.Value, a.Point, b.Point, c.Point),
        PerspectiveValue(weights.Value, a.Normal, b.Normal, c.Normal),
        PerspectiveValue(weights.Value, a.Position, b.Position, c.Position),
        PerspectiveValue(weights.Dx, a.Position, b.Position, c.Position),
        PerspectiveValue(weights.Dy, a.Position, b.Position, c.Position),
        float3(0), 0.f,
    };
}

inline VisibilityTextureCoordinates DecodeVisibilityTextureCoordinates(
    const thread Scene &scene, const thread ResolvedVisibility &resolved,
    const thread VisibilityCoverageValues &coverage, uint uv_set
) {
    if (MeshletPrimitiveTopology(resolved.Meshlet) != uint(MeshPrimitiveTopology::Triangle)) return {};
    const uint set = min(uv_set, 3u);
    const SlotOffset attribute = resolved.Draw.CornerUvs[set];
    float2 uv[3]{};
    if (attribute.Slot != InvalidSlot) {
        const uint3 corner_ids = MeshletCornerIds(scene.B, resolved.Payloads, resolved.Meshlet, resolved.Draw, resolved.Triangle, resolved.LocalTriangle);
        for (uint corner = 0u; corner < 3u; ++corner) uv[corner] = scene.CornerUv(attribute, corner_ids[corner]);
    }
    VisibilityTextureCoordinates result;
    DecodeUv(result.Value, result.Dx, result.Dy, coverage.Weights, uv[0], uv[1], uv[2]);
    return result;
}

inline ResolvedVisibility ResolveVisibilityPrimitive(
    uint id,
    device const BindlessSet &bindless,
    constant SceneViewUBO &view,
    VisibilityShadingPushConstants pc
) {
    if (id == VisibilityBackground) return {};
    const uint visible_index = (id >> uint(VisibilityId::TriangleBits)) & VisibilityIndexMask;
    const VisibleMeshlet visible = BindlessBuffer(VisibleMeshlet, bindless, pc.VisibleMeshletSlot)[visible_index];
    const uint instance_slot = BindlessBuffer(uint, bindless, pc.InstanceMapSlot)[visible.Instance];
    const InstanceRecord instance = BindlessBuffer(InstanceRecord, bindless, pc.InstanceSlot)[instance_slot];
    const MeshRecord mesh = BindlessBuffer(MeshRecord, bindless, view.MeshRecordSlot)[visible.Mesh];
    const MeshletRecord meshlet = BindlessBuffer(MeshletRecord, bindless, pc.MeshletSlot)[visible.MeshletAddress];
    const PrimitiveRecord primitive = BindlessBuffer(PrimitiveRecord, bindless, pc.PrimitiveSlot)[visible.PrimitiveAddress];
    const DrawData draw = ComposeDraw(mesh, instance, instance_slot, meshlet.Topology);
    return {.Instance = instance, .Meshlet = meshlet, .Primitive = primitive, .Draw = draw, .Payloads = ReadMeshletPayloads(bindless, pc.Payloads, mesh.Display.Payloads), .ElementId = 0u, .LocalTriangle = id & VisibilityTriangleMask, .Valid = true};
}

inline ResolvedVisibility ResolveVisibilityId(
    uint id, device const BindlessSet &bindless, constant SceneViewUBO &view,
    constant ViewportThemeUbo &theme, constant WorkspaceLights &workspace, VisibilityShadingPushConstants pc
) {
    auto result = ResolveVisibilityPrimitive(id, bindless, view, pc);
    if (!result.Valid || MeshletCoarse(result.Meshlet)) return result;
    const Scene scene{bindless, view, theme, workspace};
    const uint topology = MeshletPrimitiveTopology(result.Meshlet);
    const uint logical_element = topology == uint(MeshPrimitiveTopology::Triangle) ?
        result.LocalTriangle : result.LocalTriangle / 2u;
    result.Triangle = result.Payloads.TriangleIds[result.Meshlet.TriangleOffset + logical_element];
    result.ElementId = topology == uint(MeshPrimitiveTopology::Triangle) ?
        scene.FacePickId(result.Draw, scene.TriangleFace(result.Draw, result.Triangle)) :
        scene.ElementPickId(result.Draw, topology == uint(MeshPrimitiveTopology::Line), result.Triangle);
    return result;
}

inline void InterpolateTriangle(
    thread DecodedSurface &result, const thread MeshVaryings *corners,
    PerspectiveWeights weights, DrawData draw, uint uv_sets
) {
    result.V.WorldPosition = PerspectiveValue(weights.Value, corners[0].WorldPosition, corners[1].WorldPosition, corners[2].WorldPosition);
    result.V.WorldNormal = PerspectiveValue(weights.Value, corners[0].WorldNormal, corners[1].WorldNormal, corners[2].WorldNormal);
    result.V.VertexColor = draw.CornerColor.Slot != InvalidSlot ?
        PerspectiveValue(weights.Value, corners[0].VertexColor, corners[1].VertexColor, corners[2].VertexColor) : float4(1.f);
    result.V.WorldTangent = uv_sets && draw.CornerTangent.Slot != InvalidSlot ?
        PerspectiveValue(weights.Value, corners[0].WorldTangent, corners[1].WorldTangent, corners[2].WorldTangent) : float4(0, 0, 0, 1);
    if (uv_sets > 0u && draw.CornerUvs[0].Slot != InvalidSlot) DecodeUv(result.V.TexCoord0, result.UvDx[0], result.UvDy[0], weights, corners[0].TexCoord0, corners[1].TexCoord0, corners[2].TexCoord0);
    if (uv_sets > 1u && draw.CornerUvs[1].Slot != InvalidSlot) DecodeUv(result.V.TexCoord1, result.UvDx[1], result.UvDy[1], weights, corners[0].TexCoord1, corners[1].TexCoord1, corners[2].TexCoord1);
    if (uv_sets > 2u && draw.CornerUvs[2].Slot != InvalidSlot) DecodeUv(result.V.TexCoord2, result.UvDx[2], result.UvDy[2], weights, corners[0].TexCoord2, corners[1].TexCoord2, corners[2].TexCoord2);
    if (uv_sets > 3u && draw.CornerUvs[3].Slot != InvalidSlot) DecodeUv(result.V.TexCoord3, result.UvDx[3], result.UvDy[3], weights, corners[0].TexCoord3, corners[1].TexCoord3, corners[2].TexCoord3);
}

// `attributes` adds the interpolated colors, UVs, and tangents that lit shading reads.
// `uv_sets` is the number of texture coordinate sets among them, and the tangent comes with any.
inline DecodedSurface DecodeVisibilityResolved(
    const thread Scene &scene, const thread ResolvedVisibility &resolved,
    float2 pixel, bool attributes = true, uint uv_sets = 4u
) {
    DecodedSurface result{};
    if (!resolved.Valid) return result;
    constant SceneViewUBO &view = scene.View;
    const InstanceRecord instance = resolved.Instance;
    const MeshletRecord meshlet = resolved.Meshlet;
    const PrimitiveRecord primitive = resolved.Primitive;
    const DrawData draw = resolved.Draw;
    const uint triangle = resolved.Triangle;
    const uint topology = MeshletPrimitiveTopology(meshlet);
    result.ObjectId = instance.ObjectId;
    result.InstanceSlot = draw.FirstInstance;
    result.Topology = uint(MeshPrimitiveTopology::Triangle);
    result.Valid = true;
    if (topology != uint(MeshPrimitiveTopology::Triangle)) {
        const auto coverage = DecodeVisibilityCoverage(scene, resolved, pixel, view);
        if (coverage.Depth < 0.f) return {};
        result.V.Position = float4(pixel, coverage.Depth, 1.f);
        result.V.WorldNormal = coverage.WorldNormal;
        result.GeometricNormal = coverage.GeometricNormal;
        result.PositionDx = coverage.PositionDx;
        result.PositionDy = coverage.PositionDy;
        result.V.WorldPosition = coverage.WorldPosition;
        // Alpha zero marks an unselected instance for fill recoloring during shading.
        result.V.Color = view.InteractionMode == InteractionMode::Object && view.ShowOverlays != 0u ?
            scene.ObjectSelectionColor(scene.InstanceState(draw), float4(0)) : float4(0);
        result.V.VertexColor = coverage.VertexColor;
        result.V.WorldTangent = float4(0, 0, 0, 1);
        result.V.MaterialIndex = MeshletPrimitiveMaterialIndex(scene, primitive, draw.InstanceMaterialOffset);
        const float3 scale = abs(float3(MeshletWorld(scene, draw).S));
        result.V.WorldScale = (scale.x + scale.y + scale.z) / 3.f;
        result.ElementId = resolved.ElementId;
        if (draw.PointData.Slot == InvalidSlot) result.Topology = topology;
        result.PointCoord = coverage.PointCoord;
        return result;
    }
    const uchar packed_first = resolved.Payloads.LocalTriangles[meshlet.LocalTriangleOffset + resolved.LocalTriangle][0];
    const bool coarse = MeshletCoarse(meshlet);
    const bool flat_face = (packed_first & uint(MeshletGeometryEncoding::FlatTriangleBit)) != 0u;

    const MeshletTriangleCorners triangle_corners = ResolveMeshletCorners(scene, draw, resolved.Payloads, meshlet, triangle, resolved.LocalTriangle);
    const auto varyings = [&](uint corner) {
        return TransformCorner(scene, draw, triangle_corners.CornerIds[corner], triangle_corners.VertexIds[corner],
                               attributes ? uv_sets : 0u, flat_face, coarse, triangle_corners.CoarseNormal);
    };
    // Constant corner indices avoid dynamic array indexing in the Metal compiler.
    const MeshVaryings corners[3] = {varyings(0u), varyings(1u), varyings(2u)};
    result.GeometricNormal = normalize(cross(corners[1].WorldPosition - corners[0].WorldPosition, corners[2].WorldPosition - corners[0].WorldPosition));
    const PerspectiveWeights weights = TriangleWeights(
        pixel, corners[0].Position, corners[1].Position, corners[2].Position, float2(view.ViewportSize)
    );
    result.V.Position = float4(pixel, 0.f, 1.f);
    result.V.Color = float4(0.8f, 0.8f, 0.8f, 1.f);
    InterpolateTriangle(result, corners, weights, draw, attributes ? uv_sets : 0u);
    result.PositionDx = PerspectiveValue(weights.Dx, corners[0].WorldPosition, corners[1].WorldPosition, corners[2].WorldPosition);
    result.PositionDy = PerspectiveValue(weights.Dy, corners[0].WorldPosition, corners[1].WorldPosition, corners[2].WorldPosition);
    const Transform world = MeshletWorld(scene, draw);
    const MeshletFaceValues face = coarse ? MeshletCoarseFace(scene, primitive, instance, draw, world) :
                                            MeshletFace(scene, draw, instance, world, triangle, flat_face);
    result.V.FlatWorldNormal = face.FlatWorldNormal;
    result.V.FaceOverlayFlags = face.FaceOverlayFlags;
    result.V.MaterialIndex = face.MaterialIndex;
    result.V.WorldScale = face.WorldScale;
    result.ElementId = face.ElementId;
    return result;
}

inline DecodedSurface DecodeVisibilityId(
    uint id, float2 pixel,
    device const BindlessSet &bindless,
    constant SceneViewUBO &view,
    constant ViewportThemeUbo &theme,
    constant WorkspaceLights &workspace,
    VisibilityShadingPushConstants pc,
    bool attributes = true, uint uv_sets = 4u
) {
    if (id == VisibilityBackground) return {};
    const Scene scene{bindless, view, theme, workspace};
    const ResolvedVisibility resolved = ResolveVisibilityId(id, bindless, view, theme, workspace, pc);
    return DecodeVisibilityResolved(scene, resolved, pixel, attributes, uv_sets);
}

inline DecodedSurface DecodeVisibility(
    float2 pixel, texture2d<uint, access::read> visibility,
    device const BindlessSet &bindless,
    constant SceneViewUBO &view,
    constant ViewportThemeUbo &theme,
    constant WorkspaceLights &workspace,
    VisibilityShadingPushConstants pc, uint uv_sets = 4u
) {
    return DecodeVisibilityId(
        visibility.read(uint2(pixel)).r, pixel, bindless, view, theme, workspace, pc, true, uv_sets
    );
}
