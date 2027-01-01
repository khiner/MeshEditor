#pragma once
#include "MeshletNonTriangle.metal"
#include "VertexTransform.metal"
#include "gpu/VisibilityId.h"
#include "gpu/VisibilityShadingPushConstants.h"

constant uint VisibilityBackground = InvalidOffset;
constant uint VisibilityTriangleMask = (1u << uint(VisibilityId::TriangleBits)) - 1u;
constant uint VisibilityIndexMask = (1u << uint(VisibilityId::IndexBits)) - 1u;

struct PerspectiveWeights {
    float3 Value;
    float3 Dx;
    float3 Dy;
};

// Image coordinates run down from the top row.
struct ImageCoordinates {
    float2 Value, Dx, Dy;
};
// Hold the coordinates most textures read and the triangle point to decode any others from.
struct SurfaceUvs {
    ImageCoordinates Texture;
    PerspectiveWeights Weights;
    uint3 Corners;
    uint Instance;
};

// Position and UV derivatives are with respect to screen pixels or ray-hit barycentrics.
struct DecodedSurface {
    MeshVaryings V;
    float3 GeometricNormal;
    float3 PositionDx, PositionDy;
    SurfaceUvs Uvs;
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

// Missing texture coordinates read zero.
inline ImageCoordinates DecodeImageCoordinates(const thread Scene &scene, DrawData draw, uint column, uint3 corners, PerspectiveWeights weights) {
    const OpAttributeRef uvs = scene.MeshAttribute(draw, column);
    if (!Held(uvs)) return {};
    const float2 a = scene.ImageUv(draw, uvs, corners.x), b = scene.ImageUv(draw, uvs, corners.y), c = scene.ImageUv(draw, uvs, corners.z);
    return {PerspectiveValue(weights.Value, a, b, c), PerspectiveValue(weights.Dx, a, b, c), PerspectiveValue(weights.Dy, a, b, c)};
}

// The colors and opacities that a material multiplies by.
inline ColorRefs MaterialColors(const thread Scene &scene, DrawData draw, device const PBRMaterial &m) {
    auto colors = scene.ColorsOf(draw);
    if (!m.MeshColor) colors.Color.Values.ValuesSlot = InvalidSlot;
    if (!m.MeshOpacity) colors.Opacity.Values.ValuesSlot = InvalidSlot;
    return colors;
}

// Interpolate the colors of three corners, or of a point or line draw's vertices.
inline float4 InterpolateColor(const thread Scene &scene, DrawData draw, ColorRefs colors, uint3 handles, float3 weights) {
    if (!Held(colors.Color) && !Held(colors.Opacity)) return float4(1.f);
    return PerspectiveValue(weights, scene.ColorAt(draw, colors, handles.x), scene.ColorAt(draw, colors, handles.y), scene.ColorAt(draw, colors, handles.z));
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

inline VisibilityCoverageValues DecodeVisibilityCoverage(
    const thread Scene &scene, const thread ResolvedVisibility &resolved, float2 pixel,
    constant SceneViewUBO &view
) {
    const uint topology = MeshletPrimitiveTopology(resolved.Meshlet);
    if (resolved.Draw.PointData.Slot != InvalidSlot) {
        const auto hit = TracePoint(scene, resolved.Draw, resolved.Triangle, pixel);
        const float footprint = abs(view.ScreenPixelScale) * (scene.ViewProj() * float4(hit.Position, 1)).w;
        const float3x3 axes = transpose(view.ViewRotation.Unpack());
        // Preserve the span parameter for named attributes on analytic curves.
        return {{}, hit.Color, float2(saturate(hit.Parameter), .5f), hit.Normal, hit.Position, axes[0] * footprint, -axes[1] * footprint, hit.GeometricNormal, hit.Valid ? hit.Depth : -1.f};
    }
    const bool triangle_topology = topology == uint(MeshPrimitiveTopology::Triangle);
    const uint logical_element = resolved.LocalTriangle / 2u;
    const Affine world = MeshletWorld(scene, resolved.Draw);
    const uint3 corner_ids = triangle_topology ?
        MeshletCornerIds(scene.B, resolved.Payloads, resolved.Meshlet, resolved.Draw, resolved.Triangle, resolved.LocalTriangle) :
        uint3(0u);
    struct Corner {
        float4 Clip;
        uint Handle;
        float2 Point;
        float3 Normal, Position;
    };
    const bool loose = !triangle_topology && resolved.Draw.CornerClassMode == uint(CornerClassMode::Sampled);
    const auto shading = [&](uint v) {
        const auto bases = scene.Mesh(resolved.Instance.Mesh).Display.Bases;
        device const auto &streams = *BindlessBuffer(SurfaceStreams, scene.B, bases.SurfaceSlot);
        return BindlessBuffer(SurfaceLooseShading,scene.B,streams.LooseShading)[v-streams.FirstLoose];
    };
    const auto load = [&](uint corner) {
        const uint q = line_quad_corner((resolved.LocalTriangle & 1u) * 3u + corner);
        const uint handle = triangle_topology ? corner_ids[corner] :
                                                NonTriangleVertexId(resolved.Payloads, resolved.Meshlet, topology, logical_element, q);
        const uint v = triangle_topology ? scene.CornerVertex(resolved.Draw, handle) : handle;
        const float3 p = TransformPoint(world, scene.GetLocalPosition(resolved.Draw, v));
        return Corner{
            triangle_topology ? scene.ViewProj() * float4(p, 1.f) : NonTrianglePosition(scene, resolved.Payloads, resolved.Draw, resolved.Meshlet, topology, logical_element, q),
            handle, triangle_topology ? float2(0) : PointQuadCorner(q) * .5f + .5f,
            triangle_topology ? float3(0) : TransformNormal(world, loose ? float3(shading(v).Normal) : scene.GetVertexNormal(resolved.Draw, v)), p
        };
    };
    const auto a = load(0), b = load(1), c = load(2);
    const auto weights = TriangleWeights(pixel, a.Clip, b.Clip, c.Clip, float2(view.ViewportSize));
    return {
        weights,
        loose ? PerspectiveValue(weights.Value, float4(shading(a.Handle).Color), float4(shading(b.Handle).Color), float4(shading(c.Handle).Color)) :
                InterpolateColor(scene, resolved.Draw, scene.ColorsOf(resolved.Draw), uint3(a.Handle, b.Handle, c.Handle), weights.Value),
        PerspectiveValue(weights.Value, a.Point, b.Point, c.Point),
        PerspectiveValue(weights.Value, a.Normal, b.Normal, c.Normal),
        PerspectiveValue(weights.Value, a.Position, b.Position, c.Position),
        PerspectiveValue(weights.Dx, a.Position, b.Position, c.Position),
        PerspectiveValue(weights.Dy, a.Position, b.Position, c.Position),
        float3(0),
        0.f,
    };
}

inline ImageCoordinates DecodeVisibilityTextureCoordinates(
    const thread Scene &scene, const thread ResolvedVisibility &resolved,
    const thread VisibilityCoverageValues &coverage, uint column
) {
    if (MeshletPrimitiveTopology(resolved.Meshlet) != uint(MeshPrimitiveTopology::Triangle)) return {};
    const uint3 corners = MeshletCornerIds(scene.B, resolved.Payloads, resolved.Meshlet, resolved.Draw, resolved.Triangle, resolved.LocalTriangle);
    return DecodeImageCoordinates(scene, resolved.Draw, column, corners, coverage.Weights);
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
    const InstanceRecord instance = *SceneRow<InstanceRecord>(bindless, view.InstanceRecordSlot, view.SurfaceInstances, instance_slot);
    const MeshRecord mesh = *SceneRow<MeshRecord>(bindless, view.MeshRecordSlot, view.SurfaceMeshes, visible.Mesh);
    const MeshletRecord meshlet = BindlessBuffer(MeshletRecord, bindless, MeshletBuffer(bindless, mesh.Display.Bases, pc.MeshletSlot))[visible.MeshletAddress];
    const PrimitiveRecord primitive = BindlessBuffer(PrimitiveRecord, bindless, pc.PrimitiveSlot)[visible.PrimitiveAddress];
    const DrawData draw = ComposeDraw(mesh, instance, instance_slot, meshlet.Topology);
    return {.Instance = instance, .Meshlet = meshlet, .Primitive = primitive, .Draw = draw, .Payloads = ReadMeshletPayloads(bindless, pc.Payloads, mesh.Display, meshlet.Topology), .ElementId = 0u, .LocalTriangle = id & VisibilityTriangleMask, .Valid = true};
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
        result.LocalTriangle :
        result.LocalTriangle / 2u;
    result.Triangle = result.Payloads.TriangleIds[result.Meshlet.TriangleOffset + logical_element];
    result.ElementId = topology == uint(MeshPrimitiveTopology::Triangle) ?
        scene.FacePickId(result.Draw, scene.TriangleFace(result.Draw, result.Triangle)) :
        scene.ElementPickId(result.Draw, topology == uint(MeshPrimitiveTopology::Line), result.Triangle);
    return result;
}

// The tangents that textured shading reads, and none without textures.
inline OpAttributeRef ShadingTangents(const thread Scene &scene, DrawData draw, bool textures) {
    return textures ? scene.MeshAttribute(draw, TangentColumn) : NoAttribute;
}

// Set the material index first, since it selects the colors to read.
inline void InterpolateTriangle(
    const thread Scene &scene, thread DecodedSurface &result, const thread MeshVaryings *corners, uint3 corner_ids,
    PerspectiveWeights weights, DrawData draw, bool textures
) {
    result.V.WorldPosition = PerspectiveValue(weights.Value, corners[0].WorldPosition, corners[1].WorldPosition, corners[2].WorldPosition);
    result.V.WorldNormal = PerspectiveValue(weights.Value, corners[0].WorldNormal, corners[1].WorldNormal, corners[2].WorldNormal);
    const auto colors = MaterialColors(scene, draw, scene.Materials(scene.View.MaterialSlot)[result.V.MaterialIndex]);
    result.V.VertexColor = InterpolateColor(scene, draw, colors, corner_ids, weights.Value);
    result.V.WorldTangent = PerspectiveValue(weights.Value, corners[0].WorldTangent, corners[1].WorldTangent, corners[2].WorldTangent);
    if (textures) result.Uvs = {DecodeImageCoordinates(scene, draw, FirstUvColumn + scene.View.TextureUv, corner_ids, weights), weights, corner_ids, draw.FirstInstance};
}

// `textures` adds the texture coordinates and tangents that lit shading reads.
inline DecodedSurface DecodeVisibilityResolved(
    const thread Scene &scene, const thread ResolvedVisibility &resolved,
    float2 pixel, bool textures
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
            scene.ObjectSelectionColor(scene.InstanceState(draw), float4(0)) :
            float4(0);
        result.V.VertexColor = coverage.VertexColor;
        result.V.WorldTangent = float4(0, 0, 0, 1);
        result.V.MaterialIndex = MeshletPrimitiveMaterialIndex(scene, primitive, draw.InstanceMaterialOffset);
        const float3 scale = abs(AxisScale(MeshletWorld(scene, draw)));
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
    const auto tangents = ShadingTangents(scene, draw, textures);
    const auto varyings = [&](uint corner) {
        return TransformCorner(scene, draw, triangle_corners.CornerIds[corner], triangle_corners.VertexIds[corner], tangents, flat_face, coarse, triangle_corners.CoarseNormal);
    };
    // Constant corner indices avoid dynamic array indexing in the Metal compiler.
    const MeshVaryings corners[3] = {varyings(0u), varyings(1u), varyings(2u)};
    result.GeometricNormal = normalize(cross(corners[1].WorldPosition - corners[0].WorldPosition, corners[2].WorldPosition - corners[0].WorldPosition));
    const PerspectiveWeights weights = TriangleWeights(
        pixel, corners[0].Position, corners[1].Position, corners[2].Position, float2(view.ViewportSize)
    );
    result.V.Position = float4(pixel, 0.f, 1.f);
    result.V.Color = float4(0.8f, 0.8f, 0.8f, 1.f);
    const Affine world = MeshletWorld(scene, draw);
    const MeshletFaceValues face = coarse ? MeshletCoarseFace(scene, primitive, instance, draw, world) :
                                            MeshletFace(scene, draw, primitive, world, triangle, flat_face);
    result.V.FlatWorldNormal = face.FlatWorldNormal;
    result.V.FaceOverlayFlags = face.FaceOverlayFlags;
    result.V.MaterialIndex = face.MaterialIndex;
    result.V.WorldScale = face.WorldScale;
    result.ElementId = face.ElementId;
    InterpolateTriangle(scene, result, corners, uint3(triangle_corners.CornerIds[0], triangle_corners.CornerIds[1], triangle_corners.CornerIds[2]), weights, draw, textures);
    result.PositionDx = PerspectiveValue(weights.Dx, corners[0].WorldPosition, corners[1].WorldPosition, corners[2].WorldPosition);
    result.PositionDy = PerspectiveValue(weights.Dy, corners[0].WorldPosition, corners[1].WorldPosition, corners[2].WorldPosition);
    return result;
}

inline DecodedSurface DecodeVisibilityId(
    uint id, float2 pixel,
    device const BindlessSet &bindless,
    constant SceneViewUBO &view,
    constant ViewportThemeUbo &theme,
    constant WorkspaceLights &workspace,
    VisibilityShadingPushConstants pc, bool textures
) {
    if (id == VisibilityBackground) return {};
    const Scene scene{bindless, view, theme, workspace};
    const ResolvedVisibility resolved = ResolveVisibilityId(id, bindless, view, theme, workspace, pc);
    return DecodeVisibilityResolved(scene, resolved, pixel, textures);
}

inline DecodedSurface DecodeVisibility(
    float2 pixel, texture2d<uint, access::read> visibility,
    device const BindlessSet &bindless,
    constant SceneViewUBO &view,
    constant ViewportThemeUbo &theme,
    constant WorkspaceLights &workspace,
    VisibilityShadingPushConstants pc, bool textures
) {
    return DecodeVisibilityId(
        visibility.read(uint2(pixel)).r, pixel, bindless, view, theme, workspace, pc, textures
    );
}
