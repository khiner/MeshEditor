#pragma once
#include "IridescenceBRDF.metal"
#include "RayHistory.h"
#include "TiledAlpha.h"
#include "VisibilityDecode.metal"
#include "gpu/Hash.h"
#include "gpu/PbrFeature.h"
#include "gpu/RayEnvironment.h"
#include "gpu/RayTracingRecord.h"
#include <metal_raytracing>
using namespace raytracing;

constant bool TexturesConstant [[function_constant(uint(PbrFeature::Textures))]];
constant bool UvSetsConstant [[function_constant(uint(PbrFeature::UvSets))]];
// Select 0, 1 or 4 coordinate sets by Textures and UvSets and use 4 for unspecialized pipelines.
constant uint ShadedUvSets = !is_function_constant_defined(TexturesConstant) ? 4u : !TexturesConstant ? 0u :
    UvSetsConstant                                                                                    ? 4u :
                                                                                                        1u;
constant bool TextureChannelsConstant [[function_constant(uint(PbrFeature::TextureChannels))]];
// Enable separate channels and metallic and opacity textures with TextureChannels or unspecialized pipelines.
// Otherwise use glTF channels with metallic in roughness and opacity in base color.
constant bool ReadsChannels = !is_function_constant_defined(TextureChannelsConstant) || TextureChannelsConstant;
constant bool EnableIridescence [[function_constant(uint(PbrFeature::Iridescence))]];
constant bool EnableOpenPbr [[function_constant(uint(PbrFeature::OpenPbr))]];
constant bool EnableTiledAlpha [[function_constant(uint(PbrFeature::TiledAlpha))]];
constant bool EnableAlphaBlend [[function_constant(uint(PbrFeature::AlphaBlend))]];

// Return thin film thickness in nanometers.
// A film without thickness has no weight.
inline float2 ThinFilmOf(device const PBRMaterial &m, float weight, float thickness) {
    // OpenPBR's thin film thickness is in micrometers.
    if (EnableOpenPbr && m.Model == SurfaceModel::OpenPbr) thickness *= 1000.0f;
    return float2(thickness == 0.0f ? 0.0f : saturate(weight), thickness);
}

// Entry 0 of the intersection functions is `RayHitAccepted`.
using RayIntersections = intersection_function_table<triangle_data, instancing>;
// Return the nearest accepted triangle, optionally skipping transmissive surfaces, or gather shadow layers in one traversal.
// Defer transmitting glass layers to a separate traversal.
enum class RayHitMode : uint {
    Nearest,
    SkipTransmission,
    Gather,
    GatherPastGlass,
    Glass,
};
// Avoid padding in structs containing ray handles because GPU reads include unwritten bytes.
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wpadded"
struct RayGeometry {
    instance_acceleration_structure Acceleration;
    device const RayTracingInstance *Instances;
    RayIntersections Intersections;
    ulong Casters = 0u;
};
struct RayScene {
    instance_acceleration_structure Acceleration;
    device const RayTracingInstance *Instances;
    RayIntersections Intersections;
    device const float *Environment;
    texture2d_array<float> Lut;
    texture2d<float, access::read> Feedback, HistoryGeometry, HistoryNormal;
    texture2d<uint, access::read> HistoryMaterial;
    device const RayMotionTransform *Motion;
    // HistoryValid marks prior frames and ApplyMotion enables surface motion from the motion records.
    ulong HistoryValid = 0u, ApplyMotion = 0u;
    float4x4 PreviousViewProj;
    float4x4 PreviousClipToWorld;
    texture2d<float, access::read> OpaqueRadiance, OpaqueGeometry, OpaqueNormal;
    texture2d<uint, access::read> OpaqueIdentity;
    float4x4 ClipToWorld;
    RayGeometry Geometry(uint casters = 0u) const { return {Acceleration, Instances, Intersections, casters}; }
};
struct RayHitFilter {
    device const BindlessSet *B;
    constant SceneViewUBO *View;
    constant ViewportThemeUbo *Theme;
    constant WorkspaceLights *Workspace;
    RayGeometry Geometry;
    RayHitMode Mode;
    // Sum −log2 of uncovered fractions in integer RayDepthUnit steps for order independence.
    uint Depth;
    // The instance and primitive of a triangle the ray passes through, or invalid for none.
    uint2 Passed;
    float2 PointCoordinates;
};
#pragma clang diagnostic pop

struct RayTriangle {
    DrawData Draw;
    uint Triangle, ObjectId;
    uint Face(const thread Scene &scene) const { return Draw.PointData.Slot != InvalidSlot ? Triangle : scene.TriangleFace(Draw, Triangle); }
    uint Material(const thread Scene &scene) const { return MeshletFaceMaterialIndex(scene, Draw, Face(scene)); }
};
inline RayTriangle ResolveRayTriangle(const thread Scene &scene, const thread RayGeometry &rt, uint instance_id, uint primitive_id) {
    const RayTracingInstance mapping = rt.Instances[instance_id];
    const InstanceRecord instance = scene.InstanceRecords(scene.View.InstanceRecordSlot)[mapping.InstanceSlot];
    const MeshRecord mesh = scene.MeshRecords(scene.View.MeshRecordSlot)[instance.Mesh];
    const bool point = mesh.PointData.Slot != InvalidSlot;
    return {ComposeDraw(mesh, instance, mapping.InstanceSlot, uint(point ? MeshPrimitiveTopology::Point : MeshPrimitiveTopology::Triangle)), point ? primitive_id : mapping.Triangles[primitive_id], instance.ObjectId};
}
// Return the computed alpha word index or zero for no direct alpha.
inline uint RayTiledAlphaWord(const thread Scene &scene, uint material) { return EnableTiledAlpha ? TiledAlphaWord(scene, material) : 0u; }
// Multiply pattern UDIM alpha by interpolated vertex alpha.
inline float RayTiledAlpha(const thread Scene &scene, const thread RayTriangle &hit, float2 barycentric, uint material, uint word) {
    const TiledAlphaRead tiled = TiledAlphaOf(scene, material, word);
    const thread DrawData &draw = hit.Draw;
    const float3 weights = float3(1.0f - barycentric.x - barycentric.y, barycentric);
    const SlotOffset set = draw.CornerUvs[TiledAlphaSet(tiled)];
    float2 stored = float2(0.0f);
    float vertex_alpha = draw.CornerColor.Slot != InvalidSlot ? 0.0f : 1.0f;
    for (uint i = 0u; i < 3u; ++i) {
        const uint corner = TriangleCornerHandle(scene.B, draw.TriangleSlot, draw.Connectivity, hit.Triangle, i);
        if (set.Slot != InvalidSlot) stored += weights[i] * scene.CornerUv(set, corner);
        if (draw.CornerColor.Slot != InvalidSlot) vertex_alpha += weights[i] * scene.CornerColor(draw.CornerColor, corner).a;
    }
    return TiledAlpha(tiled, stored, [&](TextureInfo texture, float2 uv) { return scene.SampleImageLod(texture, uv, 0.0f); }) * vertex_alpha;
}
// Match raster visibility without rebuilding the acceleration structure for hide/reveal.
inline bool RayElementHidden(const thread Scene &scene, const thread RayTriangle &hit) {
    return scene.View.InteractionMode == InteractionMode::Edit && EditElementHidden(scene, hit.Draw, hit.Draw.PointData.Slot != InvalidSlot ? Element::Vertex : Element::Face, hit.Face(scene));
}
inline float3 RayGeometricNormal(const thread Scene &scene, DrawData draw, float3 edge1, float3 edge2) {
    const float3 normal = normalize(cross(edge1, edge2));
    const float determinant_sign = determinant(MeshletWorld(scene, draw).Linear.Unpack());
    return determinant_sign < 0.0f ? -normal : normal;
}
// A point hit carries a span parameter and an octahedral normal in the two
// words used for barycentrics by the deferred material and ray queues.
inline float2 PointCoordinates(PointHit hit) {
    return float2(hit.Parameter, as_type<float>(half2(EncodeRayNormal(hit.Normal))));
}
inline DecodedSurface RayPointSurface(const thread Scene &scene, RayTriangle hit, float2 coords) {
    const auto draw = hit.Draw;
    const auto span = ReadPoint(scene, draw, hit.Triangle);
    const float3 normal = DecodeRayNormal(float2(as_type<half2>(coords.y)));
    const auto world = MeshletWorld(scene, draw);
    const float3 center = EvaluateHull(span.Position, coords.x);
    const float3 p = center + normal * max(0.f, EvaluateHull(span.Radius, coords.x));
    DecodedSurface result{};
    result.Valid = true;
    result.ObjectId = hit.ObjectId;
    result.InstanceSlot = draw.FirstInstance;
    result.V.WorldPosition = TransformPoint(world, p);
    result.GeometricNormal = normalize(TransformNormal(world, normal));
    result.V.WorldNormal = normalize(TransformNormal(world, PointNormal(span, normal)));
    result.V.WorldTangent = float4(0, 0, 0, 1);
    result.V.WorldScale = dot(abs(AxisScale(world)), float3(1.f / 3.f));
    result.V.VertexColor = PointColor(scene, draw, span, coords.x);
    result.V.MaterialIndex = hit.Material(scene);
    return result;
}
// Inlining attribute decoding into traversal loops produced intermittent glass speckles.
__attribute__((noinline)) DecodedSurface DecodeRaySurface(const thread Scene &scene, const thread RayGeometry &rt, uint instance_id, uint primitive_id, float2 bary) {
    const auto hit = ResolveRayTriangle(scene, rt, instance_id, primitive_id);
    if (hit.Draw.PointData.Slot != InvalidSlot) return RayPointSurface(scene, hit, bary);
    const thread DrawData &draw = hit.Draw;
    const auto varyings = [&](uint i) {
        const uint corner = TriangleCornerHandle(scene.B, draw.TriangleSlot, draw.Connectivity, hit.Triangle, i);
        return TransformCorner(scene, draw, corner, scene.CornerVertex(draw, corner), ShadedUvSets);
    };
    // Use constant corner indices for faster execution and repeatable ray results.
    const MeshVaryings corners[3] = {varyings(0u), varyings(1u), varyings(2u)};
    const float3 weights = float3(1.0f - bary.x - bary.y, bary);
    DecodedSurface result{};
    result.Valid = true;
    result.ObjectId = hit.ObjectId;
    result.InstanceSlot = draw.FirstInstance;
    result.V.Position = corners[0].Position;
    result.V.Color = float4(0.8f, 0.8f, 0.8f, 1.f);
    result.V.MaterialIndex = hit.Material(scene);
    const float3 scale = abs(AxisScale(MeshletWorld(scene, draw)));
    result.V.WorldScale = (scale.x + scale.y + scale.z) / 3.f;
    InterpolateTriangle(result, corners, {weights, float3(-1, 1, 0), float3(-1, 0, 1)}, draw, ShadedUvSets);
    result.PositionDx = corners[1].WorldPosition - corners[0].WorldPosition;
    result.PositionDy = corners[2].WorldPosition - corners[0].WorldPosition;
    result.GeometricNormal = RayGeometricNormal(scene, draw, result.PositionDx, result.PositionDy);
    return result;
}
inline float2 RayUv(const thread MeshVaryings &v, uint set) {
    if (ShadedUvSets > 1u) {
        if (set == 1u) return v.TexCoord1;
        if (set == 2u) return v.TexCoord2;
        if (set == 3u) return v.TexCoord3;
    }
    return v.TexCoord0;
}
inline float4 RaySurfaceTexel(const thread Scene &scene, const thread DecodedSurface &surface, TextureInfo tex) {
    if (ShadedUvSets == 0u) return float4(1.0f);
    const float2 uv = ApplyUvTransform(RayUv(surface.V, tex.TexCoord), float2(tex.UvOffset), float2(tex.UvScale), tex.UvRotation);
    return scene.SampleImageLod(tex, uv, 0.0f);
}
// The value in the texture's channel, or in glTF's channel `packed` without the TextureChannels feature.
inline float RaySurfaceChannel(const thread Scene &scene, const thread DecodedSurface &surface, TextureChannel tex, ColorChannel packed) {
    return RaySurfaceTexel(scene, surface, tex.Texture)[uint(ReadsChannels ? tex.Channel : packed)];
}
inline float RaySurfaceAlpha(const thread Scene &scene, const thread DecodedSurface &surface, device const PBRMaterial &material) {
    float alpha = material.BaseColorFactor.a * surface.V.VertexColor.a;
    if (material.OpacityTexture.Texture.Slot != InvalidSlot) alpha *= RaySurfaceChannel(scene, surface, material.OpacityTexture, ColorChannel::Alpha);
    return alpha;
}
// Offset by representable coordinates rather than a fixed scene-unit bias (Ray Tracing Gems, chapter 6).
inline float3 RayOrigin(float3 p, float3 n, float3 direction) {
    n = dot(n, direction) < 0.0f ? -n : n;
    const int3 offset = int3(256.0f * n);
    const float3 moved = as_type<float3>(as_type<int3>(p) + select(offset, -offset, p < 0.0f));
    return select(moved, p + n * (1.0f / 65536.0f), abs(p) < (1.0f / 32.0f));
}
inline bool RayOpaqueFeedback(const thread Scene &scene, const thread RayScene &rt, float3 position, float3 direction, uint instance, uint primitive, uint material, thread float3 &light, thread float3 &normal) {
    const RayTracingInstance mapping = rt.Instances[instance];
    const float3 outgoing = scene.View.ScreenPixelScale < 0.0f ? normalize(transpose(scene.View.ViewRotation.Unpack()) * float3(-float2(scene.View.CameraSlope), 1)) : float3(scene.View.CameraPosition) - position;
    return RayOpaqueFeedback(rt.OpaqueRadiance, rt.OpaqueGeometry, rt.OpaqueNormal, rt.OpaqueIdentity, scene.View.ViewProj.Unpack(), rt.ClipToWorld, outgoing, position, direction, mapping.InstanceSlot, mapping.Triangles[primitive], material, light, normal);
}
// Cached surfaces omit instance, primitive and barycentric inputs to DecodeRaySurface.
struct RayHit {
    DecodedSurface Surface;
    uint4 Identity;
};
__attribute__((noinline)) float RayOcclusionAlpha(const thread Scene &scene, const thread RayGeometry &rt, uint instance, uint primitive, float2 barycentric, device const PBRMaterial &material) {
    const DecodedSurface surface = DecodeRaySurface(scene, rt, instance, primitive, barycentric);
    return RaySurfaceAlpha(scene, surface, material);
}
inline RayHitFilter MakeRayHitFilter(const thread Scene &scene, const thread RayGeometry &rt, RayHitMode mode = RayHitMode::Nearest) {
    return {&scene.B, &scene.View, &scene.Theme, &scene.Workspace, rt, mode, 0u, uint2(InvalidOffset), float2(0)};
}
constant float RayDepthUnit = 1.0f / 65536.0f;
// Treat remaining light at or below 2⁻²⁴ as zero.
constant uint RayOpaqueDepth = 24u << 16u;
inline float RayGatheredTransmittance(const thread RayHitFilter &filter) { return filter.Depth >= RayOpaqueDepth ? 0.0f : exp2(-float(filter.Depth) * RayDepthUnit); }
// The alpha of a layer a ray crosses, from the material's pattern data, its factor alone, or else the decoded surface.
inline float RayLayerAlpha(const thread Scene &scene, const thread RayGeometry &rt, const thread RayTriangle &triangle, uint instance, uint primitive, float2 barycentric, uint material_index, device const PBRMaterial &material) {
    const uint tiled = RayTiledAlphaWord(scene, material_index);
    if (tiled && triangle.Draw.PointData.Slot == InvalidSlot) return RayTiledAlpha(scene, triangle, barycentric, material_index, tiled);
    if (triangle.Draw.CornerColor.Slot == InvalidSlot && material.OpacityTexture.Texture.Slot == InvalidSlot) return material.BaseColorFactor.a;
    return RayOcclusionAlpha(scene, rt, instance, primitive, barycentric, material);
}
// End gathering at opaque layers, masked layers meeting the cutoff and full-coverage blended layers.
// A blended layer adds -log2 of its uncovered part to the ray's depth.
inline bool RayGatherLayer(const thread Scene &scene, const thread RayGeometry &rt, const thread RayTriangle &triangle, uint instance, uint primitive, float2 barycentric, uint material_index, device const PBRMaterial &material, bool transmissive, RayHitMode mode, thread uint &depth) {
    const bool glass = transmissive && mode != RayHitMode::Gather;
    if (glass != (mode == RayHitMode::Glass)) return false;
    if (material.AlphaMode == MaterialAlphaMode::Opaque) return true;
    const float alpha = RayLayerAlpha(scene, rt, triangle, instance, primitive, barycentric, material_index, material);
    if (material.AlphaMode == MaterialAlphaMode::Mask || glass) return material.AlphaMode != MaterialAlphaMode::Mask || alpha >= material.AlphaCutoff;
    const float uncovered = 1.0f - saturate(alpha);
    depth = uncovered <= 0.0f ? RayOpaqueDepth : min(depth + uint(rint(-log2(uncovered) / RayDepthUnit)), RayOpaqueDepth);
    return depth >= RayOpaqueDepth;
}
// Test every crossing to preserve coincident triangles behind rejected hits.
[[intersection(triangle, triangle_data, instancing)]]
bool RayHitAccepted(uint instance [[instance_id]], uint primitive [[primitive_id]], float2 barycentric [[barycentric_coord]], bool front [[front_facing]], ray_data RayHitFilter &filter [[payload]]) {
    if (all(filter.Passed == uint2(instance, primitive))) return false;
    const Scene scene{*filter.B, *filter.View, *filter.Theme, *filter.Workspace};
    const RayGeometry geometry = filter.Geometry;
    if (!scene.Includes(geometry.Casters, geometry.Instances[instance].InstanceSlot)) return false;
    const RayTriangle triangle = ResolveRayTriangle(scene, geometry, instance, primitive);
    if (RayElementHidden(scene, triangle)) return false;
    const uint material_index = triangle.Material(scene);
    device const PBRMaterial &material = scene.Materials(scene.View.MaterialSlot)[material_index];
    const bool transmissive = !material.Unlit && material.Transmission.Factor > 0.0f;
    if (filter.Mode == RayHitMode::SkipTransmission && transmissive) return false;
    if (!front && !material.DoubleSided && !(transmissive && material.Volume.ThicknessFactor > 0.0f)) return false;
    if (filter.Mode >= RayHitMode::Gather) {
        uint depth = filter.Depth;
        const bool accepted = RayGatherLayer(scene, geometry, triangle, instance, primitive, barycentric, material_index, material, transmissive, filter.Mode, depth);
        filter.Depth = depth;
        return accepted;
    }
    return material.AlphaMode != MaterialAlphaMode::Mask || RayLayerAlpha(scene, geometry, triangle, instance, primitive, barycentric, material_index, material) >= material.AlphaCutoff;
}
struct PointIntersection {
    bool Accepted [[accept_intersection]];
    float Distance [[distance]];
};
[[intersection(bounding_box, triangle_data, instancing)]]
PointIntersection RayPointAccepted(uint instance [[instance_id]], uint primitive [[primitive_id]], float3 origin [[origin]], float3 direction [[direction]], float minimum [[min_distance]], float maximum [[max_distance]], ray_data RayHitFilter &filter [[payload]]) {
    if (all(filter.Passed == uint2(instance, primitive))) return {};
    const Scene scene{*filter.B, *filter.View, *filter.Theme, *filter.Workspace};
    const RayGeometry geometry = filter.Geometry;
    if (!scene.Includes(geometry.Casters, geometry.Instances[instance].InstanceSlot)) return {};
    const auto surface = ResolveRayTriangle(scene, geometry, instance, primitive);
    if (RayElementHidden(scene, surface)) return {};
    const auto span = ReadPoint(scene, surface.Draw, primitive);
    const float scale = length(direction);
    const float tolerance = max(1.e-8f, .02f * max(max(span.Radius.A, span.Radius.B), max(span.Radius.C, span.Radius.D)));
    const auto hit = IntersectPoint({origin, direction / scale, minimum * scale, maximum * scale}, span, tolerance);
    if (!hit.Valid) return {};
    const uint index = surface.Material(scene);
    device const auto &material = scene.Materials(scene.View.MaterialSlot)[index];
    const bool transmissive = !material.Unlit && material.Transmission.Factor > 0.f;
    if (filter.Mode == RayHitMode::SkipTransmission && transmissive) return {};
    const auto coordinates = PointCoordinates(hit);
    if (filter.Mode >= RayHitMode::Gather) {
        uint depth = filter.Depth;
        const bool accept = RayGatherLayer(scene, geometry, surface, instance, primitive, coordinates, index, material, transmissive, filter.Mode, depth);
        filter.Depth = depth;
        if (!accept) return {};
    } else if (material.AlphaMode == MaterialAlphaMode::Mask && RayLayerAlpha(scene, geometry, surface, instance, primitive, coordinates, index, material) < material.AlphaCutoff) return {};
    filter.PointCoordinates = coordinates;
    return {true, hit.Distance / scale};
}
// The nearest triangle along a ray that `RayHitAccepted` accepts, or the first one found when `any`.
// A triangle's front is the side the meshes wind it from.
// Use hardware acceptance and back-face culling for opaque instances except during glass traversal, which tests every triangle.
inline auto RayAcceptedHit(ray r, thread RayHitFilter &filter, bool any = false) {
    intersector<triangle_data, instancing> query;
    query.force_opacity(filter.Geometry.Casters || filter.Mode == RayHitMode::Glass ? forced_opacity::non_opaque : forced_opacity::none);
    query.set_triangle_front_facing_winding(winding::clockwise);
    query.set_triangle_cull_mode(triangle_cull_mode::back);
    query.accept_any_intersection(any);
    return query.intersect(r, filter.Geometry.Acceleration, ~0u, filter.Geometry.Intersections, filter);
}
inline RayHit TraceRayHit(const thread Scene &scene, const thread RayScene &rt, float3 origin, float3 direction, bool skip_transmission = false, thread float3 *cached_light = nullptr, thread bool *cache_hit = nullptr) {
    const RayGeometry geometry = rt.Geometry();
    RayHitFilter filter = MakeRayHitFilter(scene, geometry, skip_transmission ? RayHitMode::SkipTransmission : RayHitMode::Nearest);
    const auto hit = RayAcceptedHit(ray{origin, direction, 0.0f, INFINITY}, filter);
    if (hit.type == intersection_type::none) return {};
    if (hit.type == intersection_type::bounding_box) {
        const float2 coords = filter.PointCoordinates;
        auto decoded = RayPointSurface(scene, ResolveRayTriangle(scene, geometry, hit.instance_id, hit.primitive_id), coords);
        decoded.V.WorldPosition = origin + hit.distance * direction;
        return {decoded, uint4(hit.instance_id, hit.primitive_id, as_type<uint2>(coords))};
    }
    if (cached_light) {
        const uint material_index = ResolveRayTriangle(scene, geometry, hit.instance_id, hit.primitive_id).Material(scene);
        device const PBRMaterial &m = scene.Materials(scene.View.MaterialSlot)[material_index];
        if (m.AlphaMode == MaterialAlphaMode::Opaque && (m.DoubleSided || hit.triangle_front_facing)) {
            DecodedSurface cached{};
            cached.V.WorldPosition = origin + hit.distance * direction;
            if (RayOpaqueFeedback(scene, rt, cached.V.WorldPosition, direction, hit.instance_id, hit.primitive_id, material_index, *cached_light, cached.GeometricNormal)) {
                if ((dot(cached.GeometricNormal, direction) < 0.0f) != hit.triangle_front_facing) cached.GeometricNormal *= -1.0f;
                cached.Valid = *cache_hit = true;
                cached.V.MaterialIndex = material_index;
                cached.InstanceSlot = rt.Instances[hit.instance_id].InstanceSlot;
                return {cached, uint4(0)};
            }
        }
    }
    return {DecodeRaySurface(scene, geometry, hit.instance_id, hit.primitive_id, hit.triangle_barycentric_coord), uint4(hit.instance_id, hit.primitive_id, as_type<uint2>(hit.triangle_barycentric_coord))};
}
inline bool RayOpaqueOccluded(instance_acceleration_structure acceleration, float3 origin, float3 direction, float maximum, bool cull_backfaces, uint mask) {
    if (maximum <= 0.0f) return false;
    intersector<instancing> query;
    query.assume_geometry_type(geometry_type::triangle);
    query.force_opacity(forced_opacity::opaque);
    query.accept_any_intersection(true);
    query.set_triangle_front_facing_winding(winding::clockwise);
    query.set_triangle_cull_mode(cull_backfaces ? triangle_cull_mode::back : triangle_cull_mode::none);
    return query.intersect(ray{origin, direction, 0.0f, maximum}, acceleration, mask).type != intersection_type::none;
}
// Test opaque triangles in hardware without RayHitAccepted.
// Skip further material tests after a hit that terminates all filtered rays.
// Edit mode has no opaque instances.
// Bind intersection functions even when culling nonopaque instances because queries without them treat every instance as opaque.
inline bool RayOpaqueInstanceHit(const thread Scene &scene, const thread RayGeometry &rt, float3 origin, float3 direction, float maximum) {
    if (rt.Casters || scene.View.InteractionMode == InteractionMode::Edit) return false;
    intersector<triangle_data, instancing> query;
    query.assume_geometry_type(geometry_type::triangle);
    query.set_opacity_cull_mode(opacity_cull_mode::non_opaque);
    query.accept_any_intersection(true);
    query.set_triangle_front_facing_winding(winding::clockwise);
    query.set_triangle_cull_mode(triangle_cull_mode::back);
    RayHitFilter filter = MakeRayHitFilter(scene, rt, RayHitMode::Gather);
    return query.intersect(ray{origin, direction, 0.0f, maximum}, rt.Acceleration, ~0u, rt.Intersections, filter).type != intersection_type::none;
}
inline bool RayOccluded(const thread Scene &scene, const thread RayGeometry &rt, float3 origin, float3 direction, float maximum, bool opaque, bool cull_backfaces) {
    if (opaque && !rt.Casters) return RayOpaqueOccluded(rt.Acceleration, origin, direction, maximum, cull_backfaces, ~0u);
    if (maximum <= 0.0f) return false;
    if (RayOpaqueInstanceHit(scene, rt, origin, direction, maximum)) return true;
    RayHitFilter filter = MakeRayHitFilter(scene, rt);
    return RayAcceptedHit(ray{origin, direction, 0.0f, maximum}, filter, true).type != intersection_type::none;
}
inline uint RayHash(uint x) { return HashMix(x); }
inline float RayRandom(thread uint &state) {
    state = RayHash(state + 0x9e3779b9u);
    return float(state >> 8) * (1.0f / 16777216.0f);
}
inline float3x3 RayFrame(float3 n) {
    const float3 t = normalize(cross(abs(n.z) < 0.999f ? float3(0, 0, 1) : float3(1, 0, 0), n));
    return float3x3(t, cross(n, t), n);
}

// Use incident IOR divided by transmitted IOR for eta and orient the normal toward the incident medium.
inline float RayDielectricFresnel(float cosine, float eta) {
    if (eta == 1.0f) return 0.0f;
    cosine = clamp(cosine, 0.0f, 1.0f);
    const float sin2 = eta * eta * max(0.0f, 1.0f - cosine * cosine);
    if (sin2 >= 1.0f) return 1.0f;
    const float transmitted = sqrt(1.0f - sin2);
    const float rs = (eta * cosine - transmitted) / (eta * cosine + transmitted);
    const float rp = (cosine - eta * transmitted) / (cosine + eta * transmitted);
    return 0.5f * (rs * rs + rp * rp);
}

inline device const RayMediumState &RayCameraState(const thread RayScene &rt) {
    return *reinterpret_cast<device const RayMediumState *>(rt.Environment);
}
inline float3 RayMediumAttenuation(const thread Scene &scene, const thread RayMediumState &media, float length) {
    if (media.Count == 0u || length <= 0.0f) return float3(1);
    device const PBRMaterial &material = scene.Materials(scene.View.MaterialSlot)[media.Materials[media.Count - 1u]];
    if (material.Volume.AttenuationDistance <= 0.0f) return float3(1);
    const float3 color = clamp(float3(material.Volume.AttenuationColor), 0.0f, 1.0f);
    return isinf(length) ? select(float3(0), float3(1), color >= 1.0f) : pow(color, float3(length / material.Volume.AttenuationDistance));
}
inline uint RayMediumFind(const thread RayMediumState &media, uint object) {
    uint found = media.Count;
    for (uint i = 0u; i < media.Count; ++i)
        if (media.Objects[i] == object) found = i;
    return found;
}
inline void RayMediumRemove(thread RayMediumState &media, uint index) {
    if (index >= media.Count) return;
    for (uint i = index + 1u; i < media.Count; ++i) {
        media.Materials[i - 1u] = media.Materials[i];
        media.Objects[i - 1u] = media.Objects[i];
    }
    --media.Count;
}

// Approximate glass shadows by straight connections with untinted coverage alpha.
// Off glass or with blending, gather order-independent transmittance first and traverse only transmitting glass afterward.
template<bool Glass = true>
inline float3 RayTransmittance(const thread Scene &scene, const thread RayGeometry &rt, float3 origin, float3 direction, float maximum, bool transmit_glass, RayMediumState media = {}, const thread ShadowStyle *style = nullptr, float offset = 0) {
    if (maximum <= 0.0f) return float3(1);
    const bool walk_glass = Glass && transmit_glass;
    RayHitFilter filter = MakeRayHitFilter(scene, rt, walk_glass ? RayHitMode::GatherPastGlass : RayHitMode::Gather);
    if (!style && (EnableAlphaBlend || !walk_glass)) {
        if (RayOpaqueInstanceHit(scene, rt, origin, direction, maximum)) return float3(0);
        if (RayAcceptedHit(ray{origin, direction, 0.0f, maximum}, filter, true).type != intersection_type::none) return float3(0);
        if (!walk_glass) {
            if constexpr (Glass) return RayGatheredTransmittance(filter) * RayMediumAttenuation(scene, media, maximum);
            else return float3(RayGatheredTransmittance(filter));
        }
        filter.Mode = RayHitMode::Glass;
    } else filter.Mode = RayHitMode::Nearest;
    float3 weight(RayGatheredTransmittance(filter));
    float previous = 0.0f;
    ray r{origin, direction, 0.0f, maximum};
    float taken = 0.0f;
    for (uint layer = 0u; layer < 64u; ++layer) {
        const auto hit = RayAcceptedHit(r, filter);
        if (hit.type == intersection_type::none) {
            if constexpr (Glass) return weight * RayMediumAttenuation(scene, media, maximum - previous);
            else return weight;
        }
        // Resume just before the hit and skip this triangle to allow a second coincident hit.
        // Resume past the distance after two hits.
        const bool second = hit.distance == taken;
        taken = hit.distance;
        filter.Passed = second ? uint2(InvalidOffset) : uint2(hit.instance_id, hit.primitive_id);
        r.min_distance = second ? hit.distance : nextafter(hit.distance, -INFINITY);
        const auto triangle = ResolveRayTriangle(scene, rt, hit.instance_id, hit.primitive_id);
        const thread DrawData &draw = triangle.Draw;
        const uint material_index = triangle.Material(scene);
        device const PBRMaterial &material = scene.Materials(scene.View.MaterialSlot)[material_index];
        const bool glass = Glass && !material.Unlit && material.Transmission.Factor > 0.0f;
        const bool solid = glass && material.Volume.ThicknessFactor > 0.0f;
        const bool blend = material.AlphaMode == MaterialAlphaMode::Blend;
        if (!style && (!glass || !transmit_glass) && !blend && material.AlphaMode != MaterialAlphaMode::Mask) return float3(0);
        // Use coverage, tint and geometric normal at untextured boundaries and read computed alpha directly outside glass.
        // Skip shading normals, tangents and UV derivatives on this path.
        const uint tiled = material.AlphaMode == MaterialAlphaMode::Opaque ? 0u : RayTiledAlphaWord(scene, material_index);
        DecodedSurface surface{};
        if (hit.type == intersection_type::bounding_box) surface = RayPointSurface(scene, triangle, filter.PointCoordinates);
        else if ((tiled && !(glass && transmit_glass)) || (draw.CornerColor.Slot == InvalidSlot && material.BaseColorTexture.Slot == InvalidSlot && (!ReadsChannels || material.OpacityTexture.Texture.Slot == InvalidSlot) && (!glass || (material.MetallicTexture.Texture.Slot == InvalidSlot && material.Transmission.Texture.Texture.Slot == InvalidSlot && (!EnableIridescence || (material.Iridescence.Texture.Texture.Slot == InvalidSlot && material.Iridescence.ThicknessTexture.Texture.Slot == InvalidSlot)))))) {
            surface.V.MaterialIndex = material_index;
            surface.V.VertexColor = float4(1.0f);
            surface.ObjectId = triangle.ObjectId;
            if (glass && transmit_glass) {
                const Affine world = MeshletWorld(scene, draw);
                float3 positions[3];
                for (uint i = 0; i < 3; ++i) {
                    const uint corner = TriangleCornerHandle(scene.B, draw.TriangleSlot, draw.Connectivity, triangle.Triangle, i);
                    const float3 local = scene.GetLocalPosition(draw, scene.CornerVertex(draw, corner));
                    positions[i] = TransformPoint(world, local);
                }
                surface.GeometricNormal = RayGeometricNormal(scene, draw, positions[1] - positions[0], positions[2] - positions[0]);
            }
        } else surface = DecodeRaySurface(scene, rt, hit.instance_id, hit.primitive_id, hit.triangle_barycentric_coord);
        const float alpha = material.AlphaMode == MaterialAlphaMode::Opaque ? 1.0f :
                                                                              clamp(tiled && draw.PointData.Slot == InvalidSlot ? RayTiledAlpha(scene, triangle, hit.triangle_barycentric_coord, material_index, tiled) : RaySurfaceAlpha(scene, surface, material), 0.0f, 1.0f);
        if (blend && alpha == 0.0f) continue;
        const float segment = hit.distance - previous;
        if constexpr (Glass) weight *= RayMediumAttenuation(scene, media, segment);
        previous = hit.distance;
        float3 block(1);
        if (style) {
            const float d = style->Distance;
            const float w = min(style->Falloff, d);
            const float strength = w > 0 ? pow(saturate((d - hit.distance - offset) / w), style->Gamma > 0 ? style->Gamma : 1.f) : 1.f;
            block = strength * (1 - float3(style->Color));
        }
        if (!glass || !transmit_glass) {
            if (!blend || alpha == 1) return weight * (1 - block);
            weight *= 1 - alpha * block;
        } else {
            float metallic = material.MetallicFactor;
            float transmission = material.Transmission.Factor;
            float3 tint = material.BaseColorFactor.rgb * surface.V.VertexColor.rgb;
            if (material.MetallicTexture.Texture.Slot != InvalidSlot) metallic *= RaySurfaceChannel(scene, surface, material.MetallicTexture, ColorChannel::Blue);
            transmission *= 1.0f - saturate(metallic);
            if (material.Transmission.Texture.Texture.Slot != InvalidSlot) transmission *= RaySurfaceChannel(scene, surface, material.Transmission.Texture, ColorChannel::Red);
            if (material.BaseColorTexture.Slot != InvalidSlot) tint *= RaySurfaceTexel(scene, surface, material.BaseColorTexture).rgb;
            // Use exterior incidence on both sides for straight rays without internal focusing or total internal reflection.
            const float cosine = abs(dot(surface.GeometricNormal, direction));
            float3 f = RayDielectricFresnel(cosine, 1.0f / material.Ior);
            // A thin film mixes in its reflectance by its weight, as on the shaded surface.
            if (EnableIridescence && material.Iridescence.Factor > 0.0f) {
                float weight = material.Iridescence.Factor, thickness = material.Iridescence.ThicknessMaximum;
                if (material.Iridescence.Texture.Texture.Slot != InvalidSlot) weight *= RaySurfaceChannel(scene, surface, material.Iridescence.Texture, ColorChannel::Red);
                if (material.Iridescence.ThicknessTexture.Texture.Slot != InvalidSlot) thickness = mix(material.Iridescence.ThicknessMinimum, material.Iridescence.ThicknessMaximum, RaySurfaceChannel(scene, surface, material.Iridescence.ThicknessTexture, ColorChannel::Green));
                const float2 film = ThinFilmOf(material, weight, thickness);
                const float r0 = (material.Ior - 1.0f) / (material.Ior + 1.0f);
                if (film.x > 0.0f) f = mix(f, evalIridescence(1.0f, material.Iridescence.Ior, cosine, film.y, float3(r0 * r0)), film.x);
            }
            const float3 reflection = solid ? f : 2.0f * f / (1.0f + f);
            const float3 passed = saturate(transmission) * tint * (1.0f - reflection);
            weight *= style ? 1 - (blend ? alpha : 1.f) * block * (1 - passed) : blend ? mix(float3(1), passed, alpha) :
                                                                                         passed;
            if (solid) {
                const bool entering = dot(surface.GeometricNormal, direction) < 0.0f;
                if (entering && media.Count < RayMediumCapacity) {
                    media.Materials[media.Count] = material_index;
                    media.Objects[media.Count++] = surface.ObjectId;
                } else if (!entering) {
                    const uint found = RayMediumFind(media, surface.ObjectId);
                    if (found == media.Count && material.Volume.AttenuationDistance > 0.0f)
                        weight *= pow(float3(material.Volume.AttenuationColor), float3(segment / material.Volume.AttenuationDistance));
                    RayMediumRemove(media, found);
                }
            }
        }
        if (max(weight.x, max(weight.y, weight.z)) <= 0.0f) return float3(0);
    }
    return float3(0);
}
