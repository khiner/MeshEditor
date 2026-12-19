#pragma once
#include "MaterialX.h"
#include "RayHistory.h"
#include "SurfacePoint.metal"
#include "TiledAlpha.h"
#include "VisibilityDecode.metal"
#include "gpu/Hash.h"
#include "gpu/PbrFeature.h"
#include "gpu/RayEnvironment.h"
#include "gpu/RayTracingRecord.h"
#include <metal_raytracing>
using namespace raytracing;

// Select 0, 1 or 4 coordinate sets by Textures and UvSets and use 4 for unspecialized pipelines.
constant uint ShadedUvSets = !is_function_constant_defined(TexturesConstant) ? 4u : !TexturesConstant ? 0u :
    UvSetsConstant                                                                                    ? 4u :
                                                                                                        1u;
// Enable separate channels and metallic and opacity textures with TextureChannels or unspecialized pipelines.
// Otherwise use glTF channels with metallic in roughness and opacity in base color.
constant bool ReadsChannels = !is_function_constant_defined(TextureChannelsConstant) || TextureChannelsConstant;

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
    Continue,
    Shadow,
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
    // Gather sums −log2 of uncovered fractions in RayDepthUnit steps.
    // A continuation carries coverage. A nearest shadow hit packs coverage and transmission.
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
// Filter textures over the projected ray footprint using surface derivatives.
inline float HitFootprint(const thread DecodedSurface &surface, float footprint) { return footprint / max(min(length(surface.PositionDx), length(surface.PositionDy)), 1e-6f); }
// Include weighted corners for named attribute reads.
inline void HitSurfacePoint(const thread Scene &scene, const thread RayGeometry &geometry, uint4 hit, float ray_footprint, uint needs, device const OpAttributeRef *attributes, thread OpPoint &p, thread OpPoint *neighbors, thread float2 *texcoords) {
    if (!(needs & (OpNeedsPosition | OpNeedsNormal | OpNeedsTangent | OpNeedsColor | OpNeedsTexcoords)) && !attributes) return;
    const RayTriangle triangle = ResolveRayTriangle(scene, geometry, hit.x, hit.y);
    const DrawData draw = triangle.Draw;
    p.World = BindlessBuffer(Affine, scene.B, scene.View.ModelSlot) + draw.FirstInstance;
    const float2 barycentric = as_type<float2>(hit.zw);
    if (draw.PointData.Slot != InvalidSlot) {
        const auto surface = RayPointSurface(scene, triangle, barycentric);
        ParticleFields(scene, draw, triangle.Triangle, barycentric.x, surface.V.WorldPosition, surface.V.WorldNormal, surface.V.VertexColor, attributes, p, neighbors);
        return;
    }
    SurfaceCorners corners;
    uint3 corner_ids, vertex_ids;
    for (uint c = 0u; c < 3u; ++c) {
        const uint corner = TriangleCornerHandle(scene.B, draw.TriangleSlot, draw.Connectivity, triangle.Triangle, c), vertex_id = scene.CornerVertex(draw, corner);
        corner_ids[c] = corner;
        vertex_ids[c] = vertex_id;
        if (needs & OpNeedsPosition) corners.Position[c] = scene.GetLocalPosition(draw, vertex_id);
        if (needs & OpNeedsNormal) corners.Normal[c] = CornerNormal(scene, draw, corner, vertex_id, scene.CornerFace(draw, corner), false, float3(0.0f));
        if (needs & OpNeedsTangent) corners.Tangent[c] = draw.CornerTangent.Slot != InvalidSlot ? scene.CornerTangent(draw.CornerTangent, corner) : float4(0.0f);
        if (needs & OpNeedsColor) corners.Color[c] = draw.CornerColor.Slot != InvalidSlot ? scene.CornerColor(draw.CornerColor, corner) : float4(1.0f);
    }
    SurfaceFields(corners, needs, float3(1.0f - barycentric.x - barycentric.y, barycentric), p);
    if (attributes) SurfaceElements(p, scene.B, attributes, corner_ids, vertex_ids, scene.CornerFace(draw, corner_ids[0]), float3(1.0f - barycentric.x - barycentric.y, barycentric));
    if (!(needs & (OpNeedsTexcoords | OpNeedsNeighbors))) return;
    // Sample material textures with the decoded surface coordinates and derivatives.
    const DecodedSurface surface = DecodeRaySurface(scene, geometry, hit.x, hit.y, barycentric);
    const float footprint = HitFootprint(surface, ray_footprint);
    const float2 sets[4]{surface.V.TexCoord0, surface.V.TexCoord1, surface.V.TexCoord2, surface.V.TexCoord3};
    for (uint s = 0u; s < 4u && (needs & OpNeedsTexcoords); ++s) {
        texcoords[s] = sets[s];
        texcoords[4u + s] = surface.UvDx[s] * footprint;
        texcoords[8u + s] = surface.UvDy[s] * footprint;
        p.Texcoords[s] = float2(sets[s].x, 1.0f - sets[s].y);
    }
    if (!(needs & OpNeedsNeighbors)) return;
    for (uint axis = 0u; axis < 2u; ++axis) {
        thread OpPoint &neighbor = neighbors[axis];
        neighbor = p;
        if (needs & OpNeedsPosition) neighbor.Position = p.Position + (corners.Position[axis + 1u] - corners.Position[0]) * footprint;
        if (attributes) {
            neighbor.Weights[0] -= footprint;
            neighbor.Weights[axis + 1u] += footprint;
        }
        NeighborTexcoords(neighbor, texcoords, axis, 0xFu, needs);
    }
}

constant bool GraphCoverage = is_function_constant_defined(EnableGraphCoverage) && EnableGraphCoverage;
inline bool ProceduralCoverage(device const PBRMaterial &m) {
    return GraphCoverage && (m.GraphInputs & (GraphOpacity | GraphDirectMask)) == GraphOpacity && m.AlphaMode != MaterialAlphaMode::Opaque;
}
inline float2 RayGraphCoverage(OpPrograms programs, const thread Scene &scene, const thread RayGeometry &rt, uint instance, uint primitive, float2 barycentric, uint material) {
    MaterialPattern pattern = BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[material];
    pattern.Program.Index = pattern.Alpha ^ ProceduralAlpha;
    OpPoint p, neighbors[2];
    float2 texcoords[12];
    PatternPoint(p, scene.B, scene.View, pattern, neighbors, texcoords);
    const uint mesh = scene.InstanceRecords(scene.View.InstanceRecordSlot)[rt.Instances[instance].InstanceSlot].Mesh;
    HitSurfacePoint(scene, rt, uint4(instance, primitive, as_type<uint2>(barycentric)), 0.f, pattern.Program.Needs | OpNeedsColor, PatternAttributes(scene.B, pattern, mesh), p, neighbors, texcoords);
    uint values[2]{};
    OpRun(programs, scene.B, pattern.Program, p, values);
    const bool opacity = (pattern.Inputs & (1ul << uint(PbrInput::Alpha))) != 0;
    return float2(opacity ? as_type<float>(values[0]) * p.Color.a : 1.f, as_type<float>(values[uint(opacity)]));
}
// The alpha of a layer a ray crosses, from the material's pattern data, its factor alone, or else the decoded surface.
inline float RayLayerAlpha(const thread Scene &scene, const thread RayGeometry &rt, const thread RayTriangle &triangle, uint instance, uint primitive, float2 barycentric, uint material_index, device const PBRMaterial &material) {
    const uint tiled = RayTiledAlphaWord(scene, material_index);
    if (tiled && triangle.Draw.PointData.Slot == InvalidSlot) return RayTiledAlpha(scene, triangle, barycentric, material_index, tiled);
    if (triangle.Draw.CornerColor.Slot == InvalidSlot && material.OpacityTexture.Texture.Slot == InvalidSlot) return material.BaseColorFactor.a;
    return RayOcclusionAlpha(scene, rt, instance, primitive, barycentric, material);
}
// End gathering at opaque layers, masked layers meeting the cutoff and full-coverage blended layers.
// A blended layer adds -log2 of its uncovered part to the ray's depth.
inline bool RayAcceptLayer(OpPrograms programs, const thread Scene &scene, const thread RayGeometry &rt, const thread RayTriangle &triangle, uint instance, uint primitive, float2 barycentric, uint index, device const PBRMaterial &m, ray_data RayHitFilter &filter) {
    const auto mode = filter.Mode;
    if (mode < RayHitMode::Continue) {
        if (mode == RayHitMode::SkipTransmission && Transmissive(m)) return false;
        return m.AlphaMode != MaterialAlphaMode::Mask || DeferredMask(m) || RayLayerAlpha(scene, rt, triangle, instance, primitive, barycentric, index, m) >= m.AlphaCutoff;
    }
    const bool nearest = mode == RayHitMode::Shadow || mode == RayHitMode::Glass;
    if (mode >= RayHitMode::Gather && (Transmissive(m) && mode != RayHitMode::Gather) != (mode == RayHitMode::Glass)) return false;
    const bool opacity = ProceduralCoverage(m);
    const bool transmission = nearest && GraphCoverage && (m.GraphInputs & GraphTransmission);
    float2 values(1);
    if (opacity || transmission) values = RayGraphCoverage(programs, scene, rt, instance, primitive, barycentric, index);
    if (m.AlphaMode == MaterialAlphaMode::Mask || (!nearest && m.AlphaMode == MaterialAlphaMode::Blend)) {
        const float alpha = opacity ? values.x : RayLayerAlpha(scene, rt, triangle, instance, primitive, barycentric, index, m);
        if (m.AlphaMode == MaterialAlphaMode::Mask) {
            if (alpha < m.AlphaCutoff) return false;
        } else if (mode == RayHitMode::Continue) {
            filter.Depth = as_type<uint>(saturate(alpha));
        } else {
            const float uncovered = 1.f - saturate(alpha);
            filter.Depth = uncovered <= 0.f ? RayOpaqueDepth : min(filter.Depth + uint(rint(-log2(uncovered) / RayDepthUnit)), RayOpaqueDepth);
            return filter.Depth >= RayOpaqueDepth;
        }
    }
    if (nearest && (opacity || transmission)) filter.Depth = as_type<uint>(half2(saturate(values)));
    return true;
}
// Test every crossing to preserve coincident triangles behind rejected hits.
[[intersection(triangle, triangle_data, instancing)]]
bool RayHitAccepted(uint instance [[instance_id]], uint primitive [[primitive_id]], float2 barycentric [[barycentric_coord]], bool front [[front_facing]], ray_data RayHitFilter &filter [[payload]], OpPrograms programs [[buffer(0)]]) {
    if (all(filter.Passed == uint2(instance, primitive))) return false;
    const Scene scene{*filter.B, *filter.View, *filter.Theme, *filter.Workspace};
    const RayGeometry geometry = filter.Geometry;
    if (!scene.Includes(geometry.Casters, geometry.Instances[instance].InstanceSlot)) return false;
    const RayTriangle triangle = ResolveRayTriangle(scene, geometry, instance, primitive);
    if (RayElementHidden(scene, triangle)) return false;
    const uint material_index = triangle.Material(scene);
    device const PBRMaterial &material = scene.Materials(scene.View.MaterialSlot)[material_index];
    if (!front && !material.DoubleSided && !(Transmissive(material) && material.Volume.ThicknessFactor > 0.0f)) return false;
    return RayAcceptLayer(programs, scene, geometry, triangle, instance, primitive, barycentric, material_index, material, filter);
}
struct PointIntersection {
    bool Accepted [[accept_intersection]];
    float Distance [[distance]];
};
[[intersection(bounding_box, triangle_data, instancing)]]
PointIntersection RayPointAccepted(uint instance [[instance_id]], uint primitive [[primitive_id]], float3 origin [[origin]], float3 direction [[direction]], float minimum [[min_distance]], float maximum [[max_distance]], ray_data RayHitFilter &filter [[payload]], OpPrograms programs [[buffer(0)]]) {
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
    const auto coordinates = PointCoordinates(hit);
    if (!RayAcceptLayer(programs, scene, geometry, surface, instance, primitive, coordinates, index, material, filter)) return {};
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
inline RayHit TraceRayHit(const thread Scene &scene, const thread RayScene &rt, float3 origin, float3 direction, bool skip_transmission = false, thread float *coverage = nullptr, thread float3 *cached_light = nullptr, thread bool *cache_hit = nullptr) {
    const RayGeometry geometry = rt.Geometry();
    RayHitFilter filter = MakeRayHitFilter(scene, geometry, coverage ? RayHitMode::Continue : skip_transmission ? RayHitMode::SkipTransmission :
                                                                                                                  RayHitMode::Nearest);
    const auto hit = RayAcceptedHit(ray{origin, direction, 0.0f, INFINITY}, filter);
    if (hit.type == intersection_type::none) return {};
    if (coverage) *coverage = as_type<float>(filter.Depth);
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
    RayHitFilter filter = MakeRayHitFilter(scene, rt, RayHitMode::Shadow);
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
inline device const RayMediumState &RayCameraState(const thread RayScene &rt) {
    return *reinterpret_cast<device const RayMediumState *>(rt.Environment);
}
inline float3 applyVolumeAttenuation(float3 radiance, float dist, float3 color, float depth) {
    if (depth <= 0.f || dist <= 0.f) return radiance;
    color = saturate(color);
    return radiance * (isinf(dist) ? select(float3(0), float3(1), color >= 1.f) : pow(color, float3(dist / depth)));
}
inline float3 Unscattered(float3 scatter, float g, float dist) {
    const float3 extinction = max(scatter, 0.f) * (1.f - clamp(g, -1.f, 1.f));
    return isinf(dist) ? select(float3(1), float3(0), extinction > 0.f) : exp(-extinction * dist);
}
inline float3 VolumeAttenuation(pbrlib::Volume medium, float dist) {
    return isinf(dist) ? select(float3(1), float3(0), medium.Absorption > 0.f) : exp(-medium.Absorption * dist);
}
inline float3 SegmentAttenuation(device const PBRMaterial &m, float dist) {
    const auto color = float3(m.Volume.AttenuationColor);
    if (EnableOpenPbr && m.Model == SurfaceModel::OpenPbr) {
        const auto medium = pbrlib::OpenPbrMedium(color, m.Volume.AttenuationDistance, m.OpenPbr.TransmissionScatter, m.OpenPbr.TransmissionScatterAnisotropy);
        return VolumeAttenuation(medium, dist) * Unscattered(medium.Scattering, medium.Anisotropy, dist);
    }
    return applyVolumeAttenuation(float3(1), dist, color, m.Volume.AttenuationDistance);
}
inline float3 RayMediumAttenuation(const thread Scene &scene, const thread RayMediumState &media, float length) {
    if (media.Count == 0u || length <= 0.f) return float3(1);
    return SegmentAttenuation(scene.Materials(scene.View.MaterialSlot)[media.Materials[media.Count - 1u]], length);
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
    } else filter.Mode = RayHitMode::Shadow;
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
        const bool glass = Glass && Transmissive(material);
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
        const float alpha = ProceduralCoverage(material) ? float(as_type<half2>(filter.Depth).x) : material.AlphaMode == MaterialAlphaMode::Opaque ? 1.0f :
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
            const bool linked = GraphCoverage && (material.GraphInputs & GraphTransmission);
            float transmission = linked ? float(as_type<half2>(filter.Depth).y) : material.Transmission.Factor;
            float3 tint = material.BaseColorFactor.rgb * surface.V.VertexColor.rgb;
            if (material.MetallicTexture.Texture.Slot != InvalidSlot) metallic *= RaySurfaceChannel(scene, surface, material.MetallicTexture, ColorChannel::Blue);
            transmission *= 1.0f - saturate(metallic);
            if (!linked && material.Transmission.Texture.Texture.Slot != InvalidSlot) transmission *= RaySurfaceChannel(scene, surface, material.Transmission.Texture, ColorChannel::Red);
            if (material.BaseColorTexture.Slot != InvalidSlot) tint *= RaySurfaceTexel(scene, surface, material.BaseColorTexture).rgb;
            if (EnableOpenPbr && material.Model == SurfaceModel::OpenPbr)
                tint = material.Volume.AttenuationDistance > 0.f ? float3(1) : float3(material.Volume.AttenuationColor);
            // Use exterior incidence on both sides for straight rays without internal focusing or total internal reflection.
            const float cosine = abs(dot(surface.GeometricNormal, direction));
            float3 f = pbrlib::mx_fresnel_dielectric(cosine, material.Ior);
            // A thin film mixes in its reflectance by its weight, as on the shaded surface.
            if (EnableIridescence && material.Iridescence.Factor > 0.0f) {
                float weight = material.Iridescence.Factor, thickness = material.Iridescence.ThicknessMaximum;
                if (material.Iridescence.Texture.Texture.Slot != InvalidSlot) weight *= RaySurfaceChannel(scene, surface, material.Iridescence.Texture, ColorChannel::Red);
                if (material.Iridescence.ThicknessTexture.Texture.Slot != InvalidSlot) thickness = mix(material.Iridescence.ThicknessMinimum, material.Iridescence.ThicknessMaximum, RaySurfaceChannel(scene, surface, material.Iridescence.ThicknessTexture, ColorChannel::Green));
                const float2 film = ThinFilmOf(material, weight, thickness);
                if (film.x > 0.0f) f = mix(f, pbrlib::mx_fresnel_airy(cosine, pbrlib::mx_init_fresnel_dielectric(material.Ior, film.y, material.Iridescence.Ior)), film.x);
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
                    if (found == media.Count) weight *= SegmentAttenuation(material, segment);
                    RayMediumRemove(media, found);
                }
            }
        }
        if (max(weight.x, max(weight.y, weight.z)) <= 0.0f) return float3(0);
    }
    return float3(0);
}
