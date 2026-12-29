#pragma once
#include "MaterialX.h"
#include "MeshLightBinding.h"
#include "RayHistory.h"
#include "RayRandom.h"
#include "SurfacePoint.metal"
#include "TextureCoordinates.h"
#include "TiledAlpha.h"
#include "tonemapping.metal"
using namespace raytracing;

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
constant bool GraphCoverage = is_function_constant_defined(EnableGraphCoverage) && EnableGraphCoverage;
#define BOUNDARY_PROGRAMS OpPrograms programs [[buffer(BufferIndex_BoundaryPrograms), function_constant(GraphCoverage)]]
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
    OpPrograms Programs;
    ulong Casters = 0u;
};
struct RayScene {
    instance_acceleration_structure Acceleration;
    device const RayTracingInstance *Instances;
    RayIntersections Intersections;
    OpPrograms Programs;
    device const float *Environment;
    texture2d_array<float> Lut;
    texture2d<float, access::read> Feedback, HistoryGeometry, HistoryNormal;
    texture2d<uint, access::read> HistoryMaterial;
    device const RayMotionTransform *Motion;
    // HistoryValid marks prior frames and ApplyMotion enables surface motion from the motion records.
    uint HistoryValid = 0u, ApplyMotion = 0u;
    float4x4 PreviousViewProj;
    float4x4 PreviousClipToWorld;
    texture2d<float, access::read> OpaqueRadiance, OpaqueGeometry, OpaqueNormal;
    texture2d<uint, access::read> OpaqueIdentity;
    float4x4 ClipToWorld;
    RayGeometry Geometry(uint casters = 0u) const { return {Acceleration, Instances, Intersections, Programs, casters}; }
};
struct RayHitFilter {
    device const BindlessSet *B;
    constant SceneViewUBO *View;
    constant ViewportThemeUbo *Theme;
    constant WorkspaceLights *Workspace;
    device const RayTracingInstance *Instances;
    ulong Casters;
    RayHitMode Mode;
    // Gather sums −log2 of uncovered fractions in RayDepthUnit steps.
    // Continue and nearest shadow queries carry just the coverage.
    uint Depth;
    // The instance and primitive of a triangle the ray passes through, or invalid for none.
    uint2 Passed;
    float2 PointCoordinates;
};
#pragma clang diagnostic pop

struct RayTriangle {
    DrawData Draw;
    uint Triangle, ObjectId, Mesh;
    uint Corner(const thread Scene &scene, uint i) const { return TriangleCornerHandle(scene.B, Draw.TriangleSlot, Draw.Connectivity, Triangle, i); }
    uint Face(const thread Scene &scene) const { return Draw.PointData.Slot != InvalidSlot ? Triangle : scene.TriangleFace(Draw, Triangle); }
    uint Material(const thread Scene &scene) const { return MeshletFaceMaterialIndex(scene, Draw, Face(scene)); }
    // Light samples and cutout tests need at most one UV set and vertex opacity.
    float3 UvOpacity(const thread Scene &scene, float2 bary, OpAttributeRef uvs, OpAttributeRef opacities = NoAttribute) const {
        const float3 w(1.f - bary.x - bary.y, bary);
        float3 result(0, 0, Held(opacities) ? 0.f : 1.f);
        for (uint i = 0; i < 3; ++i) {
            const uint corner = Corner(scene, i);
            if (Held(uvs)) result.xy += w[i] * scene.ImageUv(Draw, uvs, corner);
            if (Held(opacities)) result.z += w[i] * scene.OpacityAt(Draw, opacities, corner);
        }
        return result;
    }
};
inline RayTriangle ResolveRayTriangle(const thread Scene &scene, const thread RayGeometry &rt, uint instance_id, uint primitive_id) {
    const RayTracingInstance mapping = rt.Instances[instance_id];
    const InstanceRecord instance = scene.InstanceRecords(scene.View.InstanceRecordSlot)[mapping.InstanceSlot];
    const MeshRecord mesh = scene.MeshRecords(scene.View.MeshRecordSlot)[instance.Mesh];
    const bool point = mesh.PointData.Slot != InvalidSlot;
    return {ComposeDraw(mesh, instance, mapping.InstanceSlot, uint(point ? MeshPrimitiveTopology::Point : MeshPrimitiveTopology::Triangle)), point ? primitive_id : mapping.Triangles[primitive_id], instance.ObjectId, instance.Mesh};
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
// The topology of a splat hit, whose vertex color is the light toward the ray's origin.
constant uint RadiantTopology = 3u;
inline bool IsSplat(const thread Scene &scene, const thread DrawData &draw) { return PointShape(scene, draw).Basis == PointBasis::Gaussians; }
inline DecodedSurface RaySplatSurface(const thread Scene &scene, RayTriangle hit, float3 direction) {
    const auto draw = hit.Draw;
    float3 color = SplatColor(scene, scene.SplatsOf(draw), MeshletWorld(scene, draw).Linear.Unpack(), hit.Triangle, direction);
    if (PointShape(scene, draw).SplatFlags & SplatLinear) color = EncodeSrgb(color);
    DecodedSurface result{};
    result.Valid = true;
    result.ObjectId = hit.ObjectId;
    result.InstanceSlot = draw.FirstInstance;
    result.Topology = RadiantTopology;
    result.GeometricNormal = -direction;
    result.V.VertexColor = float4(DisplayToScene(color, true) / max(scene.View.Exposure, 1e-8f), 1.f);
    return result;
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
    const uint3 corner_ids(hit.Corner(scene, 0u), hit.Corner(scene, 1u), hit.Corner(scene, 2u));
    const auto tangents = ShadingTangents(scene, draw, ReadsTextures);
    const auto varyings = [&](uint i) {
        return TransformCorner(scene, draw, corner_ids[i], scene.CornerVertex(draw, corner_ids[i]), tangents);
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
    InterpolateTriangle(scene, result, corners, corner_ids, {weights, float3(-1, 1, 0), float3(-1, 0, 1)}, draw, ReadsTextures);
    result.PositionDx = corners[1].WorldPosition - corners[0].WorldPosition;
    result.PositionDy = corners[2].WorldPosition - corners[0].WorldPosition;
    result.GeometricNormal = RayGeometricNormal(scene, draw, result.PositionDx, result.PositionDy);
    return result;
}
inline float4 RaySurfaceTexel(const thread Scene &scene, TextureInfo tex, float2 coordinates) {
    if (!ReadsTextures) return float4(1.0f);
    const float2 uv = ApplyUvTransform(coordinates, float2(tex.UvOffset), float2(tex.UvScale), tex.UvRotation);
    return scene.SampleImageLod(tex, uv, 0.0f);
}
// The value in the texture's channel, or in glTF's channel `packed` without the TextureChannels feature.
inline float RaySurfaceChannel(const thread Scene &scene, const thread DecodedSurface &surface, TextureChannel tex, ColorChannel packed) {
    return RaySurfaceTexel(scene, tex.Texture, CoordinatesOf(scene, surface.Uvs, tex.Texture.TexCoord).Value)[uint(ReadsChannels ? tex.Channel : packed)];
}
inline float RayOpacity(const thread Scene &scene, device const PBRMaterial &m, float vertex_alpha, float2 coordinates) {
    const auto tex = m.OpacityTexture;
    const float alpha = m.BaseColorFactor.a * vertex_alpha;
    if (!ReadsTextures || tex.Texture.Slot == InvalidSlot) return alpha;
    return alpha * RaySurfaceTexel(scene, tex.Texture, coordinates)[uint(ReadsChannels ? tex.Channel : ColorChannel::Alpha)];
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
inline RayHitFilter MakeRayHitFilter(const thread Scene &scene, const thread RayGeometry &rt, RayHitMode mode = RayHitMode::Nearest) {
    return {&scene.B, &scene.View, &scene.Theme, &scene.Workspace, rt.Instances, rt.Casters, mode, 0u, uint2(InvalidOffset), float2(0)};
}
constant float RayDepthUnit = 1.0f / 65536.0f;
// Treat remaining light at or below 2⁻²⁴ as zero.
constant uint RayOpaqueDepth = 24u << 16u;
inline float RayGatheredTransmittance(const thread RayHitFilter &filter) { return filter.Depth >= RayOpaqueDepth ? 0.0f : exp2(-float(filter.Depth) * RayDepthUnit); }
inline bool ProceduralCoverage(device const PBRMaterial &m) {
    return GraphCoverage && (m.GraphInputs & (GraphOpacity | GraphDirectMask)) == GraphOpacity && m.AlphaMode != MaterialAlphaMode::Opaque;
}
inline float RayBoundaryProgram(OpPrograms programs, const thread Scene &scene, const thread RayTriangle &triangle, float2 barycentric, MaterialPattern pattern, BoundaryProgram part, float3 outgoing, thread uint *out) {
    pattern.Program.Index = part.Index;
    pattern.Program.Needs = part.Needs;
    SurfaceSample sample;
    PrepareSurface<true>(sample, scene, pattern, triangle, barycentric, 0.f);
    sample.Point.ViewDirection = outgoing;
    OpRun(programs, scene.B, pattern.Program, sample.Point, out);
    return (part.Needs & OpNeedsColor) ? sample.Point.Color.a : 1.f;
}
// Intersecting a cutout needs only vertex alpha and one texture coordinate.
inline float RayLayerAlpha(const thread Scene &scene, const thread RayTriangle &hit, float2 bary, uint index, device const PBRMaterial &m) {
    const thread DrawData &draw = hit.Draw;
    const uint word = EnableTiledAlpha ? TiledAlphaWord(scene, index) : 0u;
    const auto tex = m.OpacityTexture.Texture;
    const bool textured = ReadsTextures && tex.Slot != InvalidSlot;
    const auto opacities = m.MeshOpacity ? scene.ColorAttribute(draw, OpacityColumn) : NoAttribute;
    if (!word && !textured && draw.PointData.Slot == InvalidSlot && !Held(opacities)) return m.BaseColorFactor.a;
    TiledAlphaRead tiled;
    if (word) tiled = TiledAlphaOf(scene, index, word);
    const auto uvs = draw.PointData.Slot == InvalidSlot && (word || textured) ? scene.MeshAttribute(draw, word ? tiled.Column : FirstUvColumn + tex.TexCoord) : NoAttribute;
    const float3 sample = draw.PointData.Slot != InvalidSlot ?
        float3(0, 0, MeshFactor(m, PointColor(scene, draw, ReadPoint(scene, draw, hit.Triangle), bary.x)).a) :
        hit.UvOpacity(scene, bary, uvs, opacities);
    if (!word) return RayOpacity(scene, m, sample.z, sample.xy);
    return sample.z * TiledAlpha(tiled, sample.xy, [&](texture2d<float> image, float2 uv, uint slot) { return image.sample(scene.B.Samplers[slot], uv, level(0.f)); });
}
inline float RayCoverage(OpPrograms programs, const thread Scene &scene, const thread RayTriangle &hit, float2 bary, uint index, device const PBRMaterial &m) {
    if (!ProceduralCoverage(m)) return RayLayerAlpha(scene, hit, bary, index, m);
    const auto pattern = BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[index];
    uint value;
    const float alpha = RayBoundaryProgram(programs, scene, hit, bary, pattern, {pattern.Alpha ^ ProceduralAlpha, pattern.AlphaNeeds | OpNeedsColor}, 0, &value);
    return saturate(as_type<float>(value) * (m.MeshOpacity ? alpha : 1.f));
}
// Add optical depths so the product of uncovered fractions is independent of hit order.
inline bool RayGather(ray_data RayHitFilter &filter, float alpha) {
    filter.Depth = alpha >= 1.f ? RayOpaqueDepth : min(filter.Depth + uint(rint(-log2(1.f - alpha) / RayDepthUnit)), RayOpaqueDepth);
    return filter.Depth >= RayOpaqueDepth;
}
inline bool RayAcceptLayer(OpPrograms programs, const thread Scene &scene, const thread RayTriangle &triangle, float2 bary, uint index, device const PBRMaterial &m, ray_data RayHitFilter &filter) {
    const auto mode = filter.Mode;
    if (mode == RayHitMode::SkipTransmission && Transmissive(m)) return false;
    if (mode == RayHitMode::GatherPastGlass && Transmissive(m)) return false;
    if (mode == RayHitMode::Glass && !Transmissive(m)) return false;
    if (m.AlphaMode == MaterialAlphaMode::Opaque) return true;
    if (mode < RayHitMode::Continue && LayeredCoverage(m)) return true;
    if (m.AlphaMode == MaterialAlphaMode::Mask) return RayCoverage(programs, scene, triangle, bary, index, m) >= m.AlphaCutoff;
    // Defer texture reads to the nearest boundary. Only intersections can call the coverage program.
    if ((mode == RayHitMode::Shadow || mode == RayHitMode::Glass) && !ProceduralCoverage(m)) return true;
    const float alpha = saturate(RayCoverage(programs, scene, triangle, bary, index, m));
    if (mode == RayHitMode::Gather || mode == RayHitMode::GatherPastGlass) return RayGather(filter, alpha);
    filter.Depth = as_type<uint>(alpha);
    return true;
}
// Test every crossing to preserve coincident triangles behind rejected hits.
[[intersection(triangle, triangle_data, instancing)]]
bool RayHitAccepted(uint instance [[instance_id]], uint primitive [[primitive_id]], float2 barycentric [[barycentric_coord]], bool front [[front_facing]], ray_data RayHitFilter &filter [[payload]], OpPrograms programs [[buffer(0)]]) {
    if (all(filter.Passed == uint2(instance, primitive))) return false;
    const Scene scene{*filter.B, *filter.View, *filter.Theme, *filter.Workspace};
    const RayGeometry geometry{.Instances = filter.Instances, .Casters = filter.Casters};
    if (!scene.Includes(geometry.Casters, geometry.Instances[instance].InstanceSlot)) return false;
    const RayTriangle triangle = ResolveRayTriangle(scene, geometry, instance, primitive);
    if (RayElementHidden(scene, triangle)) return false;
    const uint material_index = triangle.Material(scene);
    device const PBRMaterial &material = scene.Materials(scene.View.MaterialSlot)[material_index];
    if (EnableMeshLights && LightOnly(scene, triangle.Draw.FirstInstance, material_index)) return filter.Mode != RayHitMode::Glass && (front || material.DoubleSided);
    if (!HasSurface(material) || (!front && !material.DoubleSided && !SolidMedium(material))) return false;
    return RayAcceptLayer(programs, scene, triangle, barycentric, material_index, material, filter);
}
struct PointIntersection {
    bool Accepted [[accept_intersection]];
    float Distance [[distance]];
};
// Meet a splat where its Gaussian peaks along the ray.
// Accept it with a probability of its opacity there, so that the nearest accepted splats average to blended ones.
inline PointIntersection RaySplatAccepted(const thread Scene &scene, const thread RayTriangle &hit, float3 origin, float3 direction, float minimum, float maximum, ray_data RayHitFilter &filter) {
    if (filter.Mode == RayHitMode::Glass) return {};
    device const auto &layers = scene.SplatsOf(hit.Draw);
    const auto splat = ToSplat(origin, direction, scene.GetLocalPosition(hit.Draw, hit.Triangle), ReadSplatAxes(scene.B, layers.Shape, hit.Triangle));
    const float t = splat.Middle;
    if (!(t >= minimum && t <= maximum)) return {};
    const float opacity = SplatOpacity(scene.B, layers.Opacities, hit.Triangle) * exp(-.5f * length_squared(splat.At(t)));
    if (opacity < LeastRayOpacity) return {};
    if (filter.Mode == RayHitMode::Gather || filter.Mode == RayHitMode::GatherPastGlass) return {RayGather(filter, opacity), t};
    const uint3 bits = as_type<uint3>(origin) * 0x9e3779b1u ^ as_type<uint3>(direction);
    uint rng = RayHash(bits.x ^ RayHash(bits.y ^ RayHash(bits.z ^ RayHash(hit.Triangle ^ RayHash(hit.Draw.FirstInstance ^ RayHash(scene.View.RayFrame))))));
    return {RayRandom(rng) < opacity, t};
}
[[intersection(bounding_box, triangle_data, instancing)]]
PointIntersection RayPointAccepted(uint instance [[instance_id]], uint primitive [[primitive_id]], float3 origin [[origin]], float3 direction [[direction]], float minimum [[min_distance]], float maximum [[max_distance]], ray_data RayHitFilter &filter [[payload]], OpPrograms programs [[buffer(0)]]) {
    if (all(filter.Passed == uint2(instance, primitive))) return {};
    const Scene scene{*filter.B, *filter.View, *filter.Theme, *filter.Workspace};
    const RayGeometry geometry{.Instances = filter.Instances, .Casters = filter.Casters};
    if (!scene.Includes(geometry.Casters, geometry.Instances[instance].InstanceSlot)) return {};
    const auto surface = ResolveRayTriangle(scene, geometry, instance, primitive);
    if (RayElementHidden(scene, surface)) return {};
    if (IsSplat(scene, surface.Draw)) return RaySplatAccepted(scene, surface, origin, direction, minimum, maximum, filter);
    const auto span = ReadPoint(scene, surface.Draw, primitive);
    const float scale = length(direction);
    const float tolerance = max(1.e-8f, .02f * max(max(span.Radius.A, span.Radius.B), max(span.Radius.C, span.Radius.D)));
    const auto hit = IntersectPoint({origin, direction / scale, minimum * scale, maximum * scale}, span, tolerance);
    if (!hit.Valid) return {};
    const uint index = surface.Material(scene);
    device const auto &material = scene.Materials(scene.View.MaterialSlot)[index];
    const auto coordinates = PointCoordinates(hit);
    if (!HasSurface(material) || !RayAcceptLayer(programs, scene, surface, coordinates, index, material, filter)) return {};
    filter.PointCoordinates = coordinates;
    return {true, hit.Distance / scale};
}
// The nearest triangle along a ray that `RayHitAccepted` accepts, or the first one found when `any`.
// A triangle's front is the side the meshes wind it from.
// Use hardware acceptance and back-face culling for opaque instances except during glass traversal, which tests every triangle.
inline auto RayAcceptedHit(const thread RayGeometry &rt, ray r, thread RayHitFilter &filter, bool any = false) {
    intersector<triangle_data, instancing> query;
    query.force_opacity(rt.Casters || filter.Mode == RayHitMode::Glass ? forced_opacity::non_opaque : forced_opacity::none);
    query.set_triangle_front_facing_winding(winding::clockwise);
    query.set_triangle_cull_mode(triangle_cull_mode::back);
    query.accept_any_intersection(any);
    return query.intersect(r, rt.Acceleration, ~0u, rt.Intersections, filter);
}
inline RayHit TraceRayHit(const thread Scene &scene, const thread RayScene &rt, float3 origin, float3 direction, bool skip_transmission = false, thread float *coverage = nullptr, thread float3 *cached_light = nullptr, thread bool *cache_hit = nullptr) {
    const RayGeometry geometry = rt.Geometry();
    RayHitFilter filter = MakeRayHitFilter(scene, geometry, coverage ? RayHitMode::Continue : skip_transmission ? RayHitMode::SkipTransmission :
                                                                                                                  RayHitMode::Nearest);
    const auto hit = RayAcceptedHit(geometry, ray{origin, direction, 0.0f, INFINITY}, filter);
    if (hit.type == intersection_type::none) return {};
    if (coverage) *coverage = as_type<float>(filter.Depth);
    if (hit.type == intersection_type::bounding_box) {
        const float2 coords = filter.PointCoordinates;
        const auto point = ResolveRayTriangle(scene, geometry, hit.instance_id, hit.primitive_id);
        auto decoded = IsSplat(scene, point.Draw) ? RaySplatSurface(scene, point, direction) : RayPointSurface(scene, point, coords);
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
    return RayAcceptedHit(rt, ray{origin, direction, 0.0f, maximum}, filter, true).type != intersection_type::none;
}
inline device const RayMediumState &RayCameraState(const thread RayScene &rt) {
    return *reinterpret_cast<device const RayMediumState *>(rt.Environment);
}
// Extinction governs the unscattered beam. Reduced scattering belongs only to spatial diffusion.
inline float3 Beam(float3 extinction, float dist) {
    if (dist <= 0.f) return float3(1);
    return isinf(dist) ? select(float3(1), float3(0), extinction > 0.f) : exp(-max(extinction, 0.f) * dist);
}
inline float3 Absorption(float3 color, float distance) {
    return distance > 0.f ? -log(saturate(color)) / distance : float3(0);
}
inline float3 RayMediumAttenuation(const thread RayMediumState &media, float length) {
    return !EnableExtinction || media.Count == 0u ? float3(1) : Beam(float3(media.Extinction[media.Count - 1u]), length);
}
struct BoundaryValues {
    ulong Inputs;
    // Compact connected outputs in PbrInput order. Only a boundary with an optical graph uses these.
    uint Words[OpticalWords];
    bool Has(PbrInput id) const { return (Inputs & PbrInputBit(id)) != 0; }
    float Value(PbrInput id, float fallback) const {
        return Has(id) ? as_type<float>(Words[PbrInputWord(Inputs, id)]) : fallback;
    }
    float3 Color(PbrInput id, float3 fallback) const {
        if (!Has(id)) return fallback;
        const auto i = PbrInputWord(Inputs, id);
        return as_type<float3>(uint3(Words[i], Words[i + 1], Words[i + 2]));
    }
};
struct OpticalBoundary {
    float3 Passed, Extinction;
    bool Solid;
};
// Untextured glass only needs its geometric normal and object identity.
inline DecodedSurface BoundarySurface(const thread Scene &scene, const thread RayGeometry &rt, const thread RayTriangle &hit, uint instance, uint primitive, float2 coordinates, device const PBRMaterial &m) {
    const thread DrawData &draw = hit.Draw;
    if (draw.PointData.Slot != InvalidSlot) return RayPointSurface(scene, hit, coordinates);
    const auto colors = MaterialColors(scene, draw, m);
    if (Held(colors.Color) || Held(colors.Opacity) || m.BaseColorTexture.Slot != InvalidSlot || m.MetallicTexture.Texture.Slot != InvalidSlot ||
        m.Volume.ThicknessTexture.Texture.Slot != InvalidSlot || m.Transmission.Texture.Texture.Slot != InvalidSlot ||
        (EnableIridescence && (m.Iridescence.Texture.Texture.Slot != InvalidSlot || m.Iridescence.ThicknessTexture.Texture.Slot != InvalidSlot)))
        return DecodeRaySurface(scene, rt, instance, primitive, coordinates);
    const auto world = MeshletWorld(scene, draw);
    float3 positions[3];
    for (uint i = 0; i < 3; ++i) positions[i] = TransformPoint(world, scene.GetLocalPosition(draw, scene.CornerVertex(draw, hit.Corner(scene, i))));
    DecodedSurface surface{};
    surface.ObjectId = hit.ObjectId;
    surface.V.VertexColor = float4(1);
    surface.GeometricNormal = RayGeometricNormal(scene, draw, positions[1] - positions[0], positions[2] - positions[0]);
    return surface;
}
// Resolve the homogeneous medium once at entry, including a camera ray's first exit.
// The straight shadow connection uses exterior incidence on both sides.
inline OpticalBoundary BoundaryAt(const thread Scene &scene, OpPrograms programs, const thread DecodedSurface &surface, const thread RayTriangle &triangle, float2 coordinates, float3 direction, uint index, device const PBRMaterial &m) {
    BoundaryValues values;
    values.Inputs = 0;
    if (GraphCoverage) {
        const auto pattern = BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[index];
        if (pattern.Optics.Index != InvalidOffset) {
            RayBoundaryProgram(programs, scene, triangle, coordinates, pattern, pattern.Optics, -direction, values.Words);
            if (m.GraphInputs & GraphDistribution) {
                const bool solid = m.GraphInputs & GraphMedium;
                return {as_type<float3>(uint3(values.Words[0], values.Words[1], values.Words[2])), solid && !(m.GraphInputs & GraphVolume) ? as_type<float3>(uint3(values.Words[3], values.Words[4], values.Words[5])) : float3(0), solid};
            }
            values.Inputs = pattern.Inputs & OpticalInputs;
        }
    }
    const auto scalar = [&](PbrInput id, float factor, TextureChannel tex, ColorChannel channel) {
        if (values.Has(id)) return values.Value(id, factor);
        return tex.Texture.Slot == InvalidSlot ? factor : factor * RaySurfaceChannel(scene, surface, tex, channel);
    };
    const float metallic = scalar(PbrInput::Metallic, m.MetallicFactor, m.MetallicTexture, ColorChannel::Blue);
    const float transmission = scalar(PbrInput::Transmission, m.Transmission.Factor, m.Transmission.Texture, ColorChannel::Red) * (1.f - saturate(metallic));
    const bool solid = scalar(PbrInput::Thickness, m.Volume.ThicknessFactor, m.Volume.ThicknessTexture, ColorChannel::Green) > 0.f;
    const float3 color = values.Color(PbrInput::AttenuationColor, float3(m.Volume.AttenuationColor));
    const float depth = values.Value(PbrInput::AttenuationDistance, m.Volume.AttenuationDistance);
    float3 tint, extinction;
    if (m.Model == SurfaceModel::OpenPbr) {
        tint = depth > 0.f ? float3(1) : color;
        const auto medium = pbrlib::OpenPbrMedium(color, depth, values.Color(PbrInput::Scatter, float3(m.OpenPbr.TransmissionScatter)), values.Value(PbrInput::ScatterAnisotropy, m.OpenPbr.TransmissionScatterAnisotropy));
        extinction = medium.Absorption + medium.Scattering;
    } else {
        tint = values.Color(PbrInput::BaseColor, m.BaseColorFactor.rgb) * MeshFactor(m, surface.V.VertexColor).rgb;
        if (!values.Has(PbrInput::BaseColor) && m.BaseColorTexture.Slot != InvalidSlot) tint *= RaySurfaceTexel(scene, m.BaseColorTexture, CoordinatesOf(scene, surface.Uvs, m.BaseColorTexture.TexCoord).Value).rgb;
        extinction = Absorption(color, depth);
    }
    const float cosine = saturate(abs(dot(surface.GeometricNormal, direction)));
    const float ior = max(values.Value(PbrInput::Ior, m.Ior), 1e-4f);
    float3 f = pbrlib::mx_fresnel_dielectric(cosine, ior);
    if (EnableIridescence && (m.Iridescence.Factor > 0.f || values.Has(PbrInput::Iridescence))) {
        const float weight = scalar(PbrInput::Iridescence, m.Iridescence.Factor, m.Iridescence.Texture, ColorChannel::Red);
        float thickness = values.Value(PbrInput::IridescenceThickness, m.Iridescence.ThicknessMaximum);
        if (!values.Has(PbrInput::IridescenceThickness) && m.Iridescence.ThicknessTexture.Texture.Slot != InvalidSlot)
            thickness = mix(m.Iridescence.ThicknessMinimum, thickness, RaySurfaceChannel(scene, surface, m.Iridescence.ThicknessTexture, ColorChannel::Green));
        const float2 film = ThinFilmOf(m, weight, thickness);
        if (film.x > 0.f) f = mix(f, pbrlib::mx_fresnel_airy(cosine, pbrlib::mx_init_fresnel_dielectric(ior, film.y, values.Value(PbrInput::FilmIor, m.Iridescence.Ior))), film.x);
    }
    const float3 reflection = solid ? f : 2.f * f / (1.f + f);
    return {saturate(transmission) * tint * (1.f - reflection), m.GraphInputs & GraphVolume ? float3(0) : extinction, solid};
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
        media.Extinction[i - 1u] = media.Extinction[i];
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
        if (RayAcceptedHit(rt, ray{origin, direction, 0.0f, maximum}, filter, true).type != intersection_type::none) return float3(0);
        if (!walk_glass) {
            if constexpr (Glass) return RayGatheredTransmittance(filter) * RayMediumAttenuation(media, maximum);
            else return float3(RayGatheredTransmittance(filter));
        }
        filter.Mode = RayHitMode::Glass;
    } else filter.Mode = RayHitMode::Shadow;
    float3 weight(RayGatheredTransmittance(filter));
    float previous = 0.0f;
    ray r{origin, direction, 0.0f, maximum};
    float taken = 0.0f;
    for (uint layer = 0u; layer < 64u; ++layer) {
        const auto hit = RayAcceptedHit(rt, r, filter);
        if (hit.type == intersection_type::none) {
            if constexpr (Glass) return weight * RayMediumAttenuation(media, maximum - previous);
            else return weight;
        }
        // Resume just before the hit and skip this triangle to allow a second coincident hit.
        // Resume past the distance after two hits.
        const bool second = hit.distance == taken;
        taken = hit.distance;
        filter.Passed = second ? uint2(InvalidOffset) : uint2(hit.instance_id, hit.primitive_id);
        r.min_distance = nextafter(hit.distance, second ? INFINITY : -INFINITY);
        const auto triangle = ResolveRayTriangle(scene, rt, hit.instance_id, hit.primitive_id);
        const uint material_index = triangle.Material(scene);
        device const PBRMaterial &material = scene.Materials(scene.View.MaterialSlot)[material_index];
        // An accepted splat hides everything behind it.
        const bool splat = hit.type == intersection_type::bounding_box && IsSplat(scene, triangle.Draw);
        const bool light_only = EnableMeshLights && LightOnly(scene, triangle.Draw.FirstInstance, material_index);
        const bool glass = walk_glass && !splat && !light_only && Transmissive(material);
        const auto coordinates = hit.type == intersection_type::bounding_box ? filter.PointCoordinates : hit.triangle_barycentric_coord;
        float alpha = 1.f;
        if (material.AlphaMode == MaterialAlphaMode::Blend && !splat && !light_only)
            alpha = ProceduralCoverage(material) ? as_type<float>(filter.Depth) : saturate(RayLayerAlpha(scene, triangle, coordinates, material_index, material));
        if (alpha == 0.f) continue;
        const float segment = hit.distance - previous;
        if constexpr (Glass) weight *= RayMediumAttenuation(media, segment);
        previous = hit.distance;
        float3 block(1);
        if (style) {
            const float d = style->Distance;
            const float w = min(style->Falloff, d);
            const float strength = w > 0 ? pow(saturate((d - hit.distance - offset) / w), style->Gamma > 0 ? style->Gamma : 1.f) : 1.f;
            block = strength * (1 - float3(style->Color));
        }
        if (!glass) {
            if (alpha == 1) return weight * (1 - block);
            weight *= 1 - alpha * block;
        } else {
            const auto surface = BoundarySurface(scene, rt, triangle, hit.instance_id, hit.primitive_id, coordinates, material);
            const auto boundary = BoundaryAt(scene, rt.Programs, surface, triangle, coordinates, direction, material_index, material);
            weight *= style ? 1 - alpha * block * (1 - boundary.Passed) : mix(float3(1), boundary.Passed, alpha);
            if (EnableExtinction && boundary.Solid) {
                const bool entering = dot(surface.GeometricNormal, direction) < 0.0f;
                if (entering) {
                    // Beyond capacity retain the innermost media, which attenuate the next segments.
                    if (media.Count == RayMediumCapacity) RayMediumRemove(media, 0u);
                    media.Extinction[media.Count] = boundary.Extinction;
                    media.Objects[media.Count++] = surface.ObjectId;
                } else {
                    const uint found = RayMediumFind(media, surface.ObjectId);
                    if (found == media.Count) weight *= Beam(boundary.Extinction, segment);
                    RayMediumRemove(media, found);
                }
            }
        }
        if (max(weight.x, max(weight.y, weight.z)) <= 0.0f) return float3(0);
    }
    return float3(0);
}
