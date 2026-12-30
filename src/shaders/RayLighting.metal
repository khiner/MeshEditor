#pragma METAL fp math_mode(relaxed)
#pragma once
#include "PbrLighting.h"
#include "RayPatternHits.h"
#include "RayReuse.h"
#include "RayWork.h"
#include "gpu/FragmentList.h"
#include "gpu/RayLightingPushConstants.h"

// Trace coat with reflection, diffuse transmission with diffuse and sheen with diffuse when available or reflection otherwise.
constant bool TraceCoat = EnableClearcoat && TraceReflections;
constant bool TraceDiffuseTransmission = EnableDiffuseTrans && TraceDiffuse;
constant bool TraceSheen = EnableSheen && (TraceReflections || TraceDiffuse);
constant bool TraceExtraLobes = TraceCoat || TraceDiffuseTransmission || TraceSheen;
// Skip underlying surface reads without blending.
constant bool OpaqueBase = !EnableAlphaBlend;

inline bool HasDirectionalRays() {
    return EnableMaterialXSurface || RayNeedsSpecialShading(EnableAnisotropy, EnableFuzz, EnableDiffuseRoughness, TraceDiffuse);
}

// The surface graph already accounts for the entry interface. Trace the exit
// and integrate the medium along the refracted segment only once.
__attribute__((always_inline)) inline eevee_glass::Closure PrepareGlass(const thread PbrContext &ctx, const thread RayScene &rt, thread float3 *lighting = nullptr) {
    const thread Scene &scene = ctx.S;
    float4 base, unlit;
    ShadeUnlit<false>(scene, scene.View, ctx, uint(MeshPrimitiveTopology::Triangle), 0, base, unlit);
    auto surface = EvaluatePbrMaterial<false, true>(scene, scene.View, ctx, base, rt.Lut, &rt);
    device const auto &m = *surface.Material;
    eevee_glass::Closure cl{};
    cl.Position = ctx.In.WorldPosition;
    cl.N = surface.N;
    cl.V = surface.V;
    cl.Ior = max(surface.Ior, 1e-4f);
    cl.Roughness = surface.Roughness;
    cl.Thickness = m.Volume.Shape == ThicknessShape::Slab ? -surface.Thickness : surface.Thickness;
    cl.Reflection = surface.SpecularAlbedo;
    const float exit = saturate(surface.ExitThroughput);
    cl.Transmission = surface.TransmissionWeight * exit;
    float3 scattered(0);
    float distance = 0;
    if (cl.Thickness == 0.f) {
        // Sum internal reflections between the two interfaces of a thin sheet.
        const float reflectance = 1.f - exit;
        const float3 bounce = surface.TransmissionTint * reflectance;
        cl.Transmission /= max(1.f - bounce * bounce, 1e-6f);
        cl.Reflection += cl.Transmission * bounce;
    } else {
        distance = max(0.f, cl.transmission_distance());
        if (surface.OpenPbr) {
            const auto medium = surface.Medium;
            if (ctx.InstanceSlot != InvalidOffset && any(medium.Absorption + medium.Scattering > 0.f)) {
                const float3 l = cl.direction();
                const auto hit = ObjectBoundary(ctx, rt, ray{RayOrigin(cl.Position, ctx.GeometricNormal, l), l, 0.f, INFINITY});
                if (hit.Distance > 0.f) distance = hit.Distance;
            }
            cl.Transmission *= Beam(medium.Absorption, distance);
            if (EnableDiffuseTrans) {
                const float3 remaining = Beam(medium.Scattering, distance);
                scattered = cl.Transmission * (1.f - remaining);
                cl.Transmission *= remaining;
            }
        } else {
            cl.Transmission *= MediumAttenuation(ctx, m, distance);
        }
    }
    if (lighting) {
        // The two deferred rays supply base reflection and transmission. Keep the other lobes and emission.
        surface.Transmission = 0.f;
        float3 direct = DirectLighting(scene, ctx, rt, surface, false, !ctx.Secondary);
        surface.SpecularAlbedo = 0.f;
        const auto image = ImageLight(scene, scene.View, ctx, surface);
        if (EnableOpenPbr && EnableDiffuseTrans && any(scattered > 0.f)) {
            const float g = saturate(.5f + .5f * surface.Medium.Anisotropy);
            direct += ScatterLight(scene, ctx, rt, scattered, float3(.25f * distance), float3(g), distance, RaySeed(scene, ctx));
        }
        *lighting = PbrSurfaceColor(scene, scene.View, ctx, surface, direct + image.Diffuse + image.Glossy, image.Occlusion).rgb;
    }
    return cl;
}

struct RayClosureWeights {
    float4 Reflection, Transmission, GlassShape, Coat, DiffuseTransmission, Sheen;
    float2 CoatNormal;
    float3 LocalGlow;
    float Holdout;
};
inline RayClosureWeights GlassWeights(const thread eevee_glass::Closure &cl) {
    return {float4(cl.Reflection, cl.Roughness), float4(cl.Transmission, cl.roughness(1u)), float4(EncodeRayNormal(cl.N), cl.Roughness, cl.Thickness)};
}

// Return the light of volumes along a stretch of a ray and the part of the light from its end that they pass.
__attribute__((noinline)) VolumeLightSum CrossVolumes(const thread Scene &scene, float3 origin, float3 direction, float end, bool domes, bool primary = false) {
    constant SceneViewUBO &view = scene.View;
    const bool perspective = view.ScreenPixelScale > 0.f;
    VolumeMarchInput in{};
    in.Primary = primary;
    in.Ray = {origin, direction, 0.f, end, perspective ? view.ScreenPixelScale * distance(float3(view.CameraPosition), origin) : -view.ScreenPixelScale, perspective ? view.ScreenPixelScale : 0.f};
    uint rng = VolumeSeed(in.Ray, view.RayFrame);
    in.Jitter = RayRandom(rng);
    in.Moment = RayRandom(rng);
    VolumeLightSum sum;
    MarchVolumes(scene, in, sum, rng);
    ScatterBackground(scene, direction, end < VolumeFar, sum, domes);
    return sum;
}
// Return the light from the end of a stretch of a ray after the volumes along it.
inline float3 ThroughVolumes(const thread Scene &scene, float3 origin, float3 direction, float end, float3 light, bool domes = true) {
    if (!EnableVolumes || !scene.View.Volumes.Count || end <= 0.f) return light;
    const auto crossed = CrossVolumes(scene, origin, direction, end, domes);
    return crossed.Light + crossed.Transmittance * light;
}
// Glass bends a ray toward its assumed exit.
inline float3 ThroughGlass(const thread Scene &scene, float3 position, float3 exit, float3 light) {
    const float inside = distance(position, exit);
    return inside > 0.f ? ThroughVolumes(scene, position, (exit - position) / inside, inside, light) : light;
}

// Inlining breaks GPU compilation of PbrRaySpecial with transmission, alpha blending and no scene lights.
__attribute__((noinline)) float3 ShadeCoverageLayer(const thread Scene &scene, const thread RayScene &rt, const thread DecodedSurface &surface, float3 direction, float footprint, float coverage, bool allow_feedback, uint pattern_word, float3 emission_weight) {
    device const PBRMaterial &m = scene.Materials(scene.View.MaterialSlot)[surface.V.MaterialIndex];
    PbrContext ctx{scene, surface.V};
    ctx.SetSurface(surface, pattern_word);
    ctx.Secondary = ctx.Opaque = true;
    ctx.EmissionWeight = emission_weight;
    ctx.Outgoing = -direction;
    ctx.Footprint = HitFootprint(surface.PositionDx, surface.PositionDy, footprint);

    float3 color(0);
    if (EnableTransmission && DeferredGlass(m)) {
        // Secondary deferred glass uses the environment probe, as EEVEE's probe fallback does.
        const auto cl = PrepareGlass(ctx, rt, &color);
        float3 origin, exit;
        const float4 reflected = eevee_glass::generate(cl, 0u, float2(0), origin);
        const float4 refracted = eevee_glass::generate(cl, 1u, float2(0), exit);
        color += cl.Reflection * ThroughVolumes(scene, origin, reflected.xyz, VolumeFar, getSpecularSample(scene, reflected.xyz, cl.Roughness * float(max(scene.View.Ibl.SpecularEnvMipCount, 1u) - 1u)).rgb, false);
        if (dot(refracted.xyz, refracted.xyz) > 0.0f) {
            const float3 light = getSpecularSample(scene, refracted.xyz, cl.roughness(1u) * float(max(scene.View.Ibl.SpecularEnvMipCount, 1u) - 1u)).rgb + DomeBackground(scene, refracted.xyz, cl.roughness(1u), surface.InstanceSlot, true);
            color += cl.Transmission * ThroughGlass(scene, origin, exit, ThroughVolumes(scene, exit, refracted.xyz, VolumeFar, light));
        }
    } else if (coverage > 0.0f || (EnableUsdPreview && TransparentSurface(m))) {
        const bool cached = rt.HistoryValid && allow_feedback && RayCameraState(rt).Count == 0u && dot(surface.GeometricNormal, -direction) * dot(surface.GeometricNormal, float3(scene.View.CameraPosition) - surface.V.WorldPosition) > 0.0f && coverage >= 1.0f &&
            RayFeedback(rt.Feedback, rt.HistoryGeometry, rt.HistoryNormal, rt.HistoryMaterial, rt.Motion, rt.PreviousViewProj, rt.PreviousClipToWorld, rt.ApplyMotion,
                        surface.V.WorldPosition, surface.GeometricNormal, surface.InstanceSlot, surface.V.MaterialIndex, color);
        if (cached) color /= max(scene.View.Exposure, 1e-8f);
        else color = ShadeSecondary(scene, ctx, uint(MeshPrimitiveTopology::Triangle), float2(0), rt).rgb;
    }
    return color;
}
// A blended surface's alpha: the alpha its pattern computed at `pattern_word`, or else the material's.
inline float RayBlendAlpha(const thread Scene &scene, const thread DecodedSurface &surface, device const PBRMaterial &m, uint pattern_word) {
    if (EnablePatterns && pattern_word != 0u) {
        PbrContext ctx{scene, surface.V};
        ctx.PatternWord = pattern_word;
        if (ctx.Computes(PbrInput::Alpha)) {
            const float alpha = ctx.Computed(PbrInput::Alpha) * MeshFactor(m, surface.V.VertexColor).a;
            return DeferredMask(m) ? step(m.AlphaCutoff, alpha) : alpha;
        }
    }
    return RayOpacity(scene, m, MeshFactor(m, surface.V.VertexColor).a, CoordinatesOf(scene, surface.Uvs, m.OpacityTexture.Texture.TexCoord).Value);
}
struct RayCameraPixel {
    uint2 Pixel;
    VisibilityShadingPushConstants Visibility;
    // Both leave transparent pixels. Only the fraction that misses the scene sees the world.
    float Hole, Holdout;
};
// Return the first pattern word for identity in the pixel fragment list or zero for missing surfaces.
inline uint LayerPatternWord(const thread Scene &scene, const thread RayScene &rt, const thread RayCameraPixel &camera, uint4 identity, uint material) {
    constant SceneViewUBO &view = scene.View;
    if (!EnablePatterns || view.FragmentCapacity == 0u || BindlessBuffer(MaterialPattern, scene.B, view.PatternSlot)[material].Program.Index == InvalidOffset) return 0u;
    const RayTracingInstance mapping = rt.Instances[identity.x];
    const uint triangle = mapping.Triangles ? mapping.Triangles[identity.y] : identity.y;
    device const uint *words = BindlessBuffer(uint, scene.B, view.FragmentListSlot);
    for (uint entry = words[FragmentHead(view, camera.Pixel)]; entry != FragmentListEnd; entry = words[FragmentEntryWord(view, entry) + 1u]) {
        const ResolvedVisibility listed = ResolveVisibilityPrimitive(words[FragmentEntryWord(view, entry)], scene.B, view, camera.Visibility);
        if (listed.Valid && !MeshletCoarse(listed.Meshlet) && listed.Draw.FirstInstance == mapping.InstanceSlot && listed.Payloads.TriangleIds[listed.Meshlet.TriangleOffset + (mapping.Triangles ? listed.LocalTriangle : listed.LocalTriangle / 2u)] == triangle) {
            return PatternFragmentWord(view, entry);
        }
    }
    return 0u;
}
// Secondary lighting uses native shading at the Metal geometry hit.
// Use pattern_word for first-surface inputs and data reads for deeper surfaces.
// Read computed inputs for all camera hits including identity from the pixel fragment list.
inline float3 TraceRayRadiance(const thread Scene &scene, const thread RayScene &rt, DecodedSurface surface, float3 origin, float3 direction, float footprint, const thread RayMediumState *initial_media, float initial_distance, thread RayCameraPixel *camera, uint pattern_word, uint4 identity = uint4(InvalidOffset), uint transmission_receiver = InvalidOffset, float3 emission_weight = float3(1)) {
    float3 result(0), throughput = initial_media ? RayMediumAttenuation(*initial_media, initial_distance) : float3(1);
    float uncovered = 1.0f, continued_alpha = 1.0f;
    // Camera rays have the pixel's fragment list. Deeper secondary hits have no
    // pattern words, so evaluate their coverage in the intersection function.
    const bool continue_coverage = !camera && (GraphCoverage || EnableTiledAlpha);
    for (uint depth = 0u; depth < 64u; ++depth) {
        if (const float end = surface.Valid ? distance(origin, surface.V.WorldPosition) : VolumeFar; EnableVolumes && scene.View.Volumes.Count && end > 0.f) {
            const auto crossed = CrossVolumes(scene, origin, direction, end, camera || transmission_receiver != InvalidOffset, EnableMatte && camera);
            if (EnableMatte && camera) camera->Holdout += uncovered * crossed.Holdout;
            result += throughput * crossed.Light;
            throughput *= crossed.Transmittance;
            uncovered *= dot(crossed.Transmittance, float3(1.f / 3.f));
        }
        if (!surface.Valid) {
            if (camera) camera->Hole = uncovered;
            else {
                result += throughput * getSpecularSample(scene, direction, 0.0f).rgb;
                if (transmission_receiver != InvalidOffset) result += throughput * DomeBackground(scene, direction, 0.f, transmission_receiver, true);
            }
            break;
        }
        // Continuing through a coverage hole is still a camera ray. Reflections and shadow rays retain these objects.
        const uint state = EnableMatte && camera ? scene.InstanceStates(scene.View.InstanceStateSlot)[surface.InstanceSlot] : 0u;
        if (state & InstanceCameraHidden) {
            origin = RayOrigin(surface.V.WorldPosition, surface.GeometricNormal, direction);
            const RayHit next = TraceRayHit(scene, rt, origin, direction);
            surface = next.Surface;
            identity = next.Identity;
            continue;
        }
        const bool matte = EnableMatte && (state & InstanceMatte);
        if (surface.Topology == RadiantTopology) {
            if (matte) camera->Holdout += uncovered;
            else result += throughput * surface.V.VertexColor.rgb;
            break;
        }
        device const PBRMaterial &m = scene.Materials(scene.View.MaterialSlot)[surface.V.MaterialIndex];
        const uint word = depth == 0u && pattern_word != 0u ? pattern_word : camera && identity.x != InvalidOffset ? LayerPatternWord(scene, rt, *camera, identity, surface.V.MaterialIndex) :
                                                                                                                     0u;
        const uint mesh_light = EnableMeshLights ? MeshLightIndex(scene, surface.InstanceSlot) : InvalidOffset;
        if (!matte && LightOnlyAt(scene, mesh_light, surface.V.MaterialIndex)) {
            if (any(emission_weight > 0)) result += throughput * emission_weight * MeshRadiance(scene, mesh_light, -direction);
            break;
        }
        float coverage = 1.f;
        if (EnableAlphaBlend && LayeredCoverage(m)) {
            if (continue_coverage && depth) coverage = m.AlphaMode == MaterialAlphaMode::Blend ? continued_alpha : 1.f;
            else coverage = saturate(RayBlendAlpha(scene, surface, m, word));
        }
        if (matte) camera->Holdout += uncovered * coverage;
        else {
            const float3 color = ShadeCoverageLayer(scene, rt, surface, direction, footprint, coverage, !camera && mesh_light == InvalidOffset, word, mesh_light != InvalidOffset ? emission_weight : float3(1));
            result += throughput * (EnableUsdPreview ? ForegroundWeight(m, coverage) : coverage) * color;
        }
        if (coverage >= 1.0f) break;
        throughput *= 1.0f - coverage;
        uncovered *= 1.0f - coverage;
        const float3 position = surface.V.WorldPosition;
        origin = RayOrigin(position, surface.GeometricNormal, direction);
        const RayHit next = TraceRayHit(scene, rt, origin, direction, false, continue_coverage ? &continued_alpha : nullptr);
        surface = next.Surface;
        identity = next.Identity;
    }
    return result;
}

// Reuse ray origin storage and the list entry for the first hit requiring computed inputs.
// Reserve entries with one atomic per nonempty SIMD group.
inline void DeferPatternHit(device uint *hits, device RayLightingSample &sample, uint queue_index, uint4 hit, float footprint) {
    sample.OriginFootprint = float4(as_type<float3>(hit.xyz), footprint);
    const uint rank = simd_prefix_exclusive_sum(1u), count = simd_sum(1u);
    uint first = 0u;
    if (simd_is_first()) first = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(hits), count, memory_order_relaxed);
    const uint at = simd_broadcast_first(first) + rank;
    hits[PatternHitEntries + 2u * at] = queue_index;
    hits[PatternHitEntries + 2u * at + 1u] = hit.w;
}

// Check the sampled direction against the lobe's side of the geometric surface.
__attribute__((always_inline)) inline bool SampleFacing(const thread PbrContext &ctx, const thread PbrClosure &cl, float3 L) {
    const bool transmitted = TraceDiffuse && cl.DiffuseTransmission > 0.0f && dot(cl.N, L) < 0.0f;
    const float geometric_side = dot(ctx.GeometricNormal, L) * dot(ctx.GeometricNormal, cl.V);
    if (cl.HasSurface()) return geometric_side != 0;
    return (transmitted ? -geometric_side : geometric_side) > 0.0f;
}

inline float TraceRoughness(const thread PbrClosure &cl) { return cl.HasClearcoat ? min(cl.Roughness, cl.ClearcoatRoughness) : cl.Roughness; }
// Weight blended surface lighting by coverage and use unit weight otherwise.
inline float SurfaceCoverage(device const PBRMaterial &m, float4 base_color) { return EnableAlphaBlend && (m.AlphaMode == MaterialAlphaMode::Blend || (EnablePatterns && DeferredMask(m))) ? saturate(base_color.a) : 1.0f; }

inline float LightingCoverage(device const PBRMaterial &m, float4 base) {
    return EnableUsdPreview && TransparentSurface(m) ? 1.f : SurfaceCoverage(m, base);
}

// Use the spare bits of the ray flags for the fraction of the response that sees local emission.
// Pure diffuse and mirror paths encode exactly. Mixed rays can have different weights per channel.
inline float RaySampleFlags(bool valid, bool glass, float scale, float3 appearance = float3(0)) {
    const uint3 share = uint3(rint(saturate(appearance) * 15.f));
    const uint rgb = EnableMeshLights ? (share.x << 4u) | (share.y << 8u) | (share.z << 12u) : 0u;
    return as_type<float>(RaySampleActive | (valid ? RaySampleValid : 0u) | (glass ? RaySampleGlass : 0u) | rgb | (uint(as_type<ushort>(half(min(scale, 65504.0f)))) << 16u));
}
inline float3 MirrorShare(float3 mirror, float3 total) {
    return mirror / max(total, 1e-30f);
}

// Return the weighted response and sampling density. Evaluate both in one walk of a distribution graph.
inline float4 IndirectResponse(const thread PbrContext &ctx, const thread PbrClosure &cl, const thread RayScene &rt, RayLobeWeights weights, float3 L, float3 radiance, float reflection_weight, float sky_weight = 0, thread float3 *appearance = nullptr) {
    const auto mixture = [&](float p) {
        if (sky_weight == 0) return p;
        constant auto &view = ctx.S.View;
        return (1 - sky_weight) * p + sky_weight * RayEnvironmentPdf(BindlessBuffer(float, ctx.S.B, view.WorldDistribution), view.EnvRotation.Unpack() * L);
    };
    // Traced lobe weights already include the roughness fade. Separate their mirror share in full.
    const float split = EnableMeshLights && appearance && ctx.S.View.MeshLightCount ? 1.f : 0.f;
    if (cl.HasSurface()) {
        if (!SampleFacing(ctx, cl, L)) return float4(0);
        float density = 0;
        const auto l = ReflectLight(cl, {L, L, radiance, false, {}}, {}, rt.Lut, TraceDiffuse, 1, 1, &density, split);
        const float pdf = mixture(weights.Total > 0 ? density / weights.Total : 0);
        const float3 total = l.Diffuse + l.Glossy + l.Mirror;
        if (split > 0) *appearance = MirrorShare(l.Mirror, total);
        return pdf > 0 ? float4(total / pdf, pdf) : float4(0);
    }
    const float pdf = mixture(SamplePdf(cl, weights, L));
    if (pdf <= 0 || !SampleFacing(ctx, cl, L)) return float4(0);
    const auto l = ReflectLight(cl, {L, L, radiance / pdf, false, {}}, {}, rt.Lut, TraceDiffuse, 1, 1, nullptr, split);
    const float3 total = l.Diffuse + (l.Glossy + l.Mirror) * reflection_weight;
    if (split > 0) *appearance = MirrorShare(l.Mirror * reflection_weight, total);
    return float4(total, pdf);
}

// Store the response divided by the mixture density in the position field. The ray origin
// holds the unshifted position until intersection, then holds the identity of a deferred hit.
inline RayLightingSample SampleIndirect(const thread Scene &scene, const thread PbrContext &ctx, const thread RayScene &rt) {
    float4 base_color, unlit;
    if (ShadeUnlit<false>(scene, scene.View, ctx, uint(MeshPrimitiveTopology::Triangle), float2(0), base_color, unlit)) return {};
    const PbrClosure cl = EvaluatePbrMaterial<false>(scene, scene.View, ctx, base_color, rt.Lut, &rt);
    constant SceneViewUBO &view = scene.View;
    const float reflection_weight = TracedReflection(TraceRoughness(cl), view);
    const RayLobeWeights weights = SampleWeights(cl, reflection_weight, TraceDiffuse);
    uint rng = RaySeed(scene, ctx);
    const float2 u = float2(RayRandom(rng), RayRandom(rng));
    const float component = RayRandom(rng);
    const float environment_weight = any(float3(view.EnvIntensity) > 0.0f) && (weights.Diffuse > 0.0f || weights.Sheen > 0.0f || weights.Fuzz > 0.0f || cl.Roughness > 0.15f) ? 0.5f : 0.0f;
    const float3 L = RayRandom(rng) < environment_weight ? transpose(view.EnvRotation.Unpack()) * SampleRayEnvironment(BindlessBuffer(float, scene.B, view.WorldDistribution), float2(RayRandom(rng), RayRandom(rng))) : SampleLobe(cl, weights, u, component);
    float3 appearance(0);
    const float4 response = IndirectResponse(ctx, cl, rt, weights, L, float3(LightingCoverage(*cl.Material, base_color)), reflection_weight, environment_weight, &appearance);
    if (response.w <= 0) return {};
    return {float4(L, 1 / response.w), float4(ctx.In.WorldPosition, 0), float4(response.rgb, RaySampleFlags(true, false, 1, appearance))};
}

// Accumulate coverage-weighted neighbor samples reflected by this pixel's closure.
inline void ShadeReuse(const thread Scene &scene, const thread PbrContext &ctx, const thread RayScene &rt, thread RaySpatialReuse &reuse) {
    float4 base_color, unlit;
    if (ShadeUnlit<false>(scene, scene.View, ctx, uint(MeshPrimitiveTopology::Triangle), float2(0), base_color, unlit)) return;
    const PbrClosure cl = EvaluatePbrMaterial<false>(scene, scene.View, ctx, base_color, rt.Lut, &rt);
    constant SceneViewUBO &view = scene.View;
    const float reflection_weight = TracedReflection(TraceRoughness(cl), view);
    const uint ray_count = (reflection_weight > 0.0f || TraceDiffuse) ? reuse.Count : 0u;
    const RayLobeWeights weights = SampleWeights(cl, reflection_weight, TraceDiffuse);
    const float coverage = LightingCoverage(*cl.Material, base_color);
    for (uint i = 0u; i < ray_count; ++i) {
        float3 L;
        if (!reuse.Sample(i, L)) continue;
        const float4 response = IndirectResponse(ctx, cl, rt, weights, L, reuse.Radiance, reflection_weight);
        if (response.w > 0) reuse.Accumulate(response.rgb * coverage, response.w);
    }
}

// Multiply traced GGX and diffuse reflections by their deferred closure weights.
struct DeferredClosure {
    float3 N, Reflection, Diffuse;
    float Roughness;
};
// Returns the direction of a ray of a diffuse or GGX lobe about `n`, and its inverse probability.
inline float4 DeferredSample(float3 n, float roughness, float3 v, bool diffuse, float2 noise) {
    if (diffuse) {
        const float3 direction = DiffuseSample(n, noise, false);
        return float4(direction, M_PI_F / max(dot(n, direction), 1e-8f));
    }
    const auto sample = GgxSample(n, v, GgxAlpha(roughness), float2(1.0f - noise.x, noise.y));
    return float4(sample.direction, sample.pdf > 0.0f ? 1.0f / sample.pdf : 0.0f);
}

enum class DeferredKind : uint { Ggx,
                                 Diffuse,
                                 Sheen };
struct DeferredSharedLobe {
    float3 N;
    float Roughness;
    DeferredKind Kind;
    float Weight;
};
inline float DeferredSharedPdf(DeferredSharedLobe lobe, float3 v, float3 direction) {
    return lobe.Kind == DeferredKind::Ggx  ? GgxPdf(lobe.N, v, direction, GgxAlpha(lobe.Roughness)) :
        lobe.Kind == DeferredKind::Diffuse ? DiffusePdf(lobe.N, direction, 0.0f) :
                                             SheenPdf(lobe.N, direction);
}
// Select lobes by mean color weight and retain their integrated values.
// A lobe that faces away from the shading normal `N` scatters through the surface.
struct DeferredRay {
    float3 N;
    DeferredSharedLobe Lobes[3];
    float3 Weights[3];
    float Albedo[3];
    uint Count;
    float Total;
    void Add(float3 n, float roughness, DeferredKind kind, float3 weight, float albedo) {
        if (all(weight <= float3(0))) return;
        Lobes[Count] = {n, roughness, kind, max(dot(weight, float3(1.0f / 3.0f)), 1e-6f)};
        Total += Lobes[Count].Weight;
        Weights[Count] = weight;
        Albedo[Count++] = albedo;
    }
    // The sum of the lobes' weighted values for a ray direction, each value normalized to integrate to one.
    // A GGX or diffuse lobe's normalized value is its probability.
    float3 Value(float3 v, float3 direction, thread float3 *mirror = nullptr) const {
        float3 value(0);
        for (uint i = 0u; i < Count; ++i) {
            const DeferredSharedLobe lobe = Lobes[i];
            const float3 n = lobe.N;
            const float NdotL = dot(n, direction);
            const float f = lobe.Kind != DeferredKind::Sheen ? DeferredSharedPdf(lobe, v, direction) :
                NdotL > 0.0f                                 ? SheenValue(SheenAlpha(lobe.Roughness), NdotL, saturate(dot(n, v)), saturate(dot(n, normalize(direction + v)))) / Albedo[i] :
                                                               0.0f;
            value += Weights[i] * f;
            if (EnableMeshLights && mirror && lobe.Kind == DeferredKind::Ggx && MeshMirror(lobe.Roughness)) *mirror += Weights[i] * f;
        }
        return value;
    }
};
// Samples the mixture of the ray's lobes in proportion to their weights, with `select` choosing the lobe.
// Returns the direction and the inverse probability of the mixture, and whether the chosen lobe scatters through the surface.
inline float4 DeferredSharedSample(const thread DeferredRay &ray, float3 v, float2 noise, float select, thread bool &transmit) {
    const thread DeferredSharedLobe *lobes = ray.Lobes;
    const uint count = ray.Count;
    float target = select * ray.Total;
    uint chosen = count - 1u;
    for (uint i = 0u; i + 1u < count; ++i) {
        if (target < lobes[i].Weight) {
            chosen = i;
            break;
        }
        target -= lobes[i].Weight;
    }
    const DeferredSharedLobe lobe = lobes[chosen];
    const float3 direction = lobe.Kind == DeferredKind::Ggx ? DeferredSample(lobe.N, lobe.Roughness, v, false, noise).xyz :
        lobe.Kind == DeferredKind::Diffuse                  ? DiffuseSample(lobe.N, noise, false) :
                                                              SheenSample(lobe.N, noise);
    float pdf = 0.0f;
    for (uint i = 0u; i < count; ++i) pdf += lobes[i].Weight / ray.Total * DeferredSharedPdf(lobes[i], v, direction);
    transmit = dot(lobe.N, ray.N) < 0.0f;
    return float4(direction, pdf > 0.0f ? 1.0f / pdf : 0.0f);
}
// Reconstruct lobes from weight, shading normal, guide roughness and extra lobe weights.
// Trace base and coat together and diffuse reflection and transmission together, with sheen on diffuse when available or reflection otherwise.
inline DeferredRay DeferredLobes(constant SceneViewUBO &view, uint lobe, uint2 pixel, float4 guide, float3 v, texture2d<float, access::read> weight, texture2d<float, access::read> normal, texture2d<float, access::read> coat_weight, texture2d<float, access::read> coat_normal, texture2d<float, access::read> diffuse_transmission_weight, texture2d<float, access::read> sheen_weight) {
    DeferredRay ray{.N = DecodeRayNormal(normal.read(pixel).xy)};
    const float3 n = ray.N;
    const bool coated = TraceCoat && lobe == 0u, transmits = TraceDiffuseTransmission && lobe == 1u, sheen_lobe = TraceSheen && lobe == (TraceDiffuse ? 1u : 0u);
    const float4 coat = coated ? coat_weight.read(pixel) : float4(0), sheen = sheen_lobe ? sheen_weight.read(pixel) : float4(0);
    const float3 transmitted = transmits ? diffuse_transmission_weight.read(pixel).rgb : float3(0);
    const float roughness = RayGuideBaseRoughness(guide);
    const float traced = lobe == 0u && view.RayFastGI ? RayFastGiTraced(roughness, view.RayReflections, view.RayMaxRoughness) : 1.0f;
    ray.Add(n, roughness, lobe ? DeferredKind::Diffuse : DeferredKind::Ggx, max(weight.read(pixel).rgb - coat.rgb - sheen.rgb - transmitted, 0.0f) * traced, 1.0f);
    if (coated) ray.Add(DecodeRayNormal(coat_normal.read(pixel).xy), coat.a, DeferredKind::Ggx, coat.rgb, 1.0f);
    if (transmits) ray.Add(-n, 1.0f, DeferredKind::Diffuse, transmitted, 1.0f);
    if (sheen_lobe) ray.Add(n, sheen.a, DeferredKind::Sheen, sheen.rgb, SheenAlbedo(sheen.a, saturate(dot(n, v))));
    return ray;
}

// Store deferred closures in opaque for indirect rays and use image-based lighting elsewhere.
// Store coat normal and coat, diffuse transmission and sheen weights in extra for scenes tracing these lobes.
inline float4 ShadeDirect(const thread Scene &scene, const thread PbrContext &ctx, const thread RayScene &rt, thread DeferredClosure *opaque, thread RayClosureWeights *extra, thread float &roughness, thread float3 &glow) {
    float4 base_color, unlit;
    if (ShadeUnlit<false>(scene, scene.View, ctx, uint(MeshPrimitiveTopology::Triangle), float2(0), base_color, unlit)) {
        if (EnableMeshLights) glow = unlit.rgb;
        return unlit;
    }
    const PbrClosure cl = EvaluatePbrMaterial<false>(scene, scene.View, ctx, base_color, rt.Lut, &rt);
    constant SceneViewUBO &view = scene.View;
    device const PBRMaterial &material = *cl.Material;
    roughness = TraceRoughness(cl);
    const float reflection_weight = TracedReflection(roughness, view);
    const float3 direct = DirectLighting(scene, ctx, rt, cl, true);
    float ao = 1.0f;
    float3 indirect_color(0);
    if (opaque) {
        const PbrOcclusion surface_occlusion = ctx.Occlusion(material);
        ao = surface_occlusion.Value;
        const float occlusion = surface_occlusion.Scale;
        // Each GGX lobe traces the part of its light that its own roughness allows.
        const float base_weight = EnableClearcoat && TraceReflections ? RayReflectionWeight(cl.Roughness, view.RayMaxRoughness) : reflection_weight;
        const float coat_weight = cl.HasClearcoat && TraceReflections ? RayReflectionWeight(cl.ClearcoatRoughness, view.RayMaxRoughness) : 0.0f;
        // Untraced sheen takes the diffuse lobe's light, as its prefiltered environment is the diffuse one.
        const bool trace_sheen = TraceSheen && cl.HasSheen && (TraceDiffuse || (!view.RayFastGI && (base_weight > 0.0f || coat_weight > 0.0f)));
        const float3 sheen = cl.SheenWeight * occlusion;
        *opaque = {cl.N, cl.SpecularAlbedo * occlusion, cl.HasSheen && !trace_sheen ? cl.DiffuseWeight * occlusion + sheen : cl.DiffuseWeight * occlusion, cl.Roughness};
        if (trace_sheen) extra->Sheen = float4(sheen, cl.SheenRoughness);
        if (!view.RayFastGI && (!TraceDiffuse || base_weight < 1.0f)) {
            const float3 diffuse_ibl = DiffuseEnvironment(scene, cl.N) * opaque->Diffuse;
            if (!TraceDiffuse) indirect_color += diffuse_ibl;
            if (base_weight < 1.0f) {
                const float3 raster_indirect = diffuse_ibl + GgxEnvironment(scene, cl.N, cl.V, cl.Roughness) * opaque->Reflection;
                indirect_color += (raster_indirect - diffuse_ibl) * (1.0f - base_weight);
            }
        }
        if (cl.HasClearcoat) {
            if (coat_weight < 1.0f) indirect_color += GgxEnvironment(scene, cl.ClearcoatN, cl.V, cl.ClearcoatRoughness) * cl.CoatAlbedo * (1.0f - coat_weight);
            if (TraceCoat) {
                extra->Coat = float4(float3(cl.CoatAlbedo * coat_weight), cl.ClearcoatRoughness);
                extra->CoatNormal = EncodeRayNormal(cl.ClearcoatN);
            }
        }
        if (cl.DiffuseTransmission > 0.0f) {
            const float3 transmitted = cl.DiffuseTransmissionWeight * occlusion;
            if (TraceDiffuse) extra->DiffuseTransmission = float4(transmitted, 1.0f);
            else indirect_color += DiffuseEnvironment(scene, -cl.N) * transmitted;
        }
    } else {
        const PbrImageLight image = ImageLight(scene, scene.View, ctx, cl, true);
        ao = image.Occlusion;
        if (!TraceDiffuse) indirect_color += image.Diffuse;
        indirect_color += image.Glossy * (cl.HasSurface() ? 1 : 1.0f - reflection_weight);
    }
    if (EnableMeshLights && view.RayFastGI) glow = PbrSurfaceScale(scene, view, ctx) * (cl.HasSurface() ? SurfaceTerms(cl).Emission() : cl.Emission);
    return PbrSurfaceColor(scene, scene.View, ctx, cl, direct + indirect_color, ao);
}

// Return true after writing the guide for a glass surface.
__attribute__((always_inline)) inline bool RayTransparentGuide(const thread PbrContext &ctx, const thread DecodedSurface &decoded, device const PBRMaterial &material, thread bool &blended, thread float4 &guide) {
    guide = float4(0);
    const bool glass = EnableTransmission && DeferredGlass(material) && !(EnableMeshLights && LightOnly(ctx.S, ctx.InstanceSlot, decoded.V.MaterialIndex));
    blended = glass && EnableAlphaBlend && LayeredCoverage(material);
    if (glass) {
        // Glass transport is independent of the opaque reflection/GI controls.
        const float roughness = ctx.MetallicRoughness(material).y;
        guide = float4(EncodeRayNormal(decoded.GeometricNormal), blended ? 0.0f : 2.0f + clamp(roughness, 0.0f, 1.0f), blended ? -1.0f - float(decoded.V.MaterialIndex) : float(decoded.V.MaterialIndex));
        return true;
    }
    return false;
}

// Premultiply lighting and closures by coverage and transmit light from deeper layers through uncovered areas.
// With Prepare, only glass surfaces and points and lines are shaded.
template<bool Prepare = false>
inline float4 ShadeRayPixel(const thread Scene &scene, const thread RayScene &rays, const thread DecodedSurface &decoded, constant RayLightingPushConstants &pc, thread float4 &guide, thread RayClosureWeights &weights, uint pattern_word
#ifdef FILTER_AREA_SHADOWS
                            ,
                            uint lane = 0u, uint visibility_id = 0u
#endif
) {
    PbrContext ctx{scene, decoded.V};
    ctx.SampleOffset = pc.SampleOffset;
    ctx.SetSurface(decoded, pattern_word);
    const RayMediumState camera_media = RayCameraState(rays);
    ctx.Media = &camera_media;
    if (NonTriangleTopology && decoded.Topology != uint(MeshPrimitiveTopology::Triangle)) {
        guide = float4(0, 0, -1, 0);
        ctx.GeometricNormal = ShadingWorldNormal(decoded.V);
        const float4 color = ShadeSecondary(scene, ctx, decoded.Topology, decoded.PointCoord, rays);
        const float3 attenuation = RayMediumAttenuation(camera_media, distance(float3(scene.View.CameraPosition), decoded.V.WorldPosition));
        return float4(color.rgb * attenuation, color.a);
    }
    device const PBRMaterial &material = scene.Materials(scene.View.MaterialSlot)[decoded.V.MaterialIndex];
    bool blended;
    if (RayTransparentGuide(ctx, decoded, material, blended, guide)) {
        if (Prepare && !blended) weights = GlassWeights(PrepareGlass(ctx, rays));
        return float4(0, 0, 0, 1);
    }
    if constexpr (Prepare) return float4(0);
#ifdef FILTER_AREA_SHADOWS
    ctx.ShadowNeighbors = ShadowNeighborhood::make(visibility_id, uint2(decoded.V.Position.xy), lane);
#endif
    // Keep the same sample representation across the material, even where the graph evaluates to zero.
    const bool open_pbr = UsesOpenPbr(material);
    const bool anisotropic = EnableAnisotropy && (material.Anisotropy.Strength != 0.0f || ctx.Computes(PbrInput::AnisotropyStrength) || (open_pbr && (material.OpenPbr.CoatAnisotropy != 0.f || ctx.Computes(PbrInput::CoatAnisotropy))));
    const bool fuzz = open_pbr && EnableFuzz && (material.OpenPbr.FuzzWeight > 0.0f || ctx.Computes(PbrInput::FuzzWeight));
    const bool rough_diffuse = open_pbr && EnableDiffuseRoughness && (material.OpenPbr.DiffuseRoughness > 0.0f || ctx.Computes(PbrInput::DiffuseRoughness));
    const bool deferred = !UnlitOnly && !UnlitSurface(material) && !ctx.Distribution() && !RayNeedsSpecialShading(anisotropic, fuzz, rough_diffuse, TraceDiffuse);
    DeferredClosure opaque{};
    float roughness = -1.0f;
    const float4 base = ShadeDirect(scene, ctx, rays, deferred ? &opaque : nullptr, TraceExtraLobes && deferred ? &weights : nullptr, roughness, weights.LocalGlow);
    const float coverage = SurfaceCoverage(material, base);
    const float foreground = EnableUsdPreview ? ForegroundWeight(material, coverage) : coverage;
    opaque.Reflection *= foreground;
    opaque.Diffuse *= foreground;
    weights.Coat.rgb *= foreground;
    weights.DiffuseTransmission.rgb *= foreground;
    weights.Sheen.rgb *= foreground;
    // Keep reflections active at any base roughness when tracing additional lobes.
    const float3 shared_sheen = TraceDiffuse ? float3(0) : weights.Sheen.rgb;
    const bool shared = (TraceCoat && any(weights.Coat.rgb != float3(0))) || (TraceSheen && any(shared_sheen != float3(0)));
    if (!TraceDiffuse && !(scene.View.RayFastGI && deferred) && !shared && TracedReflection(roughness, scene.View) == 0.0f) roughness = -1.0f;
    guide = float4(EncodeRayNormal(decoded.GeometricNormal), roughness, float(decoded.V.MaterialIndex));
    if (deferred && roughness >= 0.0f) {
        // Use the lower of coat and base roughness to determine activity.
        const float base_roughness = EnableClearcoat ? opaque.Roughness : roughness;
        guide = float4(EncodeRayNormal(opaque.N), (shared ? 6.0f : 4.0f) + base_roughness, float(decoded.V.MaterialIndex));
        weights.Reflection = float4(opaque.Reflection * (scene.View.RayFastGI ? 1.0f : TracedReflection(base_roughness, scene.View)), base_roughness);
        weights.Transmission = float4((TraceDiffuse || scene.View.RayFastGI) ? opaque.Diffuse : float3(0), 1.0f);
        if (TraceExtraLobes) {
            // Sum lobe weights and use the minimum roughness per ray.
            const float reflection_roughness = any(weights.Reflection.rgb != float3(0)) ? base_roughness : 1.0f;
            const float coat_roughness = any(weights.Coat.rgb != float3(0)) ? weights.Coat.a : 1.0f;
            weights.Reflection = float4(weights.Reflection.rgb + weights.Coat.rgb + shared_sheen, min(reflection_roughness, coat_roughness));
            weights.Transmission.rgb += weights.DiffuseTransmission.rgb + (TraceDiffuse ? weights.Sheen.rgb : float3(0));
        }
    }
    const float3 position = decoded.V.WorldPosition, attenuation = RayMediumAttenuation(camera_media, distance(float3(scene.View.CameraPosition), position));
    const float3 color = base.rgb * attenuation;
    if (EnableMeshLights && scene.View.RayFastGI) weights.LocalGlow *= attenuation * foreground;
    if (coverage >= 1.0f) return float4(color, coverage);
    // Continue through the uncovered fraction from the next surface.
    const float3 direction = -ctx.ViewDirection();
    const float3 origin = RayOrigin(position, decoded.GeometricNormal, direction);
    const RayHit behind = TraceRayHit(scene, rays, origin, direction);
    RayCameraPixel camera{uint2(decoded.V.Position.xy), pc.Visibility};
    const float3 walked = scene.View.Exposure * TraceRayRadiance(scene, rays, behind.Surface, origin, direction, max(length(decoded.PositionDx), length(decoded.PositionDy)), &camera_media, distance(float3(scene.View.CameraPosition), position), &camera, 0u, behind.Identity);
    weights.Holdout = camera.Holdout * (1.f - coverage);
    return float4(color * foreground + walked * (1.0f - coverage), 1.0f - camera.Hole * (1.0f - coverage));
}

#define RAY_KERNEL_ARGS SCENE_ARGS, instance_acceleration_structure acceleration [[buffer(5)]], device const RayTracingInstance *instances [[buffer(6)]], BOUNDARY_PROGRAMS, RayIntersections intersections [[buffer(BufferIndex_Intersections)]], device const float *environment [[buffer(8)]], texture2d_array<float> lut [[texture(15)]]
#define RAY_HISTORY_ARGS texture2d<float, access::read> feedback [[texture(16)]], texture2d<float, access::read> history_geometry [[texture(17)]], texture2d<float, access::read> history_normal [[texture(18)]], texture2d<uint, access::read> history_material [[texture(19)]], device const RayMotionTransform *motion [[buffer(10)]]

kernel void PbrOpaqueLayer(
    uint2 pixel [[thread_position_in_grid]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    texture2d<uint, access::read> primary_visibility [[texture(1)]],
    depth2d<float, access::read> depth [[texture(20)]],
    texture2d<float, access::write> radiance [[texture(3)]],
    texture2d<float, access::write> geometry [[texture(9)]],
    texture2d<float, access::write> normal [[texture(10)]],
    texture2d<uint, access::write> identity [[texture(11)]],
    RAY_KERNEL_ARGS,
    constant RayLightingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    if (pixel.x >= visibility.get_width() || pixel.y >= visibility.get_height()) return;
    identity.write(uint4(0), pixel);
    geometry.write(float4(0), pixel);
    const uint2 primary_pixel = min(uint2((float2(pixel) + 0.5f) * float2(primary_visibility.get_width(), primary_visibility.get_height()) / float2(visibility.get_width(), visibility.get_height())), uint2(primary_visibility.get_width(), primary_visibility.get_height()) - 1u);
    if (visibility.read(pixel).r == primary_visibility.read(primary_pixel).r) return;
    const auto decoded = DecodeVisibility(float2(pixel) + 0.5f, visibility, bindless, view, theme, workspace, pc.Visibility, ReadsTextures);
    if (!decoded.Valid || (NonTriangleTopology && decoded.Topology != uint(MeshPrimitiveTopology::Triangle))) return;
    // Skip caching surfaces with computed inputs to evaluate them at ray hits.
    if (EnablePatterns && BindlessBuffer(MaterialPattern, bindless, view.PatternSlot)[decoded.V.MaterialIndex].Program.Index != InvalidOffset) return;
    const Scene scene{bindless, view, theme, workspace};
    const RayScene rays{acceleration, instances, intersections, programs, environment, lut};
    PbrContext ctx{scene, decoded.V};
    ctx.SetSurface(decoded, 0u);
    ctx.Secondary = ctx.Opaque = true;
    ctx.Outgoing = normalize(TowardViewer(view, decoded.V.WorldPosition));
    ctx.Footprint = float(visibility.get_width()) / float(primary_visibility.get_width());
    // Clamp radiance to the largest finite half.
    radiance.write(min(ShadeSecondary(scene, ctx, uint(MeshPrimitiveTopology::Triangle), float2(0), rays), 65504.0f), pixel);
    geometry.write(float4(depth.read(pixel), as_type<float>(decoded.InstanceSlot + 1u), 0, 0), pixel);
    normal.write(float4(EncodeRayNormal(decoded.GeometricNormal), 0, 0), pixel);
    const auto resolved = ResolveVisibilityId(visibility.read(pixel).r, bindless, view, theme, workspace, pc.Visibility);
    identity.write(uint4(decoded.V.MaterialIndex + 1u, MeshletCoarse(resolved.Meshlet) ? 0u : resolved.Triangle + 1u, 0, 0), pixel);
}

kernel void PbrRayDirect(
#ifdef FILTER_AREA_SHADOWS
    uint lane [[thread_index_in_simdgroup]],
#endif
    uint2 pixel [[thread_position_in_grid]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    texture2d<float, access::write> base_image [[texture(1), function_constant(OpaqueBase)]],
    texture2d<float, access::read_write> blended_base_image [[texture(1), function_constant(EnableAlphaBlend)]],
    texture2d<float, access::write> radiance_image [[texture(2)]],
    texture2d<float, access::write> guide_image [[texture(3)]],
    texture2d<uint, access::write> history_material [[texture(4)]],
    texture2d<float, access::write> reflection_weight [[texture(10)]],
    texture2d<float, access::write> transmission_weight [[texture(11)]],
    texture2d<float, access::write> closure_normal [[texture(16)]],
    texture2d<float, access::write> glass_shape [[texture(21)]],
    texture2d<float, access::write> coat_weight [[texture(5), function_constant(TraceCoat)]],
    texture2d<float, access::write> coat_normal [[texture(6), function_constant(TraceCoat)]],
    texture2d<float, access::write> diffuse_transmission_weight [[texture(7), function_constant(TraceDiffuseTransmission)]],
    texture2d<float, access::write> sheen_weight [[texture(8), function_constant(TraceSheen)]],
    texture2d<float, access::write> history_geometry [[texture(17)]],
    texture2d<float, access::write> history_normal [[texture(18)]],
    texture2d<float, access::write> gi_glow [[texture(9), function_constant(EnableMeshLights)]],
    depth2d<float, access::read> history_depth [[texture(20)]],
    RAY_KERNEL_ARGS,
    device uint *work [[buffer(9)]],
    constant RayLightingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const RayScene rays{acceleration, instances, intersections, programs, environment, lut};
    // Inside a medium, prepare glass once and compact the opaque primary pixels.
    const bool compact = EnableTransmission && RayCameraState(rays).Count != 0u;
    if (PreparePrimary && !compact) {
        if (all(pixel == uint2(0))) work[0] = RayTileCount(visibility.get_width(), visibility.get_height()) * 64u;
        return;
    }
    if (EnableTransmission && !PreparePrimary) {
        const uint index = pixel.x;
        if (index >= work[0]) return;
        if (compact) {
            pixel = RayWorkPixel(work, index, visibility.get_width());
        } else {
            pixel = RayTilePixel(index / 64u, uint2(index % 8u, (index % 64u) / 8u), visibility.get_width());
            if (pixel.x >= visibility.get_width() || pixel.y >= visibility.get_height()) return;
        }
    }
    if (!EnableTransmission && all(pixel == uint2(0))) {
        work[0] = work[4] = 0u;
        if (TraceDiffuse && pc.DiffuseTileOffset) {
            work[pc.DiffuseTileOffset] = 0u;
            work[pc.DiffuseTileOffset + 1u] = work[pc.DiffuseTileOffset + 2u] = 1u;
        }
    }
    radiance_image.write(float4(0), pixel);
    history_material.write(uint4(0), pixel);
    history_geometry.write(float4(0), pixel);
#ifdef FILTER_AREA_SHADOWS
    const uint visibility_id = visibility.read(pixel).r;
    const auto decoded = DecodeVisibilityId(visibility_id, float2(pixel) + 0.5f, bindless, view, theme, workspace, pc.Visibility, ReadsTextures);
#else
    const auto decoded = DecodeVisibility(float2(pixel) + 0.5f, visibility, bindless, view, theme, workspace, pc.Visibility, ReadsTextures);
#endif
    if (!decoded.Valid) {
        guide_image.write(float4(0, 0, -1, 0), pixel);
        return;
    }
    const Scene scene{bindless, view, theme, workspace};
    if (EnableMatte && (scene.InstanceStates(view.InstanceStateSlot)[decoded.InstanceSlot] & InstanceMatte) != 0u) {
        if (EnableAlphaBlend) {
            float4 color(0);
            if (LayeredCoverage(scene.Materials(view.MaterialSlot)[decoded.V.MaterialIndex])) {
                RayCameraPixel camera{pixel, pc.Visibility};
                const RayMediumState media = RayCameraState(rays);
                const float3 position = decoded.V.WorldPosition;
                const float3 light = view.Exposure * TraceRayRadiance(scene, rays, decoded, position, -normalize(TowardViewer(view, position)), max(length(decoded.PositionDx), length(decoded.PositionDy)), &media, distance(float3(view.CameraPosition), position), &camera, PixelPatternWord(view, decoded.Topology, pixel));
                color = float4(light, saturate(1.f - camera.Hole - camera.Holdout)) + camera.Hole * blended_base_image.read(pixel);
            }
            blended_base_image.write(color, pixel);
        } else base_image.write(float4(0), pixel);
        guide_image.write(float4(0, 0, -1, 0), pixel);
        return;
    }
    if (PreparePrimary) {
        device const PBRMaterial &material = scene.Materials(view.MaterialSlot)[decoded.V.MaterialIndex];
        if (!DeferredGlass(material) || (EnableMeshLights && LightOnly(scene, decoded.InstanceSlot, decoded.V.MaterialIndex))) {
            RayAppendPixel(work, pixel.y * visibility.get_width() + pixel.x, true);
            return;
        }
    }

    float4 guide{};
    RayClosureWeights weights{};
    const uint pattern_word = PixelPatternWord(view, decoded.Topology, pixel);
    float4 base = PreparePrimary ?
        ShadeRayPixel<true>(scene, rays, decoded, pc, guide, weights, pattern_word) :
        ShadeRayPixel(scene, rays, decoded, pc, guide, weights, pattern_word
#ifdef FILTER_AREA_SHADOWS
                      ,
                      lane, visibility_id
#endif
        );
    if (NonTriangleTopology && decoded.Topology != uint(MeshPrimitiveTopology::Triangle)) {
        if (EnableAlphaBlend) blended_base_image.write(base, pixel);
        else base_image.write(base, pixel);
        guide_image.write(float4(0, 0, -1, 0), pixel);
        return;
    }
    // Use the GI grid itself to pass just the visible glow of the sampled surface to FastGiSetup.
    if (EnableMeshLights && view.RayFastGI && view.MeshLightCount) {
        const uint2 cell = pixel / pc.FastGiStep;
        if (all(pixel == RayGridCenter(cell, view.RayFrame + pc.SampleOffset, pc.FastGiStep, uint2(visibility.get_width(), visibility.get_height()))))
            gi_glow.write(float4(weights.LocalGlow, 0), cell);
    }
    if (PreparePrimary && RayGuideGlass(guide)) {
        reflection_weight.write(weights.Reflection, pixel);
        transmission_weight.write(weights.Transmission, pixel);
        glass_shape.write(weights.GlassShape, pixel);
    }
    if (guide.z >= 4.0f) {
        reflection_weight.write(weights.Reflection, pixel);
        if (TraceDiffuse || EnableTransmission || view.RayFastGI) transmission_weight.write(weights.Transmission, pixel);
        closure_normal.write(float4(guide.xy, 0, 0), pixel);
        if (TraceCoat) {
            coat_weight.write(weights.Coat, pixel);
            coat_normal.write(float4(weights.CoatNormal, 0, 0), pixel);
        }
        if (TraceDiffuseTransmission) diffuse_transmission_weight.write(weights.DiffuseTransmission, pixel);
        if (TraceSheen) sheen_weight.write(weights.Sheen, pixel);
    }
    guide.xy = EncodeRayNormal(decoded.GeometricNormal);

    if (EnableAlphaBlend) {
        if (!PreparePrimary && base.a < 1.0f) {
            const float4 background = blended_base_image.read(pixel);
            base = float4(base.rgb + background.rgb * (1.0f - base.a), base.a + background.a * (1.0f - base.a));
        }
        if (EnableMatte) base.a = saturate(base.a - weights.Holdout);
        if (guide.w >= 0.0f) blended_base_image.write(base, pixel);
    } else if (guide.w >= 0.0f) base_image.write(base, pixel);
    guide_image.write(guide, pixel);
    history_material.write(uint4(guide.w < 0.0f ? 0u : uint(guide.w) + 1u), pixel);
    history_geometry.write(float4(history_depth.read(pixel), as_type<float>((decoded.InstanceSlot + 1u) | (RayCameraState(rays).Count ? 0x80000000u : 0u)), 0, 0), pixel);
    history_normal.write(float4(EncodeRayNormal(decoded.GeometricNormal), 0, 0), pixel);
}

kernel void PbrRayGlassWeights(
    uint2 pixel [[thread_position_in_grid]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    texture2d<float, access::read> guide_image [[texture(3)]],
    texture2d<float, access::write> reflection_weight [[texture(10)]],
    texture2d<float, access::write> transmission_weight [[texture(11)]],
    RAY_KERNEL_ARGS,
    texture2d<float, access::write> glass_shape [[texture(21)]],
    constant RayLightingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const RayScene rays{acceleration, instances, intersections, programs, environment, lut};
    if (RayCameraState(rays).Count != 0u || !RayGuideGlass(guide_image.read(pixel))) return;
    const auto decoded = DecodeVisibility(float2(pixel) + 0.5f, visibility, bindless, view, theme, workspace, pc.Visibility, ReadsTextures);
    const Scene scene{bindless, view, theme, workspace};

    PbrContext ctx{scene, decoded.V};
    ctx.SetSurface(decoded, PixelPatternWord(view, decoded.Topology, pixel));
    const auto weights = GlassWeights(PrepareGlass(ctx, rays));
    reflection_weight.write(weights.Reflection, pixel);
    transmission_weight.write(weights.Transmission, pixel);
    glass_shape.write(weights.GlassShape, pixel);
}

kernel void PbrRaySpecial(
    uint index [[thread_position_in_grid]],
    device const uint *work [[buffer(9)]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    texture2d<float, access::read> guide_image [[texture(1)]],
    texture2d<float, access::write> radiance_image [[texture(2)]],
    texture2d<float, access::read_write> background [[texture(21), function_constant(EnableMatte)]],
    RAY_HISTORY_ARGS,
    RAY_KERNEL_ARGS,
    constant RayLightingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    if (index >= work[0]) return;
    const uint2 pixel = RayWorkPixel(work, index, visibility.get_width());
    const float4 guide = guide_image.read(pixel);
    if (guide.w >= 0) return;
    const Scene scene{bindless, view, theme, workspace};
    const RayScene rays{acceleration, instances, intersections, programs, environment, lut, feedback, history_geometry, history_normal, history_material, motion, pc.HistoryValid, pc.ApplyMotion, pc.PreviousViewProj.Unpack(), pc.PreviousClipToWorld.Unpack()};
    const auto decoded = DecodeVisibility(float2(pixel) + 0.5f, visibility, bindless, view, theme, workspace, pc.Visibility, ReadsTextures);
    RayCameraPixel camera{pixel, pc.Visibility};
    const RayMediumState media = RayCameraState(rays);
    const float3 position = decoded.V.WorldPosition;
    const float3 radiance = view.Exposure * TraceRayRadiance(scene, rays, decoded, position, -normalize(TowardViewer(view, position)), max(length(decoded.PositionDx), length(decoded.PositionDy)), &media, distance(float3(view.CameraPosition), position), &camera, PixelPatternWord(view, decoded.Topology, pixel));
    // RayBilateral composites the uncovered part over this pixel. Keep only the world visible through true holes.
    const float open = EnableMatte ? camera.Hole + camera.Holdout : camera.Hole;
    if (EnableMatte && camera.Holdout > 0.f) background.write(background.read(pixel) * (camera.Hole / open), pixel);
    radiance_image.write(float4(radiance, 1.0f + open), pixel);
}

kernel void PbrRayGenerate(
    uint index [[thread_position_in_grid]],
    device RayLightingSample *queue [[buffer(11)]],
    device const uint *work [[buffer(9)]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    texture2d<float, access::read> guide_image [[texture(1)]],
    texture2d<float, access::write> direct_lighting [[texture(14)]],
    texture2d<float, access::read> transmission_weight [[texture(2), function_constant(TraceDiffuse)]],
    texture2d<float, access::read> reflection_weight [[texture(3)]],
    texture2d<float, access::read> closure_normal [[texture(21)]],
    texture2d<float, access::read> coat_weight [[texture(9), function_constant(TraceCoat)]],
    texture2d<float, access::read> coat_normal [[texture(10), function_constant(TraceCoat)]],
    texture2d<float, access::read> diffuse_transmission_weight [[texture(11), function_constant(TraceDiffuseTransmission)]],
    texture2d<float, access::read> sheen_weight [[texture(20), function_constant(TraceSheen)]],
    RAY_KERNEL_ARGS,
    constant RayLightingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    if (index >= work[0]) return;
    const uint2 pixel = RayWorkPixel(work, index, visibility.get_width());
    const float4 guide = guide_image.read(pixel);
    const bool directional = HasDirectionalRays() && !RayGuideDeferred(guide);
    if (!RayGuideDeferred(guide) && (!directional || guide.w < 0)) return;
    const Scene scene{bindless, view, theme, workspace};
    const RayScene rays{acceleration, instances, intersections, programs, environment, lut};
    const auto decoded = DecodeVisibility(float2(pixel) + 0.5f, visibility, bindless, view, theme, workspace, pc.Visibility, ReadsTextures);
    PbrContext ctx{scene, decoded.V};
    ctx.SetSurface(decoded, PixelPatternWord(view, decoded.Topology, pixel));
    const RayMediumState camera_media = RayCameraState(rays);
    ctx.Media = &camera_media;
    // Match the pre-split sample coordinates, including projection rounding.
    const float4 clip = view.ViewProj.Unpack() * float4(decoded.V.WorldPosition, 1);
    const uint2 sample_pixel = uint2(ndc_to_uv(clip.xy / clip.w) * view.ViewportSize);
    const float4 blue = lut.read(NoisePixel(view, sample_pixel), 0u);
    const uint frame = view.RayFrame + pc.SampleOffset + pc.StagedSample;
    const float footprint = max(length(decoded.PositionDx), length(decoded.PositionDy));
    RayLightingSample samples[2]{};
    if (directional) {
        ctx.SampleOffset = pc.SampleOffset + pc.StagedSample;
        samples[0] = SampleIndirect(scene, ctx, rays);
    } else if (RayGuideGlass(guide)) {
        float3 direct;
        const auto cl = PrepareGlass(ctx, rays, pc.StagedSample == 0u ? &direct : nullptr);
        if (pc.StagedSample == 0u) direct_lighting.write(float4(direct, 1), pixel);
        for (uint lobe = 0u; lobe < 2u; ++lobe) {
            const float2 noise = fract((lobe ? blue.zw : blue.xy) + RaySampleOffset(frame));
            float3 origin;
            const float4 ray = eevee_glass::generate(cl, lobe, noise, origin);
            const bool valid = ray.w > 0.0f && dot(ray.xyz, ray.xyz) > 0.5f;
            samples[lobe] = {ray, float4(RayOrigin(origin, cl.N, ray.xyz), footprint), float4(origin, RaySampleFlags(valid, true, 1.0f))};
        }
    } else {
        if (EnableTransmission && pc.StagedSample == 0u) direct_lighting.write(float4(0, 0, 0, 1), pixel);
        const float3 v = ctx.ViewDirection();
        uint rng = RayHash(pixel.x ^ RayHash(pixel.y ^ RayHash(frame)));
        for (uint lobe = 0u; lobe < (TraceDiffuse ? 2u : 1u); ++lobe) {
            const float2 noise = fract((lobe ? blue.zw : blue.xy) + RaySampleOffset(frame));
            const DeferredRay ray = DeferredLobes(view, lobe, pixel, guide, v, lobe ? transmission_weight : reflection_weight, closure_normal, coat_weight, coat_normal, diffuse_transmission_weight, sheen_weight);
            if (ray.Count == 0u) continue;
            bool transmit = false;
            const float4 direction = TraceExtraLobes ? DeferredSharedSample(ray, v, noise, RayRandom(rng), transmit) : DeferredSample(ray.N, ray.Lobes[0].Roughness, v, lobe != 0u, noise);
            float3 appearance(0);
            const bool mesh = EnableMeshLights && view.MeshLightCount && !lobe;
            const bool sheen = TraceSheen && ray.Lobes[ray.Count - 1u].Kind == DeferredKind::Sheen;
            float scale = 1.f;
            if (sheen || (mesh && ray.Count > 1)) {
                float3 mirror(0);
                const float3 value = ray.Value(v, direction.xyz, mesh ? &mirror : nullptr);
                if (mesh) appearance = MirrorShare(mirror, value);
                if (sheen) scale = dot(value, float3(1.f / 3.f)) / ray.Total * direction.w;
            } else if (mesh && MeshMirror(ray.Lobes[0].Roughness)) appearance = 1.f;
            // A deferred ray leaves the geometric surface on the side its lobe scatters to.
            const bool valid = direction.w > 0.0f && dot(decoded.GeometricNormal, direction.xyz) * dot(decoded.GeometricNormal, v) * (transmit ? -1.0f : 1.0f) > 0.0f;
            samples[lobe] = {direction, float4(RayOrigin(decoded.V.WorldPosition, decoded.GeometricNormal, direction.xyz), footprint), float4(decoded.V.WorldPosition, RaySampleFlags(valid, false, scale, appearance))};
        }
    }
    const uint lobes = RayLightingLobeCount(EnableTransmission, TraceDiffuse);
    queue[lobes * index] = samples[0];
    if (lobes > 1u) queue[lobes * index + 1u] = samples[1];
}

kernel void PbrRayShade(
    uint2 thread_id [[thread_position_in_grid]],
    device const RayLightingSample *queue [[buffer(11)]],
    device const uint *work [[buffer(9)]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    texture2d<float, access::read> guide_image [[texture(1)]],
    texture2d<float, access::read_write> radiance_image [[texture(2)]],
    texture2d<float, access::write> hit_image [[texture(4)]],
    texture2d<float, access::write> ray_samples [[texture(5)]],
    texture2d<float, access::write> incident [[texture(6)]],
    texture2d<float, access::read_write> transmission [[texture(7)]],
    texture2d<float, access::write> transmission_hit [[texture(8)]],
    texture2d<float, access::write> transmission_samples [[texture(12)]],
    texture2d<float, access::write> transmission_incident [[texture(13)]],
    texture2d<float, access::read> opaque_radiance [[texture(3), function_constant(EnableOpaqueReceiver)]],
    texture2d<float, access::read> opaque_geometry [[texture(9), function_constant(EnableOpaqueReceiver)]],
    texture2d<float, access::read> opaque_normal [[texture(10), function_constant(EnableOpaqueReceiver)]],
    texture2d<uint, access::read> opaque_identity [[texture(11), function_constant(EnableOpaqueReceiver)]],
    RAY_HISTORY_ARGS,
    RAY_KERNEL_ARGS,
    constant RayLightingPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    device uint *pattern_hits [[buffer(BufferIndex_PatternHits), function_constant(EnablePatterns)]],
    device RayLightingSample *pattern_queue [[buffer(BufferIndex_PatternQueue), function_constant(EnablePatterns)]]
) {
    const uint listed = PatternResume ? thread_id.x : 0u;
    if (PatternResume && listed >= pattern_hits[PatternHitsListed]) return;
    const uint2 entry = PatternResume ? PatternHitEntry(pattern_hits, listed) : uint2(0u);
    const uint lobes = RayLightingLobeCount(EnableTransmission, TraceDiffuse);
    const uint index = PatternResume ? entry.x / lobes : thread_id.x, lobe = PatternResume ? entry.x % lobes : thread_id.y;
    if (index >= work[0]) return;
    const uint2 pixel = RayWorkPixel(work, index, visibility.get_width());
    const float4 guide = guide_image.read(pixel);
    const bool directional = HasDirectionalRays() && !RayGuideDeferred(guide);
    if (!RayGuideDeferred(guide) && (!directional || guide.w < 0 || lobe != 0)) return;
    const uint queue_index = lobes * index + lobe;
    const RayLightingSample sample = queue[queue_index];
    const float4 ray = sample.DirectionPdf;
    float4 origin = sample.OriginFootprint, position = sample.PositionFlags;
    const uint flags = as_type<uint>(position.w);
    const bool active = (flags & RaySampleActive) != 0u, valid = (flags & RaySampleValid) != 0u, glass = (flags & RaySampleGlass) != 0u;
    float3 incoming(0);
    float distance = active ? 1e10f : 0.0f;
    float hit_distance = active ? -1.0f : -2.0f;
    if (valid) {
        const Scene scene{bindless, view, theme, workspace};
        RayScene rays{acceleration, instances, intersections, programs, environment, lut, feedback, history_geometry, history_normal, history_material, motion, pc.HistoryValid, pc.ApplyMotion, pc.PreviousViewProj.Unpack(), pc.PreviousClipToWorld.Unpack()};
        if (EnableOpaqueReceiver) {
            rays.OpaqueRadiance = opaque_radiance;
            rays.OpaqueGeometry = opaque_geometry;
            rays.OpaqueNormal = opaque_normal;
            rays.OpaqueIdentity = opaque_identity;
            rays.ClipToWorld = pc.ClipToWorld.Unpack();
        }
        const RayMediumState camera_media = RayCameraState(rays);
        // Use opaque lighting when transmitted glass rays from inside a medium hit opaque geometry.
        const bool opaque_cache = EnableOpaqueReceiver && EnableTransmission && pc.OpaqueLayerActive != 0u && glass && lobe != 0u && camera_media.Count != 0u;
        bool cached = false;
        if (directional) {
            position.xyz = PatternResume ? DecodeVisibility(float2(pixel) + .5f, visibility, bindless, view, theme, workspace, pc.Visibility, ReadsTextures).V.WorldPosition : origin.xyz;
            if (!PatternResume) origin.xyz = RayOrigin(position.xyz, DecodeRayNormal(guide.xy), ray.xyz);
        }
        // Resumed rays keep their position in place of their origin, which is close to it. For a ray through glass it is the exit.
        const float3 resumed = position.xyz;
        const bool exits = EnableVolumes && glass && lobe != 0u;
        if (PatternResume && exits) position.xyz = DecodeVisibility(float2(pixel) + .5f, visibility, bindless, view, theme, workspace, pc.Visibility, ReadsTextures).V.WorldPosition;
        const RayHit traced = PatternResume ? RayHit{PatternHitSurface(scene, rays.Geometry(), sample, entry.y), uint4(0u)} : EnableOpaqueReceiver ? TraceRayHit(scene, rays, origin.xyz, ray.xyz, glass && lobe != 0u, nullptr, opaque_cache ? &incoming : nullptr, &cached) :
                                                                                                                                                     TraceRayHit(scene, rays, origin.xyz, ray.xyz, glass && lobe != 0u);
        const DecodedSurface hit = traced.Surface;
        if (hit.Valid) {
            distance = hit_distance = length(hit.V.WorldPosition - position.xyz);
            if (directional) origin.w = distance / max(view.ViewportSize.y, 1.f);
        }
        if (EnablePatterns && !PatternResume && !cached && hit.Valid && hit.Topology != RadiantTopology && BindlessBuffer(MaterialPattern, bindless, view.PatternSlot)[hit.V.MaterialIndex].Program.Index != InvalidOffset) {
            // The identity of the hit replaces the ray's origin.
            if (exits) pattern_queue[queue_index].PositionFlags.xyz = origin.xyz;
            return DeferPatternHit(pattern_hits, pattern_queue[queue_index], queue_index, traced.Identity, origin.w);
        }
        const float3 start = PatternResume ? resumed : origin.xyz;
        if (cached) incoming = ThroughVolumes(scene, start, ray.xyz, metal::distance(start, hit.V.WorldPosition), incoming);
        if (!cached) {
            // Reflection already samples the sky with the direct lights. Glass transmission follows the refracted path.
            const uint receiver = glass && lobe && view.LightCount > view.DomeStart ?
                DecodeVisibility(float2(pixel) + .5f, visibility, bindless, view, theme, workspace, pc.Visibility, ReadsTextures).InstanceSlot :
                InvalidOffset;
            const float3 appearance = glass ? float3(1) : float3((uint3(flags) >> uint3(4, 8, 12)) & 15u) / 15.f;
            incoming = TraceRayRadiance(scene, rays, hit, start, ray.xyz, origin.w, glass ? nullptr : &camera_media, hit.Valid ? distance : INFINITY, nullptr, PatternResume ? PatternRingWord(view, listed) : 0u, uint4(InvalidOffset), receiver, appearance);
        }
        if (exits) incoming = ThroughGlass(scene, position.xyz, start, incoming);
        incoming *= view.Exposure;
        if (!glass) incoming *= RayMediumAttenuation(camera_media, length(float3(view.CameraPosition) - position.xyz));
    }
    const float count = pc.SingleSample ? 1.0f : float(max(view.RaySamples, 1u));
    const float3 previous = pc.StagedSample ? (lobe ? transmission.read(pixel).rgb : radiance_image.read(pixel).rgb) : float3(0);
    const float3 scale = directional ? sample.PositionFlags.xyz : float3(float(as_type<half>(ushort(flags >> 16u))));
    const float4 result(previous + incoming * scale / count, 1);
    if (lobe) transmission.write(result, pixel);
    else radiance_image.write(result, pixel);
    if (pc.StagedSample == 0u) {
        if (lobe) transmission_hit.write(float4(hit_distance), pixel);
        else hit_image.write(float4(hit_distance), pixel);
        const uint step = view.RayStep, frame = view.RayFrame + pc.SampleOffset;
        const uint2 cell = RayGridCell(pixel, step);
        const uint2 center = RayGridCenter(cell, frame, step, uint2(visibility.get_width(), visibility.get_height()));
        if (all(pixel == center)) {
            if (lobe) {
                transmission_samples.write(ray, cell);
                transmission_incident.write(float4(incoming, distance), cell);
            } else {
                ray_samples.write(ray, cell);
                incident.write(float4(incoming, distance), cell);
            }
        }
    }
}

#include "RayReconstruct.h"
