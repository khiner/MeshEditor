#pragma once
#include "gpu/PbrFeature.h"
#define SPECIALIZE_PBR_SCENE
#include "EeveeDenoise.h"
#include "LightCullingLib.h"
#include "PbrMaterial.h"
#include "VolumeMarch.h"
#include "tonemapping.metal"

// Return zero reflection weight when scene reflections are disabled.
inline float TracedReflection(float roughness, constant SceneViewUBO &view) { return TraceReflections ? RayReflectionWeight(roughness, view.RayMaxRoughness) : 0.0f; }

// An area light carries its emitter, and `L` points to its center.
struct PbrLight {
    float3 L, ToLight, Radiance;
    bool Area;
    const thread AreaEmitter &Emitter;
};

// Prepare light-independent terms once per surface as in EEVEE.
struct PbrAreaTerms {
    eevee_ltc::LTCData Diffuse, Back, Specular, Coat, Fuzz;
};
__attribute__((always_inline)) inline PbrAreaTerms AreaTerms(constant SceneViewUBO &view, const thread PbrClosure &cl, texture2d_array<float> lut) {
    PbrAreaTerms area{};
    if (EnableAreaLights && EnableSceneLights && view.DomeStart && !cl.HasSurface()) {
        area.Diffuse = eevee_ltc::diffuse(cl.N, dot(cl.N, cl.V) < 0.0f ? -cl.V : cl.V);
        area.Specular = eevee_ltc::ggx(lut, cl.N, cl.V, cl.Roughness);
        if (cl.DiffuseTransmission > 0.0f) area.Back = eevee_ltc::diffuse(-cl.N, dot(cl.N, cl.V) > 0.0f ? -cl.V : cl.V);
        if (cl.HasClearcoat) area.Coat = eevee_ltc::ggx(lut, cl.ClearcoatN, cl.V, cl.ClearcoatRoughness);
        if (EnableFuzz && cl.HasFuzz) area.Fuzz = FuzzLtc(cl.Fuzz);
    }
    return area;
}

// Match the half-precision coat roughness stored for deferred sampling.
inline bool MeshMirror(float roughness) { return half(roughness) <= .02h; }
inline float MirrorWeight(float roughness, float maximum) {
    return EnableMeshLights && MeshMirror(roughness) ? RayReflectionWeight(roughness, maximum) : 0.f;
}
__attribute__((always_inline)) inline PbrLightColor ReflectLight(const thread PbrClosure &cl, const thread PbrLight &light, const thread PbrAreaTerms &area, texture2d_array<float> lut, bool diffuse, float diffuse_gain = 1, float specular_gain = 1, thread float *pdf = nullptr, float mirror_limit = 0, bool glass = false) {
    const float3 n = cl.N, v = cl.V, L = light.L;
    PbrLightColor out{};
    float3 transmitted(0);
    if (cl.HasSurface()) {
        const SurfaceTerms terms(cl);
        const bool traced = pdf != nullptr;
        const bool glossy = !traced || TracedReflection(cl.Roughness, cl.Surface->S.View) > 0;
        const bool back = traced && dot(cl.Surface->GeometricNormal, L) * dot(cl.Surface->GeometricNormal, v) < 0;
        for (uint i = 0; i < terms.Count(); ++i) {
            const auto t = terms.Get(i);
            if (!(t.Glossy() ? glossy : diffuse)) continue;
            // ImageLight supplies the complement for each glossy lobe, including cloth and transmission.
            const float traced_weight = traced && t.Glossy() ? TracedReflection(t.Roughness, cl.Surface->S.View) : 1.f;

            const float mirror = t.Cloth() ? 0.f : MirrorWeight(t.Roughness, mirror_limit);
            if (t.Refract) {
                const auto proposal = t.Proposal();
                const auto b = proposal.Visible().Evaluate(transpose(proposal.Frame()) * L);
                if (traced) *pdf += t.Weight() * b.pdf;
                if (!traced || back) out.Reflect(t.Energy() * b.throughput * traced_weight, mirror);
                continue;
            }
            if (traced) {
                *pdf += t.Weight() * t.Pdf(L);
                if (t.Back() != back) continue;
            }
            if (light.Area) {
                if (t.Glossy()) out.Glossy += t.Energy() * AreaIntegral(lut, light.Emitter, eevee_ltc::ggx(lut, t.N, t.V, t.Roughness));
                else out.Diffuse += t.Energy() * AreaIntegral(lut, light.Emitter, eevee_ltc::diffuse(t.N, t.Back() ? -v : v));
                continue;
            }
            if (dot(t.N, L) <= 0.f) continue;
            using namespace pbrlib;
            const ClosureData data{CLOSURE_TYPE_REFLECTION, L, t.Glossy() ? t.V : v, t.N, {}, 1.f};
            BSDF b;
            if (t.Cloth()) mx_sheen_bsdf(data, 1, 1, t.Roughness, t.N, int(t.Kind == SurfaceLobeKind::Fuzz), b);
            else if (t.Kind == SurfaceLobeKind::Dielectric) mx_dielectric_bsdf(data, 1, 1, t.Ior, t.Alpha, false, t.Film, t.FilmIor, t.N, t.T, 0, 0, b);
            else if (t.Kind == SurfaceLobeKind::Conductor) mx_conductor_bsdf(data, 1, t.Eta, t.Extinction, t.Alpha, false, t.Film, t.FilmIor, t.N, t.T, 0, b);
            else if (t.Kind == SurfaceLobeKind::Schlick) mx_generalized_schlick_bsdf(data, 1, t.F0, t.F82, t.F90, t.Exponent, t.Alpha, false, t.Film, t.FilmIor, t.N, t.T, 0, 0, b);
            else if (t.Back()) mx_translucent_bsdf(data, 1, 1, -t.N, b);
            else mx_oren_nayar_diffuse_bsdf(data, 1, t.Compensated ? terms.Vector(terms.Lobe(i).Color) : float3(1), t.Roughness, t.N, t.Compensated, b);
            if (t.Glossy()) out.Reflect(t.Color * b.response * traced_weight, mirror);
            else out.Diffuse += t.Color * b.response;
        }
    } else if (light.Area) {
        const thread AreaEmitter &emitter = light.Emitter;
        const float diffuse_area = AreaIntegral(lut, emitter, area.Diffuse);
        if (diffuse) {
            out.Diffuse = cl.DiffuseWeight * diffuse_area;
            if (cl.DiffuseTransmission > 0.0f) out.Diffuse += cl.DiffuseTransmissionWeight * AreaIntegral(lut, emitter, area.Back);
            if (cl.Transmission > 0.0f) {
                device const PBRMaterial &material = *cl.Material;
                transmitted = cl.TransmissionWeight * AreaTransmission(lut, emitter, n, v, cl.Roughness, cl.Ior, material.Volume.Shape == ThicknessShape::Slab ? -cl.Thickness : cl.Thickness);
            }
        }
        out.Glossy = cl.SpecularAlbedo * AreaIntegral(lut, emitter, area.Specular);
        if (cl.HasSheen) out.Glossy += cl.SheenWeight * diffuse_area;
        if (cl.HasClearcoat) out.Glossy += cl.CoatAlbedo * AreaIntegral(lut, emitter, area.Coat);
        if (EnableFuzz && cl.HasFuzz) out.Glossy += cl.FuzzWeight * AreaIntegral(lut, emitter, area.Fuzz);
    } else {
        const float2 mirror(glass ? 1.f : MirrorWeight(cl.Roughness, mirror_limit), MirrorWeight(cl.ClearcoatRoughness, mirror_limit));
        if (cl.OpenPbr) surfaces::open_pbr_surface_direct(cl, L, diffuse, out, mirror);
        else if (EnableLayeredBase && cl.LayeredBase) surfaces::layered_base_direct(cl, L, diffuse, out, mirror);
        else if (UsesPreview(*cl.Material)) surfaces::UsdPreviewSurface_direct(cl, L, diffuse, out, mirror);
        else surfaces::gltf_pbr_direct(cl, L, diffuse, out, mirror);
        if (diffuse) {
            using namespace pbrlib;
            const ClosureData data{CLOSURE_TYPE_REFLECTION, L, v, n, {}, 1.f};
            BSDF b;
            if (dot(n, L) > 0.f) {
                mx_oren_nayar_diffuse_bsdf(data, 1, cl.OpenPbr && EnableDiffuseRoughness ? cl.DiffuseScatter : cl.DiffuseWeight, 0, n, false, b);
                out.Diffuse += b.response;
            } else if (cl.DiffuseTransmission > 0.f) {
                mx_translucent_bsdf(data, 1, cl.DiffuseTransmissionWeight, n, b);
                out.Diffuse += b.response;
            }
            if (cl.Transmission > 0.0f) transmitted = cl.TransmissionWeight * TransmissionValue(n, v, safeNormalize(light.ToLight - cl.TransmissionRay, L), GgxAlpha(cl.Roughness), cl.Ior);
        }
    }
    return {(out.Diffuse * diffuse_gain + transmitted * specular_gain) * light.Radiance, out.Glossy * specular_gain * light.Radiance, out.Mirror * specular_gain * light.Radiance};
}

// Occlusion applies to the layers beneath the coat.
struct PbrImageLight {
    float3 Diffuse, Glossy;
    float Occlusion;
    // The light of the scene behind the surface, and the part of it that Diffuse holds.
    float3 Background = float3(0), Refracted = float3(0);
};
__attribute__((always_inline)) inline PbrImageLight ImageLight(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, const thread PbrClosure &cl, bool untraced = false) {
    if (cl.HasSurface()) {
        const SurfaceTerms terms(cl);
        float3 diffuse(0), glossy(0);
        for (uint i = 0; i < terms.Count(); ++i) {
            const auto t = terms.Get(i);
            if (!t.Glossy()) {
                if (!untraced || !TraceDiffuse) diffuse += t.Energy() * DiffuseEnvironment(scene, t.N);
            } else {
                const float weight = untraced ? 1 - TracedReflection(t.Roughness, view) : 1;
                if (weight <= 0) continue;
                if (t.Refract) {
                    const auto direction = refract(-t.V, t.N, 1.f / t.Ior);
                    if (dot(direction, direction) > 0) glossy += t.Energy() * weight * getSpecularSample(scene, direction, t.Roughness * float(max(view.Ibl.SpecularEnvMipCount, 1u) - 1u)).rgb;
                    continue;
                }
                const float3 radiance = t.Alpha.x == t.Alpha.y ? GgxEnvironment(scene, t.N, t.V, t.Roughness) :
                                                                 getIBLRadianceAnisotropy(scene, t.N, t.V, t.Roughness, 1 - min(t.Alpha.x, t.Alpha.y) / max(t.Alpha.x, t.Alpha.y), t.Alpha.x > t.Alpha.y ? t.B : t.T);
                glossy += t.Energy() * weight * radiance;
            }
        }
        return {diffuse, glossy, 1};
    }
    device const PBRMaterial &material = *cl.Material;
    const float3 n = cl.N, v = cl.V;
    const float3 irradiance = DiffuseEnvironment(scene, n);
    float3 diffuse = cl.DiffuseWeight * irradiance;
    if (cl.DiffuseTransmission > 0.0f) diffuse += cl.DiffuseTransmissionWeight * DiffuseEnvironment(scene, -n);
    float3 background(0), refracted(0);
    if (cl.Transmission > 0.0f) {
        const bool real = !TransmissionPrepass && view.UseRealTransmission != 0u && view.TransmissionFramebufferSamplerSlot != InvalidSlot;
        // glTF dispersion is twenty times the OpenPBR dispersion scale divided by its Abbe number.
        const float dispersion = EnableOpenPbr && cl.OpenPbr ? 20.0f * ctx.Value(PbrInput::Dispersion, material.Dispersion) / max(ctx.Value(PbrInput::DispersionAbbe, material.OpenPbr.DispersionAbbe), 1e-6f) : ctx.Value(PbrInput::Dispersion, material.Dispersion);
        background = getVolumeRefraction(scene, n, v, ctx.In.WorldPosition, cl.Thickness, cl.Roughness, cl.Ior, dispersion, real);
        diffuse += cl.TransmissionWeight * background;
        if (real) refracted = cl.TransmissionWeight;
    }
    float3 glossy = cl.SpecularAlbedo * (cl.HasAnisotropy ? getIBLRadianceAnisotropy(scene, n, v, cl.Roughness, cl.AnisotropyStrength, cl.AnisotropicB) : GgxEnvironment(scene, n, v, cl.Roughness));
    if (cl.HasSheen) glossy += cl.SheenWeight * irradiance;
    const PbrOcclusion occlusion = ctx.Occlusion(material);
    diffuse *= occlusion.Scale;
    glossy *= occlusion.Scale;
    if (cl.HasClearcoat) glossy += cl.CoatAlbedo * GgxEnvironment(scene, cl.ClearcoatN, v, cl.ClearcoatRoughness);
    if (EnableFuzz && cl.HasFuzz) glossy += cl.FuzzWeight * irradiance;
    return {diffuse, glossy, occlusion.Value, background, refracted * occlusion.Scale};
}

// Keep each transmissive query outside the emitter-sampling loop's compiled body.
// Keep these call boundaries: inlining reproduced glass speckles under instrumentation.
template<bool Glass = true>
__attribute__((noinline)) float3 AreaRayTransmittance(const thread Scene &scene, const thread RayGeometry &rays, float3 origin, float3 direction, float maximum, bool transmit_glass, RayMediumState media = {}) {
    return RayTransmittance<Glass>(scene, rays, origin, direction, maximum, transmit_glass, media);
}

__attribute__((noinline)) float3 AreaRayTransmittanceEmpty(const thread Scene &scene, const thread RayGeometry &rays, float3 origin, float3 direction, float maximum, bool transmit_glass) {
    return RayTransmittance(scene, rays, origin, direction, maximum, transmit_glass);
}

__attribute__((noinline)) bool AreaRayOccluded(const thread Scene &scene, const thread RayGeometry &rays, float3 origin, float3 direction, float maximum) {
    return RayOccluded(scene, rays, origin, direction, maximum, OpaqueShadows, CullShadowBackfaces);
}

inline float3 SampledShadowTransmittance(const thread Scene &scene, const thread RayGeometry &geometry, float3 origin, float3 direction, float maximum, const thread RayMediumState &media) {
    if (EnableTransmission) {
        const bool transmit = scene.View.RayTransmissionShadows;
        return !EnableExtinction || media.Count == 0u ? AreaRayTransmittanceEmpty(scene, geometry, origin, direction, maximum, transmit) : AreaRayTransmittance(scene, geometry, origin, direction, maximum, transmit, media);
    }
    if (EnableAlphaBlend) return AreaRayTransmittance<false>(scene, geometry, origin, direction, maximum, false);
    return float3(!AreaRayOccluded(scene, geometry, origin, direction, maximum));
}

#ifdef BOUNDED_AREA_SHADOWS
#include "AreaShadowConnection.h"
#endif
inline float3 AreaShadowVisibility(const thread Scene &scene, const thread RayScene &rays, float3 position, float3 normal, const thread AreaEmitter &emitter, float2 noise, const thread RayMediumState &media, uint mask) {
    const RayGeometry geometry = rays.Geometry(mask);
    const uint count = max(scene.View.RayShadowSamples, 1u);
#ifdef BOUNDED_AREA_SHADOWS
    device const auto *lights = &BindlessBuffer(PreparedAreaLight, scene.B, scene.View.RayAreaLightSlot)[0];
    const AreaShadowBounds bounds = *reinterpret_cast<device const AreaShadowBounds *>(lights + scene.View.LightCount);
    const bool clear = media.Count == 0u && AreaConnectionClear(position, emitter.Center, abs(emitter.X) + abs(emitter.Y), bounds);
#endif
    float3 visibility(0);
    for (uint i = 0; i < count; ++i) {
        const float2 u = fract(noise + eevee_denoise::hammersley(i, count));
        const float2 sample = eevee_ltc::sample_shape(u, emitter.Rectangle);
        const float3 target = emitter.Center + (emitter.X * sample.x + emitter.Y * sample.y);
        const float3 direction = normalize(target);
        const float3 origin = RayOrigin(position, normal, direction);
        const float maximum = length(target) - distance(origin, position);
#ifdef BOUNDED_AREA_SHADOWS
        if (clear && !mask) {
            visibility += float3(!RayOpaqueOccluded(geometry.Acceleration, origin, direction, maximum, bounds.CullBackfaces != 0u, ~0u));
            continue;
        }
#endif
        visibility += SampledShadowTransmittance(scene, geometry, origin, direction, maximum, media);
    }
    return visibility / float(count);
}

__attribute__((always_inline)) inline uint RaySeed(const thread Scene &scene, const thread PbrContext &ctx) {
    const float3 position = ctx.In.WorldPosition;
    return RayHash(as_type<uint>(position.x) ^ RayHash(as_type<uint>(position.y)) ^ RayHash(as_type<uint>(position.z))) ^ RayHash(scene.View.RayFrame + ctx.SampleOffset);
}

__attribute__((noinline)) float3 StyledVisibility(const thread Scene &scene, const thread RayGeometry &geometry, float3 origin, float3 direction, float maximum, RayMediumState media, const thread ShadowStyle &style, float offset) {
    return RayTransmittance(scene, geometry, origin, direction, maximum, scene.View.RayTransmissionShadows, media, &style, offset);
}

// A layered graph can have independent lobe normals on either side of the surface.
inline bool BehindSurface(const thread PbrClosure &cl, float3 L) {
    return !cl.HasSurface() && dot(cl.N, L) <= 0.f && (!cl.HasClearcoat || dot(cl.ClearcoatN, L) <= 0.f) && cl.DiffuseTransmission == 0.f && cl.Transmission == 0.f;
}

__attribute__((always_inline)) inline bool LightVisibility(
    const thread Scene &scene, const thread PbrContext &ctx, const thread RayScene &rt, const thread PbrClosure &cl, LightRecord record, const thread PbrLight &light,
    thread uint &rng, bool primary, float2 primary_noise, bool trace, thread float3 &radiance, thread bool &sampled
) {
    sampled = record.Source.Sampled != 0;
    if (!EnableShadows || !record.Source.Shadows || record.Instance.Casters == InvalidOffset || !scene.View.RayInstanceCount) return true;
    constant SceneViewUBO &view = scene.View;
    const thread MeshVaryings &in = ctx.In;
    // Reject zero-contribution punctual lights before tracing their visibility.
    if (all(light.Radiance == float3(0)) || (!light.Area && BehindSurface(cl, light.L))) return false;
    const bool distant = record.Source.Type == LightType::Directional || record.Source.Type == LightType::Dome;
    const ShadowStyle style = record.Source.Shadow;
    if (style.Distance == 0) return true;
    sampled |= light.Area;
    if (sampled && !trace) return true;
    float2 noise{};
    if (light.Area) {
        // EEVEE combines a per-pixel blue-noise tile with a temporal sequence.
        const auto blue = primary && !MultipleShadowSamples && !EnableTransmission && !EnableAlphaBlend ? primary_noise : rt.Lut.read(NoisePixel(view, uint2(in.Position.xy)), 0u).xy;
        noise = ctx.Secondary ? float2(RayRandom(rng), RayRandom(rng)) : fract(blue + light.Emitter.NoiseRotation + RaySampleOffset(view.RayFrame + ctx.SampleOffset));
    }
    const uint shadow_mask = record.Instance.Casters;
    if (MultipleShadowSamples && light.Area && style.Distance < 0 && all(float3(style.Color) == 0)) {
        RayMediumState media{};
        if (ctx.Media) media = *ctx.Media;
        radiance *= AreaShadowVisibility(scene, rt, in.WorldPosition, ctx.GeometricNormal, light.Emitter, noise, media, shadow_mask);
    } else {
        float3 shadow_vector = light.ToLight;
        if (light.Area) {
            const float2 sample = eevee_ltc::sample_shape(noise, light.Emitter.Rectangle);
            shadow_vector += light.Emitter.X * sample.x + light.Emitter.Y * sample.y;
        }
        float3 shadow_direction = light.Area ? normalize(shadow_vector) : light.L;
        const float3 origin = RayOrigin(in.WorldPosition, ctx.GeometricNormal, shadow_direction);
        float offset = dot(origin - in.WorldPosition, shadow_direction);
        if (EnableMeshLights && record.Source.Type == LightType::Mesh) {
            shadow_vector -= origin - in.WorldPosition;
            if (dot(shadow_vector, light.L) <= 0) return false;
            shadow_direction = normalize(shadow_vector);
            offset = 0;
        }
        const float maximum = min(distant ? INFINITY : length(shadow_vector), style.Distance < 0 ? INFINITY : style.Distance) - offset;
        if (maximum <= 0) return true;
        const RayGeometry shadow_geometry = rt.Geometry(shadow_mask);
        if ((style.Falloff > 0 && style.Distance > 0) || any(float3(style.Color) != 0)) {
            radiance *= StyledVisibility(scene, shadow_geometry, origin, shadow_direction, maximum, ctx.Media ? *ctx.Media : RayMediumState{}, style, offset);
        }
#ifdef FILTER_AREA_SHADOWS
        else if (primary && light.Area && !EnableTransmission && !EnableAlphaBlend) {
            radiance *= ctx.ShadowNeighbors.visibility(!RayOccluded(scene, shadow_geometry, origin, shadow_direction, maximum, OpaqueShadows, CullShadowBackfaces));
        }
#endif
        else
            radiance *= SampledShadowTransmittance(scene, shadow_geometry, origin, shadow_direction, maximum, ctx.Media ? *ctx.Media : RayMediumState{});
    }
    return true;
}

// The part of a light that volumes pass toward a surface.
// As a separate function, it adds one copy of the march to a pipeline instead of one for each light loop.
__attribute__((noinline)) float3 VolumeVisibility(const thread Scene &scene, LightRecord record, const thread PbrLight &light, float3 position) {
    if (!EnableVolumes || !EnableShadows || !scene.View.Volumes.Count || !record.Source.Shadows || record.Source.Shadow.Distance == 0) return float3(1);
    const bool distant = record.Source.Type == LightType::Directional || record.Source.Type == LightType::Dome;
    const float limit = distant ? VolumeFar : length(light.ToLight), reach = record.Source.Shadow.Distance;
    return mix(float3(record.Source.Shadow.Color), float3(1), exp(-VolumeDepth(scene, position, light.Area ? normalize(light.ToLight) : light.L, reach < 0 ? limit : min(limit, reach), record.Instance.Casters, scene.View.VolumeShutter.z)));
}

__attribute__((always_inline)) inline uint SceneLightCount(constant SceneViewUBO &view) { return EnableSceneLights ? view.LightCount + (EnableMeshLights ? view.MeshLightCount : 0u) : 0u; }

#include "Emitter.h"

// The same endpoint drives radiance, BSDF and visibility in every shading pass.
template<typename Shade>
__attribute__((always_inline)) inline void ForEachLight(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, const thread PbrClosure &cl, texture2d_array<float> lut, OpPrograms programs, Shade shade, bool sample_mesh = true) {
    const float3 position = ctx.In.WorldPosition;
    if (!SceneLightCount(view)) return;
    auto it = TiledLightIterator::make(scene, position, view.DomeStart, TiledLights);
    // Share the directional sample budget across skies. A random cyclic start gives every
    // dome the same inclusion probability, even when there are more skies than samples.
    const uint samples = max(view.RayShadowSamples, 1u) * max(view.LightStrata, 1u);
    if (EnableMeshLights && view.MeshLightCount && sample_mesh) {
        uint seed = RaySeed(scene, ctx) ^ 0x8f12ed4bu;
        // Rotate a full-precision per-pixel scramble across frames. A repeating tile alone misses small leaves.
        const uint2 pixel = uint2(ctx.In.Position.xy);
        uint scramble = RayHash(pixel.x ^ RayHash(pixel.y));
        const float2 offset = fract(RaySampleOffset(view.RayFrame + ctx.SampleOffset)) / float2(samples, 1);
        const float2 noise = ctx.Secondary ? float2(RayRandom(seed), RayRandom(seed)) : fract(float2(RayRandom(scramble), RayRandom(scramble)) + offset);
        for (uint k = 0; k < samples; ++k, FinishStackWrites()) {
            uint index;
            const float2 choice = fract(noise + eevee_denoise::hammersley(k, samples));
            const auto emitted = SampleMeshLight(scene, programs, ctx.InstanceSlot, position, float4(choice, RayRandom(seed), RayRandom(seed)), index);
            if (!any(emitted.Radiance > 0)) continue;
            PbrLight light{emitted.L, emitted.Target, emitted.Radiance / float(samples), false, {}};
            shade(MeshLightAt(scene, index), light);
        }
    }
    const uint domes = DomeSampling ? view.LightCount - view.DomeStart : 0;
    const uint first = domes > 1 ? RayHash(RaySeed(scene, ctx)) % domes : 0;
    uint sky = 0;
    for (;;) {
        uint i = sky ? view.DomeStart : it.next(TiledLights);
        uint count = samples;
        if (i >= view.DomeStart) {
            if (sky >= min(samples, domes)) break;
            i = view.DomeStart + (first + sky) % domes;
            count = samples / domes + uint(sky < samples % domes);
            ++sky;
        }
        const auto record = LightAt(scene.B, view, i);
        if (EnableLightLinks && !scene.Includes(record.Instance.Receivers, ctx.InstanceSlot)) continue;
        device const LightSource &s = record.Source;
        if (s.Intensity <= 0) continue;
        const auto world = scene.Model(record.Instance.Transform);
        const bool sampled = EmitterSampling && s.Sampled != 0;
        const bool area = EnableAreaLights && IsAreaLight(s.Type) && !sampled;
        AreaEmitter emitter{};
        if (area && !PrepareAreaEmitter(scene, s, float3(world.P) - position, emitter, i)) continue;
        if (!sampled) count = 1;
        float2 noise{};
        uint seed = RaySeed(scene, ctx) ^ RayHash(i);
        if (sampled) {
            noise = ctx.Secondary ? float2(RayRandom(seed), RayRandom(seed)) :
                                    fract(lut.read(NoisePixel(view, uint2(ctx.In.Position.xy)), 0u).xy + RaySampleOffset(view.RayFrame + ctx.SampleOffset));
        }
        for (uint k = 0; k < count; ++k, FinishStackWrites()) {
            EmitterLight emitted;
            if (sampled) {
                device const auto &p = BindlessBuffer(PreparedAreaLight, scene.B, view.RayAreaLightSlot)[i];
                const float2 u = fract(noise + float2(p.NoiseRotation) + eevee_denoise::hammersley(k, count));
                emitted = EmitterSample(scene, s, p, world, position, cl, u, RayRandom(seed));
                emitted.Radiance *= sky ? float(domes) / float(samples) : 1.f / float(count);
            } else if (area) {
                emitted = {emitter.Radiance, normalize(emitter.Center), emitter.Center};
            } else {
                emitted = PunctualEmitter(scene, s, world, position, EmitterSampling);
            }
            if (!any(emitted.Radiance > 0)) continue;
            PbrLight light{emitted.L, emitted.Target, emitted.Radiance, area, emitter};
            shade(record, light);
        }
    }
}

inline float4 FaceOverlay(const thread Scene &scene, constant SceneViewUBO &view, uint flags) {
    if ((flags & 3u) == 0u) return float4(0);
    constant ViewportThemeColors &colors = scene.Theme.Colors;
    const bool is_edit_face = view.InteractionMode == InteractionMode::Edit && view.EditElement == Element::Face;
    const float4 selected = is_edit_face ? float4(colors.FaceSelected) : float4(colors.FaceSelectedIncidental);
    return float4((flags & 2u) != 0u ? mix(selected.rgb, float4(colors.ElementActive).rgb, 0.5f) : selected.rgb, selected.a);
}

inline float PbrSurfaceScale(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx) {
    const float exposure = !TransmissionPrepass && !ctx.Secondary ? view.Exposure : 1.0f;
    return exposure * (1.0f - FaceOverlay(scene, view, ctx.In.FaceOverlayFlags).a);
}

inline float3 MaterialChannel(DebugChannel channel, const thread PbrContext &ctx, const thread PbrClosure &cl, float ao, float4 base_color, float3 emissive, bool display) {
    const thread MeshVaryings &in = ctx.In;
    device const PBRMaterial &material = *cl.Material;
    const auto rgb = [&](float3 v) { return display ? linearTosRGB(v) : v; };
    const auto signed_value = [&](auto v) { return display ? (v + 1.0f) * 0.5f : v; };
    const NormalInfo normal_info = cl.Normal;
    float3 dbg = float3(0.0f);
    switch (channel) {
        case DebugChannel::UvCoords0: dbg = float3(CoordinatesOf(ctx.S, ctx.Uvs, 0u).Value, 0.0f); break;
        case DebugChannel::UvCoords1: dbg = float3(CoordinatesOf(ctx.S, ctx.Uvs, 1u).Value, 0.0f); break;
        case DebugChannel::NormalTexture: dbg = signed_value(normal_info.ntex); break;
        case DebugChannel::NormalGeometry: dbg = signed_value(normal_info.ng); break;
        case DebugChannel::NormalShading: dbg = signed_value(cl.N); break;
        case DebugChannel::Tangent: dbg = signed_value(normal_info.t); break;
        case DebugChannel::Bitangent: dbg = signed_value(normal_info.b); break;
        case DebugChannel::TangentW: dbg = float3(signed_value(in.WorldTangent.w)); break;
        case DebugChannel::Alpha: dbg = float3(base_color.a); break;
        case DebugChannel::Occlusion: dbg = float3(ao); break;
        case DebugChannel::Emissive: dbg = rgb(emissive); break;
        case DebugChannel::BaseColor: dbg = display ? linearTosRGB(max(base_color.rgb, 0.0f)) : base_color.rgb; break;
        case DebugChannel::Metallic: dbg = float3(cl.Metallic); break;
        case DebugChannel::Roughness: dbg = float3(cl.Roughness); break;
        case DebugChannel::ClearcoatFactor: dbg = float3(cl.Clearcoat); break;
        case DebugChannel::ClearcoatRoughness: dbg = float3(cl.ClearcoatRoughness); break;
        case DebugChannel::ClearcoatNormal: dbg = signed_value(cl.ClearcoatN); break;
        case DebugChannel::SheenColor: dbg = cl.SheenColor; break;
        case DebugChannel::SheenRoughness: dbg = float3(cl.SheenRoughness); break;
        case DebugChannel::SpecularFactor: dbg = float3(cl.SpecularWeight); break;
        case DebugChannel::SpecularColor: dbg = cl.SpecularColor; break;
        case DebugChannel::TransmissionFactor: dbg = float3(cl.Transmission); break;
        case DebugChannel::VolumeThickness: {
            const float denom = material.Volume.ThicknessFactor * in.WorldScale;
            dbg = !display ? float3(cl.Thickness) : denom > 0.0f ? float3(cl.Thickness / denom) :
                                                                   float3(0.0f);
        } break;
        case DebugChannel::DiffuseTransmissionFactor: dbg = rgb(float3(cl.DiffuseTransmission)); break;
        case DebugChannel::DiffuseTransmissionColor: dbg = rgb(cl.DiffuseTransmissionColor); break;
        case DebugChannel::IridescenceFactor: dbg = float3(cl.Iridescence); break;
        // Iridescence thickness normalizes to the reference implementation's 1200 nm range.
        case DebugChannel::IridescenceThickness: dbg = float3(cl.IridescenceThickness / (display ? (cl.OpenPbr ? 1.2f : 1200.f) : 1.f)); break;
        case DebugChannel::AnisotropyStrength: dbg = float3(cl.AnisotropyStrength); break;
        case DebugChannel::AnisotropyDirection: dbg = float3(signed_value(cl.AnisotropyDirection), 0.0f); break;
    }
    return dbg;
}

__attribute__((always_inline)) inline float4 PbrSurfaceColor(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, const thread PbrClosure &cl, float3 color, float ao) {
    const thread MeshVaryings &in = ctx.In;
    device const PBRMaterial &material = *cl.Material;
    float4 base_color = cl.BaseColor;
    // Transparent USD surfaces carry coverage separately from the foreground radiance.
    if (material.AlphaMode == MaterialAlphaMode::Blend && !TransparentSurface(material)) base_color.a = cl.Opacity;
    const float3 emissive = cl.HasSurface() ? SurfaceTerms(cl).Emission() : cl.Emission;
    color += EnableMeshLights ? emissive * ctx.EmissionWeight : emissive;

    if (EnableDebug && view.DebugChannel != DebugChannel::None)
        return float4(MaterialChannel(view.DebugChannel, ctx, cl, ao, base_color, emissive, true), base_color.a);

    if (!TransmissionPrepass && !ctx.Secondary) color *= view.Exposure;

    if (const float4 overlay = FaceOverlay(scene, view, in.FaceOverlayFlags); overlay.a > 0.0f) color = mix(color, overlay.rgb, overlay.a);

    return float4(color, base_color.a);
}

// MaterialX PBR, Normalized Diffusion Profile. The radial density 2πr R(r)
// mixes exponentials of means radius and 3 * radius with probabilities 1/4 and 3/4.
// All three channels share one projection and one lighting sample. Choose the face by
// optical thickness and divide by the joint mixture density of distance and face.
__attribute__((noinline)) float3 ScatterLight(const thread Scene &scene, const thread PbrContext &ctx, const thread RayScene &rt, float3 weight, float3 radius, float3 through, float thickness, uint rng) {
    const float3 d = max(radius, 1.e-7f);
    const uint channel = min(uint(3.f * RayRandom(rng)), 2u);
    const bool back = RayRandom(rng) < through[channel];
    const float u = RayRandom(rng);
    const float r = -log(1.f - u) * d[channel] * (RayRandom(rng) < .25f ? 1.f : 3.f);
    const float3 density = (exp(-r / d) + exp(-r / (3.f * d))) / d * (back ? through : 1.f - through);
    weight *= density / max(dot(density, float3(1.f / 3.f)), 1.e-20f);
    if (!any(weight > 0.f)) return float3(0);
    const float angle = 2.f * M_PI_F * RayRandom(rng);
    const float3 normal = back ? -ctx.GeometricNormal : ctx.GeometricNormal;
    const float3 offset = RayFrame(normal) * float3(r * cos(angle), r * sin(angle), 0);
    const float span = max(2.f * r, 1.e-4f * ctx.In.WorldScale);
    const float3 center = ctx.In.WorldPosition + normal * (back ? thickness : 0.f);
    const auto hit = ObjectBoundary(ctx, rt, ray{center + offset + normal * span, -normal, 0.f, span * 2.f});
    MeshVaryings point{};
    point.WorldPosition = center;
    float3 ng = normal, n = normal;
    if (hit.Distance > 0.f) {
        const auto sample = DecodeRaySurface(scene, rt.Geometry(), hit.Instance, hit.Primitive, hit.Barycentric);
        if (dot(normal, sample.GeometricNormal) > 0.f) {
            point.WorldPosition = sample.V.WorldPosition;
            ng = sample.GeometricNormal;
            n = safeNormalize(ShadingWorldNormal(sample.V), ng);
            if (dot(n, ng) < 0.f) n = -n;
        }
    }
    PbrContext entry{scene, point};
    entry.InstanceSlot = ctx.InstanceSlot;
    entry.Secondary = true;
    entry.GeometricNormal = ng;
    entry.Outgoing = n;
    entry.SampleOffset = ctx.SampleOffset;
    entry.Media = ctx.Media;
    PbrClosure diffuse{};
    diffuse.N = diffuse.V = n;
    diffuse.NdotV = 1;
    diffuse.DiffuseWeight = 1;
    float3 light = DiffuseEnvironment(scene, n);
    ForEachLight(scene, scene.View, entry, diffuse, rt.Lut, rt.Programs, [&](LightRecord record, thread PbrLight &sample) {
        bool sampled;
        if (!LightVisibility(scene, entry, rt, diffuse, record, sample, rng, false, 0.f, true, sample.Radiance, sampled)) return;
        const float response = sample.Area ? AreaIntegral(rt.Lut, sample.Emitter, eevee_ltc::diffuse(n, n)) : DiffusePdf(n, sample.L, 0);
        light += sample.Radiance * (response * record.Source.Diffuse);
    });
    return weight * light;
}

// Direct contributions for primary and secondary rays. The glass closure supplies
// transmission and indirect reflection for its fraction of the surface.
__attribute__((always_inline)) inline float3 DirectLighting(const thread Scene &scene, const thread PbrContext &ctx, const thread RayScene &rt, const thread PbrClosure &cl, bool primary, bool glass = false) {
    const auto area = AreaTerms(scene.View, cl, rt.Lut);
    float2 noise{};
    if (primary && EnableShadows && !MultipleShadowSamples && !EnableTransmission && !EnableAlphaBlend && EnableAreaLights && SceneLightCount(scene.View) && !ctx.Secondary)
        noise = rt.Lut.read(NoisePixel(scene.View, uint2(ctx.In.Position.xy)), 0u).xy;
    uint rng = RaySeed(scene, ctx);
    float3 direct(0);
    ForEachLight(scene, scene.View, ctx, cl, rt.Lut, rt.Programs, [&](LightRecord record, thread PbrLight &light) __attribute__((always_inline)) {
        bool sampled;
        if (!LightVisibility(scene, ctx, rt, cl, record, light, rng, primary, noise, true, light.Radiance, sampled)) return;
        light.Radiance *= VolumeVisibility(scene, record, light, ctx.In.WorldPosition);
        const bool mesh = EnableMeshLights && record.Source.Type == LightType::Mesh;
        const auto l = ReflectLight(cl, light, area, rt.Lut, true, record.Source.Diffuse, record.Source.Specular, nullptr, mesh && primary && TraceReflections ? scene.View.RayMaxRoughness : 0.f, mesh && glass);
        direct += l.Diffuse + l.Glossy;
    });
    if (cl.Spatial) {
        if (EnableOpenPbr && EnableDiffuseTrans && any(cl.ScatterWeight > 0.f))
            direct += ScatterLight(scene, ctx, rt, cl.ScatterWeight, cl.ScatterRadius, cl.ScatterThrough, cl.Thickness, rng);
        if (cl.HasSurface() && cl.Thickness > 0.f) {
            const SurfaceTerms terms(cl);
            for (uint i = 0; i < terms.Count(); ++i) {
                const auto l = terms.Lobe(i);
                if (l.Kind == SurfaceLobeKind::Subsurface && !l.Transmission) {
                    const float3 radius = terms.Radius(l);
                    const auto through = DiffuseThrough(cl.Thickness, radius, *terms.Read(l.Anisotropy));
                    direct += ScatterLight(scene, ctx, rt, terms.Get(i, true).Color, radius, through, cl.Thickness, rng);
                }
            }
        }
    }
    return direct;
}

inline float4 ShadeSecondary(const thread Scene &scene, const thread PbrContext &ctx, uint topology, float2 point_coord, const thread RayScene &rt) {
    float4 base_color, unlit;
    if (ShadeUnlit<false>(scene, scene.View, ctx, topology, point_coord, base_color, unlit)) return unlit;
    const PbrClosure cl = EvaluatePbrMaterial<false>(scene, scene.View, ctx, base_color, rt.Lut, &rt);
    const float3 direct = DirectLighting(scene, ctx, rt, cl, false);
    const auto image = ImageLight(scene, scene.View, ctx, cl);
    return PbrSurfaceColor(scene, scene.View, ctx, cl, direct + image.Diffuse + image.Glossy, image.Occlusion);
}
