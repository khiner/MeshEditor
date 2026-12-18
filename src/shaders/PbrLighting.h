#pragma once
#include "EeveeDenoise.h"
#include "LightCullingLib.h"
#include "PbrMaterial.h"
#include "RayGuide.h"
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
        if (EnableFuzz && cl.HasFuzz) area.Fuzz = cl.Fuzz.Ltc();
    }
    return area;
}

// Group diffuse reflection and both transmission terms separately from GGX reflection, sheen and coat.
struct PbrLightColor {
    float3 Diffuse, Glossy;
};
__attribute__((always_inline)) inline PbrLightColor ReflectLight(const thread PbrClosure &cl, const thread PbrLight &light, const thread PbrAreaTerms &area, texture2d_array<float> lut, bool diffuse, float diffuse_gain = 1, float specular_gain = 1, thread float *pdf = nullptr) {
    const float3 n = cl.N, v = cl.V, L = light.L;
    float3 l_diffuse(0), l_glossy(0), transmitted(0);
    if (cl.HasSurface()) {
        const SurfaceTerms terms(cl);
        const float3 h = safeNormalize(L + v, n);
        const float vh = clampedDot(v, h);
        const bool traced = pdf != nullptr;
        const bool glossy = !traced || TracedReflection(cl.Roughness, cl.Surface->S.View) > 0;
        const bool back = traced && dot(cl.Surface->GeometricNormal, L) * dot(cl.Surface->GeometricNormal, v) < 0;
        for (uint i = 0; i < terms.Count(); ++i) {
            float weight;
            const auto t = terms.Get(i, light.Area ? -1 : vh, traced ? &weight : nullptr);
            if (!(t.Glossy() ? glossy : diffuse)) continue;
            if (traced) {
                *pdf += weight * t.Pdf(v, L);
                if (t.Back() != back) continue;
            }
            if (light.Area) {
                if (t.Glossy()) l_glossy += t.Energy() * AreaIntegral(lut, light.Emitter, eevee_ltc::ggx(lut, t.N, v, t.Roughness));
                else l_diffuse += t.Energy() * AreaIntegral(lut, light.Emitter, eevee_ltc::diffuse(t.N, t.Back() ? -v : v));
                continue;
            }
            const float nl = clampedDot(t.N, L);
            if (nl <= 0) continue;
            if (t.Glossy()) {
                const float d = D_GGX_anisotropic(dot(t.N, h), dot(t.T, h), dot(t.B, h), t.Alpha.x, t.Alpha.y);
                const float f = DielectricFresnel(vh, 1 / t.Ior);
                const float weight = traced ? TracedReflection(t.Roughness, cl.Surface->S.View) : 1;
                l_glossy += t.Color * (d * V_GGX(nl, t.NdotV, sq(t.Roughness)) * nl * f * t.Compensation(f) * weight);
            } else {
                const float s = max(clampedDot(v, L) - nl * t.NdotV, 0.0f);
                const float r = sq(t.Roughness);
                const float oren = 1 - 0.5f * r / (r + 0.33f) + 0.45f * r / (r + 0.09f) * s / max(nl, t.NdotV);
                l_diffuse += t.Color * (oren * nl / Pi);
            }
        }
    } else if (light.Area) {
        const thread AreaEmitter &emitter = light.Emitter;
        const float diffuse_area = AreaIntegral(lut, emitter, area.Diffuse);
        if (diffuse) {
            l_diffuse = cl.DiffuseWeight * diffuse_area;
            if (cl.DiffuseTransmission > 0.0f) l_diffuse += cl.DiffuseTransmissionWeight * AreaIntegral(lut, emitter, area.Back);
            if (cl.Transmission > 0.0f) {
                device const PBRMaterial &material = *cl.Material;
                transmitted = cl.TransmissionWeight * AreaTransmission(lut, emitter, n, v, cl.Roughness, cl.Ior, material.Volume.Shape == ThicknessShape::Slab ? -cl.Thickness : cl.Thickness);
            }
        }
        l_glossy = cl.SpecularAlbedo * AreaIntegral(lut, emitter, area.Specular);
        if (cl.HasSheen) l_glossy += cl.SheenWeight * cl.SheenAlbedo * diffuse_area;
        if (cl.HasClearcoat) l_glossy += cl.CoatAlbedo * AreaIntegral(lut, emitter, area.Coat);
        if (EnableFuzz && cl.HasFuzz) l_glossy += cl.FuzzWeight * cl.FuzzAlbedo * AreaIntegral(lut, emitter, area.Fuzz);
    } else {
        const float3 h = EnableDiffuseTrans ? safeNormalize(L + v, n) : normalize(L + v);
        const float NdotL = clampedDot(n, L), NdotH = clampedDot(n, h), VdotH = clampedDot(v, h);
        const float alpha = GgxAlpha(cl.Roughness);
        if (diffuse) {
            // Normalize the EON lobe by its directional albedo.
            if (EnableDiffuseRoughness && cl.Eon.Roughness > 0.0f) l_diffuse = cl.DiffuseWeight * cl.Eon.Value(NdotL, cl.NdotV, dot(L, v)) / max(cl.Eon.Albedo, 1e-6f);
            else l_diffuse = cl.DiffuseWeight * DiffuseValue(n, L);
            if (cl.DiffuseTransmission > 0.0f) l_diffuse += cl.DiffuseTransmissionWeight * DiffuseValue(-n, L);
            if (cl.Transmission > 0.0f) transmitted = cl.TransmissionWeight * TransmissionValue(n, v, safeNormalize(light.ToLight - cl.TransmissionRay, L), alpha, cl.Ior);
        }
        const float specular = !cl.HasAnisotropy ? GgxValue(alpha, NdotL, cl.NdotV, NdotH) :
            EnableOpenPbr && cl.OpenPbr          ? OpenPbrAnisotropicValue(cl.AnisotropicAlpha, n, v, L, h, cl.AnisotropicT, cl.AnisotropicB, NdotL) :
                                                   GgxAnisotropicValue(alpha, cl.AnisotropyStrength, n, v, L, h, cl.AnisotropicT, cl.AnisotropicB, NdotL);
        l_glossy = specular * (EnableMetalTint && cl.OpenPbr ? F82Fresnel(cl.SpecularF0, cl.SpecularF90, cl.SpecularF82, VdotH) : F_Schlick(cl.SpecularF0, cl.SpecularF90, VdotH));
        if (cl.HasSheen) l_glossy += cl.SheenWeight * SheenValue(cl.SheenAlpha, NdotL, cl.NdotV, NdotH);
        if (EnableFuzz && cl.HasFuzz) l_glossy += cl.FuzzWeight * cl.FuzzAlbedo * cl.Fuzz.Distribution(L);
        if (cl.HasClearcoat) {
            const float3 n_cc = cl.ClearcoatN;
            l_glossy += GgxValue(GgxAlpha(cl.ClearcoatRoughness), clampedDot(n_cc, L), cl.ClearcoatNdotV, clampedDot(n_cc, h)) * F_Schlick(float3(cl.CoatF0), float3(cl.CoatF90), VdotH);
        }
    }
    return {(l_diffuse * diffuse_gain + transmitted * specular_gain) * light.Radiance, l_glossy * specular_gain * light.Radiance};
}

// Occlusion applies to the layers beneath the coat.
struct PbrImageLight {
    float3 Diffuse, Glossy;
    float Occlusion;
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
                const float3 radiance = t.Alpha.x == t.Alpha.y ? GgxEnvironment(scene, t.N, cl.V, t.Roughness) :
                    getIBLRadianceAnisotropy(scene, t.N, cl.V, t.Roughness, 1 - min(t.Alpha.x,t.Alpha.y) / max(t.Alpha.x,t.Alpha.y), t.Alpha.x > t.Alpha.y ? t.B : t.T);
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
    if (cl.Transmission > 0.0f) {
        const bool real = !TransmissionPrepass && view.UseRealTransmission != 0u && view.TransmissionFramebufferSamplerSlot != InvalidSlot;
        // glTF dispersion is twenty times the OpenPBR dispersion scale divided by its Abbe number.
        const float dispersion = EnableOpenPbr && cl.OpenPbr ? 20.0f * material.Dispersion / max(material.OpenPbr.DispersionAbbe, 1e-6f) : material.Dispersion;
        diffuse += cl.TransmissionWeight * getVolumeRefraction(scene, n, v, ctx.In.WorldPosition, cl.Thickness, cl.Roughness, cl.Ior, dispersion, real);
    }
    float3 glossy = cl.SpecularAlbedo * (cl.HasAnisotropy ? getIBLRadianceAnisotropy(scene, n, v, cl.Roughness, cl.AnisotropyStrength, cl.AnisotropicB) : GgxEnvironment(scene, n, v, cl.Roughness));
    if (cl.HasSheen) glossy += cl.SheenWeight * cl.SheenAlbedo * irradiance;
    const PbrOcclusion occlusion = ctx.Occlusion(material);
    diffuse *= occlusion.Scale;
    glossy *= occlusion.Scale;
    if (cl.HasClearcoat) glossy += cl.CoatAlbedo * GgxEnvironment(scene, cl.ClearcoatN, v, cl.ClearcoatRoughness);
    if (EnableFuzz && cl.HasFuzz) glossy += cl.FuzzWeight * cl.FuzzAlbedo * irradiance;
    return {diffuse, glossy, occlusion.Value};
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
        return media.Count == 0u ? AreaRayTransmittanceEmpty(scene, geometry, origin, direction, maximum, transmit) : AreaRayTransmittance(scene, geometry, origin, direction, maximum, transmit, media);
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

__attribute__((always_inline)) inline bool LightVisibility(
    const thread Scene &scene, const thread PbrContext &ctx, const thread RayScene &rt, const thread PbrClosure &cl, LightRecord record, const thread PbrLight &light,
    thread uint &rng, bool primary, float2 primary_noise, bool trace, thread float3 &radiance, thread bool &sampled
) {
    sampled = record.Source.Sampled != 0;
    if (!EnableShadows || !record.Source.Shadows || record.Instance.Casters == InvalidOffset || !scene.View.RayInstanceCount) return true;
    constant SceneViewUBO &view = scene.View;
    const thread MeshVaryings &in = ctx.In;
    // Reject zero-contribution punctual lights before tracing their visibility.
    if (all(light.Radiance == float3(0)) ||
        (!cl.HasSurface() && !light.Area && dot(cl.N, light.L) <= 0.0f && (!cl.HasClearcoat || dot(cl.ClearcoatN, light.L) <= 0.0f) &&
         cl.DiffuseTransmission == 0.0f && cl.Transmission == 0.0f)) return false;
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
        const float3 shadow_direction = light.Area ? normalize(shadow_vector) : light.L;
        const float3 origin = RayOrigin(in.WorldPosition, ctx.GeometricNormal, shadow_direction);
        const float offset = dot(origin - in.WorldPosition, shadow_direction);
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
        else radiance *= SampledShadowTransmittance(scene, shadow_geometry, origin, shadow_direction, maximum, ctx.Media ? *ctx.Media : RayMediumState{});
    }
    return true;
}

__attribute__((always_inline)) inline uint SceneLightCount(constant SceneViewUBO &view) { return EnableSceneLights ? view.LightCount : 0u; }

#include "Emitter.h"

// The same endpoint drives radiance, BSDF and visibility in every shading pass.
template<typename Shade>
__attribute__((always_inline)) inline void ForEachLight(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, const thread PbrClosure &cl, texture2d_array<float> lut, Shade shade) {
    const float3 position = ctx.In.WorldPosition;
    if (!SceneLightCount(view)) return;
    auto it = TiledLightIterator::make(scene, position, view.DomeStart, TiledLights);
    // Share the directional sample budget across skies. A random cyclic start gives every
    // dome the same inclusion probability, even when there are more skies than samples.
    const uint samples = max(view.RayShadowSamples, 1u) * max(view.LightStrata, 1u);
    const uint domes = EmitterSampling ? view.LightCount - view.DomeStart : 0;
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
        const auto s = record.Source;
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
        for (uint k = 0; k < count; ++k) {
            float3 L{}, target{}, intensity{};
            if (sampled) {
                const auto p = BindlessBuffer(PreparedAreaLight, scene.B, view.RayAreaLightSlot)[i];
                const float2 u = fract(noise + float2(p.NoiseRotation) + eevee_denoise::hammersley(k, count));
                intensity = EmitterSample(scene, s, p, world, position, cl, u, RayRandom(seed), L, target) * (sky ? float(domes) / float(samples) : 1.f / float(count));
            } else if (area) {
                target = emitter.Center;
                L = normalize(target);
                intensity = emitter.Radiance;
            } else {
                const float3 axis = getLightEmissionDirection(world);
                const bool sun = s.Type == LightType::Directional;
                target = sun ? -axis : float3(world.P) - position;
                L = safeNormalize(target, -axis);
                const float d = max(length(target), LIGHT_EPSILON);
                const float attenuation = sun ? 1.f : LightFalloff(s.Range, d) / (d * d);
                intensity = attenuation * s.Intensity * float3(s.Color);
                if (s.Cone || s.Focus > 0 || s.Profile != InvalidSlot)
                    intensity *= AngularEmission(scene, s, world.Linear.Unpack(), axis, -L, EmitterSampling);
            }
            if (!any(intensity > 0)) continue;
            PbrLight light{L, target, intensity, area, emitter};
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

// Discard masked fragments during rasterization and return zero coverage for listed fragments.
template<bool Fragment, bool Culls = Fragment>
__attribute__((always_inline)) inline float4 PbrSurfaceColor(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, const thread PbrClosure &cl, float3 color, float ao) {
    const thread MeshVaryings &in = ctx.In;
    device const PBRMaterial &material = *cl.Material;
    float4 base_color = cl.BaseColor;
    float3 emissive = float3(material.EmissiveFactor) * material.EmissiveStrength;
    if (ctx.Samples(material.EmissiveTexture, PbrInput::Emissive)) emissive *= ctx.SampleTexture(material.EmissiveTexture).rgb;
    if (ctx.Computes(PbrInput::Emissive)) emissive = ctx.Computed3(PbrInput::Emissive) * material.EmissiveStrength;
    if (cl.HasSurface()) emissive = SurfaceTerms(cl).Emission();
    else if (EnableOpenPbr && cl.OpenPbr) emissive *= cl.EmissionTint;
    else if (cl.HasClearcoat) emissive *= cl.CoatThroughput;
    color += emissive;

    if (material.AlphaMode == MaterialAlphaMode::Mask) {
        if constexpr (Culls)
            if (!ctx.Secondary && base_color.a < material.AlphaCutoff) {
                if constexpr (Fragment) discard_fragment();
                else return float4(0.0f);
            }
        base_color.a = 1.0f;
    }

    if (view.DebugChannel != DebugChannel::None) {
        const NormalInfo normal_info = cl.Normal;
        float3 dbg = float3(0.0f);
        switch (view.DebugChannel) {
            case DebugChannel::UvCoords0: dbg = float3(in.TexCoord0, 0.0f); break;
            case DebugChannel::UvCoords1: dbg = float3(in.TexCoord1, 0.0f); break;
            case DebugChannel::NormalTexture: dbg = (normal_info.ntex + 1.0f) * 0.5f; break;
            case DebugChannel::NormalGeometry: dbg = (normal_info.ng + 1.0f) * 0.5f; break;
            case DebugChannel::NormalShading: dbg = (cl.N + 1.0f) * 0.5f; break;
            case DebugChannel::Tangent: dbg = (normal_info.t + 1.0f) * 0.5f; break;
            case DebugChannel::Bitangent: dbg = (normal_info.b + 1.0f) * 0.5f; break;
            case DebugChannel::TangentW: dbg = float3((in.WorldTangent.w + 1.0f) * 0.5f); break;
            case DebugChannel::Alpha: dbg = float3(base_color.a); break;
            case DebugChannel::Occlusion: dbg = float3(ao); break;
            case DebugChannel::Emissive: dbg = linearTosRGB(emissive); break;
            case DebugChannel::BaseColor: dbg = linearTosRGB(max(base_color.rgb, 0.0f)); break;
            case DebugChannel::Metallic: dbg = float3(cl.Metallic); break;
            case DebugChannel::Roughness: dbg = float3(cl.Roughness); break;
            case DebugChannel::ClearcoatFactor: dbg = float3(cl.Clearcoat); break;
            case DebugChannel::ClearcoatRoughness: dbg = float3(cl.ClearcoatRoughness); break;
            case DebugChannel::ClearcoatNormal: dbg = (cl.ClearcoatN + 1.0f) * 0.5f; break;
            case DebugChannel::SheenColor: dbg = cl.SheenColor; break;
            case DebugChannel::SheenRoughness: dbg = float3(cl.SheenRoughness); break;
            case DebugChannel::SpecularFactor: dbg = float3(cl.SpecularWeight); break;
            case DebugChannel::SpecularColor: dbg = cl.SpecularColor; break;
            case DebugChannel::TransmissionFactor: dbg = float3(cl.Transmission); break;
            case DebugChannel::VolumeThickness: {
                const float denom = material.Volume.ThicknessFactor * in.WorldScale;
                dbg = denom > 0.0f ? float3(cl.Thickness / denom) : float3(0.0f);
            } break;
            case DebugChannel::DiffuseTransmissionFactor: dbg = linearTosRGB(float3(cl.DiffuseTransmission)); break;
            case DebugChannel::DiffuseTransmissionColor: dbg = linearTosRGB(cl.DiffuseTransmissionColor); break;
            case DebugChannel::IridescenceFactor: dbg = float3(cl.Iridescence); break;
            // Iridescence thickness normalizes to the reference implementation's 1200 nm range.
            case DebugChannel::IridescenceThickness: dbg = float3(cl.IridescenceThickness / 1200.0f); break;
            case DebugChannel::AnisotropyStrength: dbg = float3(cl.AnisotropyStrength); break;
            case DebugChannel::AnisotropyDirection: dbg = float3((cl.AnisotropyDirection + 1.0f) * 0.5f, 0.0f); break;
        }
        return float4(dbg, base_color.a);
    }

    if (!TransmissionPrepass && !ctx.Secondary) color *= view.Exposure;

    if (const float4 overlay = FaceOverlay(scene, view, in.FaceOverlayFlags); overlay.a > 0.0f) color = mix(color, overlay.rgb, overlay.a);

    return float4(color, base_color.a);
}

// Direct contributions for primary and secondary rays. The glass closure supplies
// transmission and indirect reflection for its fraction of the surface.
__attribute__((always_inline)) inline float3 DirectLighting(const thread Scene &scene, const thread PbrContext &ctx, const thread RayScene &rt, const thread PbrClosure &cl, bool primary, float glass = 0) {
    const auto area = AreaTerms(scene.View, cl, rt.Lut);
    float2 noise{};
    if (primary && EnableShadows && !MultipleShadowSamples && !EnableTransmission && !EnableAlphaBlend && EnableAreaLights && SceneLightCount(scene.View) && !ctx.Secondary)
        noise = rt.Lut.read(NoisePixel(scene.View, uint2(ctx.In.Position.xy)), 0u).xy;
    uint rng = RaySeed(scene, ctx);
    float3 direct(0);
    ForEachLight(scene, scene.View, ctx, cl, rt.Lut, [&](LightRecord record, thread PbrLight &light) __attribute__((always_inline)) {
        bool sampled;
        if (!LightVisibility(scene, ctx, rt, cl, record, light, rng, primary, noise, true, light.Radiance, sampled)) return;
        const auto l = ReflectLight(cl, light, area, rt.Lut, glass < 1, record.Source.Diffuse, record.Source.Specular);
        direct += l.Diffuse * (1 - glass) + l.Glossy;
    });
    return direct;
}

inline float4 ShadeSecondary(const thread Scene &scene, const thread PbrContext &ctx, uint topology, float2 point_coord, const thread RayScene &rt, float glass = 0) {
    float4 base_color, unlit;
    if (ShadeUnlit<false>(scene, scene.View, ctx, topology, point_coord, base_color, unlit)) return unlit;
    const PbrClosure cl = EvaluatePbrMaterial<false>(scene, scene.View, ctx, base_color, rt.Lut);
    const float3 direct = DirectLighting(scene, ctx, rt, cl, false, glass);
    if (glass >= 1) return PbrSurfaceColor<false>(scene, scene.View, ctx, cl, direct, ctx.Occlusion(*cl.Material).Value);
    const auto image = ImageLight(scene, scene.View, ctx, cl);
    return PbrSurfaceColor<false>(scene, scene.View, ctx, cl, direct + (image.Diffuse + image.Glossy) * (1 - glass), image.Occlusion);
}
