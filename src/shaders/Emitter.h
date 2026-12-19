#pragma once
#include "Dome.h"

// Selection probabilities of the lobes a traced ray samples, in proportion to their weighted albedos.
// Transmitted is the fraction of diffuse samples that pass through the surface.
struct RayLobeWeights {
    float Diffuse, Specular, Sheen, Coat, Transmitted, Fuzz, Total;
};
__attribute__((always_inline)) inline RayLobeWeights SampleWeights(const thread PbrClosure &cl, float reflection_weight, bool diffuse_enabled) {
    constexpr float3 Average(1.0f / 3.0f);
    const float reflected = diffuse_enabled ? dot(cl.DiffuseWeight, Average) : 0.0f;
    const float transmitted = diffuse_enabled ? dot(cl.DiffuseTransmissionWeight, Average) : 0.0f;
    const bool glossy = reflection_weight > 0.0f;
    const float specular = glossy ? dot(cl.SpecularAlbedo, Average) : 0.0f;
    const float sheen = glossy && cl.HasSheen ? dot(cl.SheenWeight, Average) : 0.0f;
    const float coat = glossy && cl.HasClearcoat ? cl.CoatAlbedo : 0.0f;
    const float fuzz = EnableFuzz && glossy && cl.HasFuzz ? dot(cl.FuzzWeight, Average) : 0.0f;
    const float diffuse = reflected + transmitted, total = diffuse + specular + sheen + coat + fuzz;
    const float scale = total > 0.0f ? 1.0f / total : 0.0f;
    return {diffuse * scale, specular * scale, sheen * scale, coat * scale, diffuse > 0.0f ? transmitted / diffuse : 0.0f, fuzz * scale, total};
}
__attribute__((always_inline)) inline float SamplePdf(const thread PbrClosure &cl, RayLobeWeights weights, float3 L) {
    if (cl.HasSurface()) {
        const SurfaceTerms terms(cl);
        float pdf = 0;
        for (uint i = 0; i < terms.Count(); ++i) {
            const auto t = terms.Get(i);
            if ((t.Glossy() ? weights.Specular : weights.Diffuse) <= 0) continue;
            pdf += t.Weight() * t.Pdf(L);
        }
        return weights.Total > 0 ? pdf / weights.Total : 0;
    }
    return (weights.Diffuse > 0.0f ? weights.Diffuse * DiffusePdf(cl.N, L, weights.Transmitted) : 0.0f) +
        (weights.Specular > 0.0f ? weights.Specular * GgxPdf(cl.N, cl.V, L, GgxAlpha(cl.Roughness)) : 0.0f) +
        (weights.Sheen > 0.0f ? weights.Sheen * SheenPdf(cl.N, L) : 0.0f) +
        (weights.Coat > 0.0f ? weights.Coat * GgxPdf(cl.ClearcoatN, cl.V, L, GgxAlpha(cl.ClearcoatRoughness)) : 0.0f) +
        (EnableFuzz && cl.HasFuzz ? weights.Fuzz * cl.Fuzz.Distribution(L) : 0.0f);
}
// Samples a direction from the lobe that `component` selects, or returns zero for a sample the lobe rejects.
__attribute__((always_inline)) inline float3 SampleLobe(const thread PbrClosure &cl, RayLobeWeights weights, float2 u, float component) {
    if (cl.HasSurface()) {
        const SurfaceTerms terms(cl);
        float target = component * weights.Total;
        for (uint i = 0; i < terms.Count(); ++i) {
            const auto t = terms.Get(i);
            if ((t.Glossy() ? weights.Specular : weights.Diffuse) <= 0) continue;
            target -= t.Weight();
            if (target >= 0) continue;
            if (!t.Glossy()) return DiffuseSample(t.N, u, false);
            if (t.Cloth()) return t.Kind == SurfaceLobeKind::Fuzz ? t.Fuzz().Sample(u) : SheenSample(t.N, u);
            if (t.Refract) {
                const auto frame = RayFrame(t.N);
                const float phi = 2.f * M_PI_F * u.y;
                const auto transmission = eevee_microfacet::bxdf_ggx_sample_refraction(float3(u.x, cos(phi), sin(phi)), transpose(frame) * t.V, GgxAlpha(t.Roughness), t.Ior, {0.f}, true);
                return transmission.pdf > 0 ? frame * transmission.direction : float3(0);
            }
            const auto sample = GgxSample(t.N, t.V, GgxAlpha(t.Roughness), u);
            return sample.pdf > 0 ? sample.direction : float3(0);
        }
        return float3(0);
    }
    if (component < weights.Diffuse) return DiffuseSample(cl.N, u, component < weights.Diffuse * weights.Transmitted);
    if (component < weights.Diffuse + weights.Sheen) return SheenSample(cl.N, u);
    if (EnableFuzz && component < weights.Diffuse + weights.Sheen + weights.Fuzz) return cl.Fuzz.Sample(u);
    const bool coat = component >= weights.Diffuse + weights.Sheen + weights.Fuzz + weights.Specular;
    const float3 n = coat ? cl.ClearcoatN : cl.N;
    const auto sample = GgxSample(n, cl.V, GgxAlpha(coat ? cl.ClearcoatRoughness : cl.Roughness), u);
    return sample.pdf > 0.0f ? sample.direction : float3(0);
}
// Uniform solid angle about the central ray. Store 1-cos(a) directly for small angular diameters.
inline float3 SampleCap(float3 axis, float2 u, float extent) {
    const float h = u.x * extent, r = sqrt(max(0.f, h * (2 - h))), t = 2 * M_PI_F * u.y;
    return RayFrame(axis) * float3(r * cos(t), r * sin(t), 1 - h);
}

// Keep direct emitter sampling separate from shadow traversal without passing the surface closure across a call.
__attribute__((noinline)) float3 SampleDirectEmitter(const thread Scene &scene, LightSource s, PreparedAreaLight p, Affine world, float3 position, float2 u, float choice, thread float3 &L, thread float3 &target) {
    if (!p.Valid) return float3(0);
    const auto m = world.Linear.Unpack();
    float3 axis = getLightEmissionDirection(world);
    float3 color = s.Intensity * float3(s.Color);
    const float3 center = float3(world.P) - position;
    if (s.Type == LightType::Directional) {
        const float a = s.ShadowSize;
        const float h = sin(.5f * a);
        L = target = SampleCap(-axis, u, 2 * h * h);
        const float c = cos(.5f * a);
        color *= !s.Normalize ? 4 * M_PI_F * h * h : a <= M_PI_F * .5f ? 1 / (c * c) :
                                                                         4 * h * h / (1 + cos(a) * cos(a));
    } else {
        const float3 x = p.X, y = p.Y, z = p.Z;
        if (p.Valid == 2u) {
            const float d2 = dot(center, center), r2 = dot(x, x);
            if (d2 <= r2) return float3(0);
            const float3 forward = center * rsqrt(d2);
            const float h = (r2 / d2) / (1 + sqrt(1 - r2 / d2));
            L = SampleCap(forward, u, h);
            const float projection = dot(L, center);
            const float3 perpendicular = cross(center, L);
            target = L * ((d2 - r2) / (projection + sqrt(max(0.f, r2 - dot(perpendicular, perpendicular)))));
            color *= 2 * M_PI_F * h * p.Radiance;
            color *= LightFalloff(s.Range, sqrt(d2));
            return color * AngularEmission(scene, s, m, axis, -L);
        }
        float3 normal{};
        float measure = 1;
        if (IsAreaLight(s.Type)) {
            const bool rect = s.Type == LightType::Rectangle;
            float2 uv;
            if (s.Texture != InvalidSlot) {
                const auto map = scene.B.Sampler[s.Texture];
                float weight;
                const float2 xy = SamplePanel(BindlessBuffer(float, scene.B, s.Distribution), u, choice, weight);
                color *= weight * map.Texture.sample(map.Sampler, xy, level(0)).rgb;
                uv = 1 - 2 * xy;
            } else uv = eevee_ltc::sample_shape(u, rect);
            target = center + x * uv.x + y * uv.y;
            axis = -z;
            normal = axis;
            measure = length(cross(x, y)) * (rect ? 4 : M_PI_F);
        } else {
            const bool tube = s.Type == LightType::Cylinder;
            const float t = 2 * M_PI_F * u.y;
            const float h = tube ? 0 : 2 * u.x - 1, r = sqrt(max(0.f, 1 - h * h));
            const float3 n(h, r * cos(t), r * sin(t));
            target = center + x * (tube ? u.x - .5f : n.x) + y * n.y + z * n.z;
            if (s.ShadowSize > 0) {
                const float3 cofactor = cross(y, z) * n.x + cross(z, x) * n.y + cross(x, y) * n.z;
                measure = length(cofactor) * (tube ? 2 : 4) * M_PI_F;
                normal = normalize(cofactor) * (determinant(m) < 0 ? -1.f : 1.f);
            }
        }
        const float d2 = dot(target, target);
        if (d2 <= 0) return float3(0);
        L = target * rsqrt(d2);
        const float facing = s.Type == LightType::Cylinder && s.ShadowSize == 0 ? length(cross(normalize(x), L)) : saturate(dot(normal, -L));
        color *= (measure * p.Radiance * facing) / d2;
        color *= LightFalloff(s.Range, length(center));
    }
    return color * AngularEmission(scene, s, m, axis, -L);
}

// Return incident light divided by its sampling density. Receiver cosine belongs to the closure.
__attribute__((always_inline)) inline float3 EmitterSample(const thread Scene &scene, LightSource s, PreparedAreaLight p, Affine world, float3 position, const thread PbrClosure &cl, float2 u, float choice, thread float3 &L, thread float3 &target) {
    if (s.Type != LightType::Dome) return SampleDirectEmitter(scene, s, p, world, position, u, choice, L, target);
    if (!p.Valid) return float3(0);
    const auto m = world.Linear.Unpack();
    float3 color = s.Intensity * float3(s.Color);
    const auto frame = DomeFrame(m, s.Pole);
    const auto weights = SampleWeights(cl, 1, true);
    const bool mapped = s.Texture != InvalidSlot;
    const float proposal = weights.Total == 0 ? 1.f : mapped ? .5f : .125f;
    if (choice < proposal) L = mapped ? frame * SampleRayEnvironment(BindlessBuffer(float, scene.B, s.Distribution), u) : SampleCap(float3(0, 1, 0), u, 2);
    else L = SampleLobe(cl, weights, u, (choice - proposal) / (1 - proposal));
    if (dot(L, L) == 0) return float3(0);
    const float3 local = transpose(frame) * L;
    const float map_pdf = mapped ? RayEnvironmentPdf(BindlessBuffer(float, scene.B, s.Distribution), local) : .25f / M_PI_F;
    const float pdf = mix(SamplePdf(cl, weights, L), map_pdf, proposal);
    if (pdf <= 0) return float3(0);
    if (mapped) color *= scene.SampleCubeLod(s.Texture, local, 0).rgb;
    color /= pdf;
    target = L;
    return color * AngularEmission(scene, s, m, getLightEmissionDirection(world), -L);
}
