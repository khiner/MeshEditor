#pragma once
#include "DirectEmitter.h"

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
inline GgxProposal ReflectionProposal(const thread PbrClosure &cl, bool coat) {
    if (coat) return {cl.ClearcoatN, cl.V, cl.CoatT, EnableAnisotropy && cl.OpenPbr ? cl.CoatAlpha : float2(GgxAlpha(cl.ClearcoatRoughness))};
    return {cl.N, cl.V, cl.AnisotropicT, cl.HasAnisotropy ? cl.AnisotropicAlpha : float2(GgxAlpha(cl.Roughness))};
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
        (weights.Specular > 0.0f ? weights.Specular * ReflectionProposal(cl, false).Pdf(L) : 0.0f) +
        (weights.Sheen > 0.0f ? weights.Sheen * SheenPdf(cl.N, L) : 0.0f) +
        (weights.Coat > 0.0f ? weights.Coat * ReflectionProposal(cl, true).Pdf(L) : 0.0f) +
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
            return t.Sample(u);
        }
        return float3(0);
    }
    if (component < weights.Diffuse) return DiffuseSample(cl.N, u, component < weights.Diffuse * weights.Transmitted);
    if (component < weights.Diffuse + weights.Sheen) return SheenSample(cl.N, u);
    if (EnableFuzz && component < weights.Diffuse + weights.Sheen + weights.Fuzz) return cl.Fuzz.Sample(u);
    const bool coat = component >= weights.Diffuse + weights.Sheen + weights.Fuzz + weights.Specular;
    return ReflectionProposal(cl, coat).Sample(u);
}
// Return incident light divided by its sampling density. Receiver cosine belongs to the closure.
__attribute__((always_inline)) inline EmitterLight EmitterSample(const thread Scene &scene, device const LightSource &s, device const PreparedAreaLight &p, Affine world, float3 position, const thread PbrClosure &cl, float2 u, float choice) {
    if (!DomeSampling || s.Type != LightType::Dome) return SampleDirectEmitter(scene, s, p, world, position, u, choice);
    if (!p.Valid) return {};
    const auto m = world.Linear.Unpack();
    float3 color = s.Intensity * float3(s.Color);
    const auto frame = DomeFrame(m, s.Pole);
    const auto weights = SampleWeights(cl, 1, true);
    const bool mapped = s.Texture != InvalidSlot;
    const float proposal = weights.Total == 0 ? 1.f : mapped ? .5f :
                                                               .125f;
    float3 L;
    if (choice < proposal) L = mapped ? frame * SampleRayEnvironment(BindlessBuffer(float, scene.B, s.Distribution), u) : SampleCap(float3(0, 1, 0), u, 2);
    else L = SampleLobe(cl, weights, u, (choice - proposal) / (1 - proposal));
    if (dot(L, L) == 0 || BehindSurface(cl, L)) return {};
    const float3 local = transpose(frame) * L;
    const float map_pdf = mapped ? RayEnvironmentPdf(BindlessBuffer(float, scene.B, s.Distribution), local) : .25f / M_PI_F;
    const float pdf = mix(SamplePdf(cl, weights, L), map_pdf, proposal);
    if (pdf <= 0) return {};
    if (mapped) color *= scene.SampleCubeLod(s.Texture, local, 0).rgb;
    color /= pdf;
    return {color * AngularEmission(scene, s, m, getLightEmissionDirection(world), -L), L, L};
}
