#pragma once
#include "AreaLight.h"
#include "EeveeDiffuse.h"
#include "EeveeGlass.h"
#include "MaterialX.h"
#include "ibl.metal"

// Define BSDF × cosine, directional albedo, prefiltered environment, area-light transform, sample and probability per lobe.
// A closure scales each lobe by a weight that depends on the view direction only.

inline float GgxAlpha(float roughness) { return max(roughness * roughness, 1e-3f); }

inline float ZeltnerAlbedo(float nv, float roughness) {
    return pbrlib::mx_zeltner_sheen_dir_albedo(nv, clamp(roughness, 0.01f, 1.f));
}
inline float2 ZeltnerInverse(float nv, float roughness) {
    const float y = clamp(roughness, 0.01f, 1.f);
    return {pbrlib::mx_zeltner_sheen_ltc_aInv(nv, y), pbrlib::mx_zeltner_sheen_ltc_bInv(nv, y)};
}
struct FuzzLobe {
    float3 N, V;
    float NdotV, Roughness;
    float Distribution(float3 l) const {
        return dot(N, l) > 0.f ? pbrlib::mx_zeltner_sheen_brdf(l, V, N, NdotV, clamp(Roughness, .01f, 1.f)) : 0.f;
    }
    float3 Sample(float2 u, thread float &pdf) const {
        return pbrlib::mx_zeltner_sheen_importance_sample(float2(u.y, 1.f - u.x), V, N, Roughness, pdf);
    }
    float3 Sample(float2 u) const {
        float pdf;
        return Sample(u, pdf);
    }
};

inline float3 GgxEnvironment(const thread Scene &scene, float3 n, float3 v, float roughness) { return getIBLRadianceGGX(scene, n, v, roughness); }

// `u.x` selects the height in the cap and `u.y` the angle around the normal.
// A reflection below the surface has zero probability.
inline eevee_microfacet::BsdfSample GgxSample(float3 n, float3 v, float alpha, float2 u) {
    const float3x3 frame = RayFrame(n);
    auto sample = eevee_microfacet::SampleReflection(u, transpose(frame) * v, alpha);
    sample.direction = frame * sample.direction;
    return sample;
}
inline float GgxPdf(float3 n, float3 v, float3 l, float alpha) { return eevee_microfacet::ReflectionPdf(n, l, v, alpha); }

// Keep the bounded cap for isotropic reflections. Others use the exact two-axis slope distribution.
struct GgxProposal {
    float3 N, V, T;
    float2 Alpha;
    float Ior = 0;
    bool Bounded() const { return Ior == 0.f && Alpha.x == Alpha.y; }
    float3x3 Frame() const { return float3x3(T, cross(N, T), N); }
    eevee_microfacet::VisibleGgx Visible() const { return {transpose(Frame()) * V, max(Alpha, 1e-3f), Ior}; }
    float3 Sample(float2 u) const {
        if (!Bounded()) return Frame() * Visible().Direction(u);
        const auto sample = GgxSample(N, V, max(Alpha.x, 1e-3f), u);
        return sample.pdf > 0.f ? sample.direction : float3(0);
    }
    float Pdf(float3 l) const {
        return Bounded() ? GgxPdf(N, V, l, max(Alpha.x, 1e-3f)) : Visible().Evaluate(transpose(Frame()) * l).pdf;
    }
};

inline float3 DiffuseEnvironment(const thread Scene &scene, float3 n) { return getDiffuseLight(scene, n); }
// Samples the cosine-weighted hemisphere about `n`, or about `-n` for transmission.
inline float3 DiffuseSample(float3 n, float2 u, bool transmission) { return RayFrame(n) * eevee_diffuse::sample(u, transmission); }
// The probability of the mixture that transmits a `transmission` fraction of its samples.
inline float DiffusePdf(float3 n, float3 l, float transmission) { return eevee_diffuse::pdf(dot(n, l), transmission); }

inline float SheenAlpha(float roughness) { return roughness * roughness; }
inline float SheenValue(float alpha, float nl, float nv, float nh) {
    return nl > 0.f ? nl * pbrlib::mx_imageworks_sheen_brdf(nl, nv, nh, alpha) : 0.f;
}
inline float SheenAlbedo(float roughness, float nv) {
    return pbrlib::mx_imageworks_sheen_dir_albedo(nv, SheenAlpha(roughness));
}
inline float3 SheenSample(float3 n, float2 u) {
    const float radius = sqrt(saturate(1.0f - u.x * u.x)), phi = 2.0f * M_PI_F * u.y;
    return RayFrame(n) * float3(radius * cos(phi), radius * sin(phi), u.x);
}
inline float SheenPdf(float3 n, float3 l) { return dot(n, l) > 0.0f ? 0.5f / M_PI_F : 0.0f; }

inline eevee_ltc::LTCData FuzzLtc(FuzzLobe fuzz) {
    const float2 inverse = ZeltnerInverse(fuzz.NdotV, fuzz.Roughness);
    const float3x3 transform(float3(inverse.x, 0, 0), float3(0, inverse.x, 0), float3(inverse.y, 0, 1));
    const auto frame = pbrlib::mx_orthonormal_basis_ltc(fuzz.V, fuzz.N, fuzz.NdotV);
    return {transform * transpose(frame), 1.f, eevee_ltc::LTCFormFactorType::OneSidedCosineSphereClipped};
}

// Specular transmission: the GGX distribution of the light direction mirrored through the surface, without a Fresnel factor.
inline float TransmissionValue(float3 n, float3 v, float3 l, float alpha, float ior) {
    const float alpha_t = applyIorToRoughness(alpha, ior);
    const float3 l_mirror = normalize(l + 2.0f * n * dot(-l, n));
    const float3 h = normalize(l_mirror + v);
    const float nl = saturate(dot(n, l_mirror));
    const float nv = max(dot(n, v), 1e-6f), nh = saturate(dot(n, h));
    const float width = max(alpha_t, 1e-3f);
    return nl > 0.f ? eevee_microfacet::bxdf_ggx_D(nh, width) * pbrlib::mx_ggx_smith_G2(nl, nv, width) / (4.f * nv * nl) : 0.f;
}
