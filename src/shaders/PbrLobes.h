#pragma once
#include "AreaLight.h"
#include "EeveeDiffuse.h"
#include "EeveeGlass.h"
#include "OpenPbrLobes.h"
#include "ibl.metal"

// Define BSDF × cosine, directional albedo, prefiltered environment, area-light transform, sample and probability per lobe.
// A closure scales each lobe by a weight that depends on the view direction only.

inline float GgxAlpha(float roughness) { return max(roughness * roughness, 1e-3f); }

inline float GgxReflection(float3 h, float2 alpha, float nl, float nv) {
    nv = max(nv, 1e-6f);
    alpha = max(alpha, 1e-3f);
    return nl > 0 ? pbrlib::mx_ggx_NDF(h, alpha) * pbrlib::mx_ggx_smith_G2(nl, nv, pbrlib::mx_average_alpha(alpha)) / (4.f * nv) : 0.f;
}
inline float GgxValue(float alpha, float nl, float nv, float nh) {
    return GgxReflection(float3(sqrt(saturate(1.f - nh * nh)), 0, nh), float2(alpha), nl, nv);
}
inline float GgxAnisotropicValue(float2 alpha, float3 n, float3 v, float3 h, float3 t, float3 b, float nl) {
    return GgxReflection(float3(dot(t, h), dot(b, h), dot(n, h)), alpha, nl, dot(n, v));
}

inline float3 GgxEnvironment(const thread Scene &scene, float3 n, float3 v, float roughness) { return getIBLRadianceGGX(scene, n, v, roughness); }

// `u.x` selects the height in the cap and `u.y` the angle around the normal.
// A reflection below the surface has zero probability.
inline eevee_microfacet::BsdfSample GgxSample(float3 n, float3 v, float alpha, float2 u) {
    const float3x3 frame = RayFrame(n);
    const float phi = 2.0f * M_PI_F * u.y;
    auto sample = eevee_microfacet::bxdf_ggx_sample_reflection(float3(u.x, cos(phi), sin(phi)), transpose(frame) * v, alpha, true);
    sample.direction = frame * sample.direction;
    if (dot(n, sample.direction) <= 0.0f) sample.pdf = 0.0f;
    return sample;
}
inline float GgxPdf(float3 n, float3 v, float3 l, float alpha) { return dot(n, l) > 0.0f ? eevee_microfacet::bxdf_ggx_eval_reflection(n, l, v, alpha, true).pdf : 0.0f; }

inline float DiffuseValue(float3 n, float3 l) { return saturate(dot(n, l)) / M_PI_F; }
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
    return nl > 0.f ? GgxValue(alpha_t, nl, saturate(dot(n, v)), saturate(dot(n, h))) / nl : 0.f;
}
