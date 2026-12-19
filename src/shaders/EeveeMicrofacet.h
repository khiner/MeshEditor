/* SPDX-FileCopyrightText: 2023 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later
 * Bounded VNDF sampling and refraction adapted from Blender 222853b0d7e eevee_bxdf_microfacet.bsl.hh.
 */
#pragma once
#include "EeveeThickness.h"
#include "MaterialX.h"
#include <metal_stdlib>
using namespace metal;
namespace eevee_microfacet {
struct BsdfSample {
    float3 direction;
    float pdf;
};
struct BsdfEval {
    float throughput, pdf;
};
inline float square(float x) { return x * x; }
inline float safe_rcp(float x) { return x == 0.0f ? 0.0f : 1.0f / x; }
inline float3 safe_normalize(float3 x) { return x * safe_rcp(length(x)); }
inline float bxdf_ggx_D(float nh, float alpha) {
    return pbrlib::mx_ggx_NDF(float3(sqrt(saturate(1.f - nh * nh)), 0, nh), float2(alpha));
}

// Bounded spherical cap for an isotropic reflector. The normalization depends on
// the view and width alone and is shared by ray generation and reconstruction.
struct ReflectionCap {
    float K, Length;
    ReflectionCap(float nv, float alpha) {
        const float sin2 = saturate(1.f - square(nv));
        const float s2 = square(1.f + sqrt(sin2)), a2 = square(alpha);
        K = (1.f - a2) * s2 / (s2 + a2 * square(nv));
        Length = sqrt(a2 * sin2 + square(nv));
    }
    float Pdf(float nv, float d) const { return d / (2.f * (K * nv + Length)); }
};
inline BsdfSample SampleReflection(float2 u, float3 v, float alpha) {
    if (v.z <= 0.f) return {};
    const ReflectionCap cap(v.z, alpha);
    const float3 vh = float3(alpha * v.xy, v.z) / cap.Length;
    const float z = mix(-vh.z * cap.K, 1.f, u.x);
    const float phi = 2.f * M_PI_F * u.y;
    const float3 h = vh + float3(sqrt(saturate(1.f - z * z)) * float2(cos(phi), sin(phi)), z);
    const float3 ht = normalize(float3(alpha * h.xy, max(0.f, h.z)));
    const float3 direction = reflect(-v, ht);
    return {direction, direction.z > 0.f ? cap.Pdf(v.z, pbrlib::mx_ggx_NDF(ht, float2(alpha))) : 0.f};
}
inline float ReflectionPdf(float3 n, float3 l, float3 v, float alpha) {
    const float nv = dot(n, v);
    if (nv <= 0.f || dot(n, l) <= 0.f) return 0.f;
    return ReflectionCap(nv, alpha).Pdf(nv, bxdf_ggx_D(saturate(dot(n, safe_normalize(l + v))), alpha));
}

// Visible-normal proposal in the material tangent frame. Reflection and refraction
// share the visible facets but use different changes of variables to a light direction.
struct VisibleGgx {
    float3 V;
    float2 Alpha;
    float Ior; // Zero selects reflection.
    float Masking(float3 w) const {
        const float z = abs(w.z);
        return 2.f * z / (z + length(float3(Alpha * w.xy, z)));
    }
    float3 Direction(float2 u) const {
        if (V.z <= 0.f) return float3(0);
        if (abs(Ior - 1.f) < 1e-4f) return -V;
        const auto h = pbrlib::mx_ggx_importance_sample_VNDF(float2(u.y, 1.f - u.x), V, Alpha);
        const auto l = Ior > 0.f ? refract(-V, h, 1.f / Ior) : reflect(-V, h);
        return (Ior > 0.f ? l.z < 0.f : l.z > 0.f) ? l : float3(0);
    }
    BsdfEval Evaluate(float3 l) const {
        if (V.z <= 0.f || (Ior > 0.f ? l.z >= 0.f : l.z <= 0.f)) return {};
        if (abs(Ior - 1.f) < 1e-4f) return dot(l, V) < -.999999f ? BsdfEval{1e6f, 1e6f} : BsdfEval{};
        float3 h = V + (Ior > 0.f ? Ior : 1.f) * l;
        const float inv = safe_rcp(length(h));
        h *= Ior > 1.f ? -inv : inv;
        if (h.z <= 0.f || dot(V, h) <= 0.f) return {};
        float pdf = pbrlib::mx_ggx_NDF(h, Alpha) * Masking(V) / V.z;
        if (Ior > 0.f) {
            if (dot(l, h) >= 0.f) return {};
            pdf *= dot(V, h) * -dot(l, h) * square(Ior * inv);
        } else pdf *= .25f;
        return {pdf * Masking(l), pdf};
    }
};

float bxdf_ggx_perceived_roughness_transmission(float roughness, float ior) {
    /* This is a very rough mapping used by manually curve fitting the apparent roughness
     * (blurriness) of GGX reflections and GGX refraction.
     * A better fit is desirable if it is in the same order of complexity. */
    return roughness *
        sqrt((ior > 1.0f) ? (1.0f - 1.0f / ior) : (saturate(1.0f - ior) * 0.64f));
}

float3 bxdf_ggx_dominant_direction_transmission(float3 N, float3 V, float ior, float roughness) {
    /* Reusing same thing as bxdf_ggx_dominant_direction_reflection for now with the roughness mapped
     * to reflection roughness. */
    float m = square(roughness);
    float3 R = refract(-V, N, 1.0f / ior);
    float smoothness = 1.0f - m;
    float fac = smoothness * (sqrt(smoothness) + m);
    return normalize(mix(-N, R, fac));
}
} // namespace eevee_microfacet
