/* SPDX-FileCopyrightText: 2017-2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later
 * Metal port of Blender 222853b0d7e: eevee_bxdf_microfacet, eevee_ray_generate and eevee_thickness_lib.
 */
#pragma once
#include "EeveeMicrofacet.h"
#include "RayTracing.h"
namespace eevee_glass {
inline float square(float x) { return x * x; }
inline float apparent_roughness(float roughness, float ior) {
    return roughness * sqrt(ior > 1.0f ? 1.0f - 1.0f / ior : saturate(1.0f - ior) * 0.64f);
}
inline float3 dominant_transmission(float3 n, float3 v, float ior, float roughness) {
    const float m = roughness * roughness, smooth = 1.0f - m;
    return normalize(mix(-n, refract(-v, n, 1.0f / ior), smooth * (sqrt(smooth) + m)));
}
struct Closure {
    float3 N, V, Position, Reflection, Transmission;
    float Roughness, Ior, Thickness;
    float3 direction() const { return dominant_transmission(N, V, Ior, apparent_roughness(Roughness, Ior)); }
    void amend(thread float3 &n, thread float3 &v, thread float3 &origin) const {
        if (Thickness == 0.0f) return;
        const float3 l = direction();
        const auto hit = eevee_microfacet::Thickness{Thickness}.shape_intersect(N, l);
        n = -hit.hit_N;
        origin += hit.hit_P;
        v = -l;
    }
    float transmission_distance() const {
        if (Thickness == 0.0f) return 0.0f;
        const float3 l = direction();
        const float cosine = dot(l, -N);
        return Thickness > 0.0f ? cosine * Thickness : -Thickness / cosine;
    }
    float roughness(uint lobe) const {
        if (!lobe) return Roughness;
        if (Thickness == 0.0f) return saturate(Roughness * sqrt(max(0.0f, 3.4f * (Ior - 1.0f) * square(Ior - 0.5f) / (Ior * Ior * Ior))));
        return apparent_roughness(Roughness, Ior);
    }
};
inline float pdf(Closure cl, uint lobe, float3 direction) {
    float3 n = cl.N, v = cl.V, p = cl.Position;
    if (!lobe) return eevee_microfacet::bxdf_ggx_eval_reflection(n, direction, v, cl.Roughness * cl.Roughness, true).pdf;
    if (cl.Thickness == 0.0f) {
        const float rough = cl.roughness(1u);
        return eevee_microfacet::bxdf_ggx_eval_reflection(n, direction - 2.0f * dot(direction, n) * n, v, rough * rough, true).pdf;
    }
    cl.amend(n, v, p);
    return eevee_microfacet::bxdf_ggx_eval_refraction(n, direction, v, cl.Roughness * cl.Roughness, cl.Ior, {cl.Thickness}, true).pdf;
}
inline float4 generate(Closure cl, uint lobe, float2 noise, thread float3 &origin) {
    float3 n = cl.N, v = cl.V;
    origin = cl.Position;
    const bool refractive = lobe && cl.Thickness != 0.0f;
    if (refractive) cl.amend(n, v, origin);
    const float3x3 frame = RayFrame(n);
    v = transpose(frame) * v;
    const float rough = lobe && !refractive ? cl.roughness(lobe) : cl.Roughness;
    const float alpha = rough * rough;
    const float phi = 2.0f * M_PI_F * noise.y;
    const float3 cylinder(1.0f - noise.x * 0.92f, cos(phi), sin(phi));
    eevee_microfacet::BsdfSample sample;
    if (lobe && cl.Ior == 1.0f) {
        sample = {-v, 1e6f};
    } else if (refractive) {
        sample = eevee_microfacet::bxdf_ggx_sample_refraction(cylinder, v, alpha, cl.Ior, {cl.Thickness}, true);
    } else {
        sample = eevee_microfacet::bxdf_ggx_sample_reflection(cylinder, v, alpha, true);
        if (lobe) sample.direction.z = -sample.direction.z;
    }
    return float4(frame * sample.direction, isfinite(sample.pdf) && sample.pdf > 0.0f ? 1.0f / sample.pdf : 0.0f);
}
} // namespace eevee_glass
