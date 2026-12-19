/* SPDX-FileCopyrightText: 2017-2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later
 * Metal port of Blender 222853b0d7e: eevee_bxdf_microfacet, eevee_ray_generate and eevee_thickness_lib.
 */
#pragma once
#include "EeveeMicrofacet.h"
#include "RayTracing.h"
namespace eevee_glass {
inline float square(float x) { return x * x; }
struct Closure {
    float3 N, V, Position, Reflection, Transmission;
    float Roughness, Ior, Thickness;
    float3 direction() const { return eevee_microfacet::bxdf_ggx_dominant_direction_transmission(N, V, Ior, eevee_microfacet::bxdf_ggx_perceived_roughness_transmission(Roughness, Ior)); }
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
        return eevee_microfacet::bxdf_ggx_perceived_roughness_transmission(Roughness, Ior);
    }
};
inline float pdf(Closure cl, uint lobe, float3 direction) {
    float3 n = cl.N, v = cl.V, p = cl.Position;
    if (lobe && abs(cl.Ior - 1.f) < 1e-4f) return dot(direction, v) < -.999999f ? 1e6f : 0.f;
    if (!lobe || cl.Thickness == 0.f)
        return eevee_microfacet::ReflectionPdf(n, lobe ? reflect(direction, n) : direction, v, max(square(cl.roughness(lobe)), 1e-3f));
    cl.amend(n, v, p);
    const auto local = transpose(RayFrame(n));
    const eevee_microfacet::VisibleGgx distribution{local * v, float2(max(square(cl.Roughness), 1e-3f)), 1.f / cl.Ior};
    return distribution.Evaluate(local * direction).pdf;
}
inline float4 generate(Closure cl, uint lobe, float2 noise, thread float3 &origin) {
    float3 n = cl.N, v = cl.V;
    origin = cl.Position;
    const bool refractive = lobe && cl.Thickness != 0.0f;
    if (refractive) cl.amend(n, v, origin);
    const float3x3 frame = RayFrame(n);
    v = transpose(frame) * v;
    const float rough = lobe && !refractive ? cl.roughness(lobe) : cl.Roughness;
    const float alpha = max(square(rough), 1e-3f);
    const float2 u(1.f - noise.x, noise.y);
    eevee_microfacet::BsdfSample sample;
    if (lobe && abs(cl.Ior - 1.f) < 1e-4f) {
        sample = {-v, 1e6f};
    } else if (refractive) {
        const eevee_microfacet::VisibleGgx distribution{v, float2(alpha), 1.f / cl.Ior};
        sample.direction = distribution.Direction(u);
        sample.pdf = distribution.Evaluate(sample.direction).pdf;
    } else {
        sample = eevee_microfacet::SampleReflection(u, v, alpha);
        if (lobe) sample.direction.z = -sample.direction.z;
    }
    return float4(frame * sample.direction, isfinite(sample.pdf) && sample.pdf > 0.0f ? 1.0f / sample.pdf : 0.0f);
}
} // namespace eevee_glass
