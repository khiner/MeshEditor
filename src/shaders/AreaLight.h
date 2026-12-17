#pragma once
#include "EeveeLtc.h"
#include "EeveeMicrofacet.h"
#include "gpu/Hash.h"
#include "punctual.metal"

struct AreaEmitter {
    eevee_ltc::LightShape Shape;
    float3 Center, X, Y, Radiance;
    bool Rectangle;
    float2 NoiseRotation;
};

// Surface area in world meters. The three cofactor columns scale oriented surface elements.
inline float RoundArea(float3 x, float3 y, float3 z, bool tube) {
    const float3 a = cross(y, z), b = cross(z, x), c = cross(x, y);
    const float scale = max(length(b), length(c));
    if (scale == 0) return 0;
    const float eps = 1.e-5f * scale * scale;
    if (abs(dot(b, b) - dot(c, c)) < eps && abs(dot(b, c)) < eps &&
        (tube || (abs(dot(a, a) - dot(b, b)) < eps && abs(dot(a, b)) + abs(dot(a, c)) < eps)))
        return scale * (tube ? 2 : 4) * M_PI_F;
    // Midpoint quadrature on the circular cross section or equal-solid-angle sphere.
    const uint rings = tube ? 1u : 64u;
    float sum = 0;
    for (uint i = 0; i < rings; ++i) {
        const float u = (float(i) + .5f) / float(rings);
        const float h = tube ? 0 : u;
        const float radial = sqrt(1 - h * h);
        for (uint j = 0; j < 64; ++j) {
            const float t = (float(j) + .5f) * (2 * M_PI_F / 64);
            sum += length(h * a + radial * (cos(t) * b + sin(t) * c));
        }
    }
    return sum * ((tube ? 2 : 4) * M_PI_F / (64 * float(rings)));
}
inline PreparedAreaLight PrepareAreaLight(LightRecord light, Affine world, uint index) {
    PreparedAreaLight result{};
    const auto m = world.Linear.Unpack();
    const LightSource s = light.Source;
    float area = 1;
    if (IsAreaLight(s.Type)) {
        const float2 size = max(float2(s.Size), 0.f) * .5f;
        result.X = m[0] * size.x;
        result.Y = m[1] * size.y;
        const float3 normal = cross(float3(result.X), float3(result.Y));
        area = length(normal) * (s.Type == LightType::Rectangle ? 4 : M_PI_F);
        if (area <= 0) return result;
        result.Z = normalize(normal) * (determinant(m) < 0 ? -1.f : 1.f);
        if (!s.Sampled) {
            if (determinant(m) < 0) result.Y = -float3(result.Y);
            // Rotate the disk parameterization to the principal axes of the world ellipse.
            const float3 x = result.X, y = result.Y;
            if (s.Type == LightType::Ellipse && dot(x, y) != 0) {
                const float a = .5f * atan2(2 * dot(x, y), dot(x, x) - dot(y, y));
                result.X = cos(a) * x + sin(a) * y;
                result.Y = cos(a) * y - sin(a) * x;
            }
        }
    } else if (s.Type != LightType::Dome && s.Type != LightType::Directional) {
        const bool tube = s.Type == LightType::Cylinder;
        result.X = m[0] * (tube ? s.Size.x : s.ShadowSize);
        result.Y = m[1] * s.ShadowSize;
        result.Z = m[2] * s.ShadowSize;
        if (tube && (s.Size.x <= 0 || length(float3(result.X)) == 0)) return result;
        if (s.ShadowSize > 0) {
            if (determinant(m) == 0) return result;
            const float3 x = result.X, y = result.Y, z = result.Z;
            const float r2 = dot(x, x), eps = r2 * 1.e-5f;
            if (!tube && abs(dot(y, y) - r2) + abs(dot(z, z) - r2) + abs(dot(x, y)) + abs(dot(x, z)) + abs(dot(y, z)) < eps) {
                result.Valid = 2u;
                area = 4 * M_PI_F * r2;
            } else if (s.Normalize) area = RoundArea(x, y, z, tube);
        }
    }
    if (area <= 0) return result;
    result.Radiance = s.Normalize ? 1 / area : 1;
    if (!result.Valid) result.Valid = 1u;
    result.NoiseRotation = float2(HashMix(index) & 65535u, HashMix(index + 17u) & 65535u) / 65536.0f;
    return result;
}

inline bool PrepareAreaEmitter(const thread Scene &scene, LightSource light, float3 center, thread AreaEmitter &emitter, uint light_index) {
    emitter.Center = center;
    const float falloff = LightFalloff(light.Range, length(center));
    if (falloff == 0.0f) return false;
    const PreparedAreaLight prepared = BindlessBuffer(PreparedAreaLight, scene.B, scene.View.RayAreaLightSlot)[light_index];
    if (!prepared.Valid || dot(float3(prepared.Z), emitter.Center) <= 0.0f) return false;
    emitter.NoiseRotation = prepared.NoiseRotation;
    emitter.X = prepared.X;
    emitter.Y = prepared.Y;
    emitter.Rectangle = light.Type == LightType::Rectangle;
    emitter.Shape = eevee_ltc::shape(emitter.Center, emitter.X, emitter.Y, emitter.Rectangle);
#ifdef FILTER_AREA_SHADOWS
    // PrepareAreaLight applies the same mirror sign to Y and Z of the emitter's orthonormal rotation basis.
    emitter.Shape.N = float3(prepared.Z);
#endif
    emitter.Radiance = float3(light.Color) * (falloff * prepared.Radiance * light.Intensity);
    return any(emitter.Radiance > 0.0f);
}

// Preserve a separate compiled boundary around the ellipse cubic solver.
__attribute__((noinline)) float AreaIntegral(texture2d_array<float> table, const thread eevee_ltc::LightShape &shape, float3 L, bool rectangle, eevee_ltc::LTCData data) {
    return rectangle ? eevee_ltc::evaluate_quad(table, shape, L, data) : eevee_ltc::evaluate_disk(table, shape, L, data);
}
inline float AreaIntegral(texture2d_array<float> table, const thread AreaEmitter &emitter, eevee_ltc::LTCData data) {
    return AreaIntegral(table, emitter.Shape, normalize(emitter.Center), emitter.Rectangle, data);
}
// EEVEE uses exit geometry and refracted cosine for solid transmission and original roughness and view cosine for thin sheets.
inline float AreaTransmission(texture2d_array<float> table, const thread AreaEmitter &emitter, float3 N, float3 V, float roughness, float ior, float thickness) {
    const float perceived = thickness == 0.0f ? roughness : eevee_microfacet::bxdf_ggx_perceived_roughness_transmission(roughness, ior);
    if (thickness != 0.0f) {
        const float3 L = eevee_microfacet::bxdf_ggx_dominant_direction_transmission(N, V, ior, perceived);
        N = -eevee_microfacet::Thickness{thickness}.shape_intersect(N, L).hit_N;
        V = -L;
    }
    const float3 R = thickness == 0.0f ? -V : refract(-V, N, ior);
    if (dot(R, R) == 0.0f) return 0.0f;
    const float nv = dot(-N, R);
    const float2 uv = float2(perceived, sqrt(saturate(1.0f - nv))) * (63.0f / 64.0f) + (0.5f / 64.0f);
    const float4 p = table.sample(eevee_ltc::linear_sampler, uv, 18u, level(0));
    const float3x3 inverse(float3(p.x, 0, p.y), float3(0, 1, 0), float3(p.z, 0, p.w));
    const float3 frame_v = dot(-N, V) < -0.999999f ? -V : V;
    const eevee_ltc::LTCData data{inverse * transpose(eevee_ltc::from_incident_vector(-N, frame_v)), saturate((perceived - 0.15f) * 2.5f), eevee_ltc::LTCFormFactorType::OneSidedCosineSphereClipped};
    return AreaIntegral(table, emitter, data);
}
