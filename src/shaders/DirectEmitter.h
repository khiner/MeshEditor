#pragma once
#include "AreaLight.h"
#include "Dome.h"
#include "RayRandom.h"

// Incident light, its direction and the vector to the emitting point.
struct EmitterLight {
    float3 Radiance, L, Target;
};

// Return incident light from a light without size.
__attribute__((always_inline)) inline EmitterLight PunctualEmitter(const thread Scene &scene, device const LightSource &s, Affine world, float3 position, bool profiles) {
    const float3 axis = getLightEmissionDirection(world);
    const bool sun = s.Type == LightType::Directional;
    const float3 target = sun ? -axis : float3(world.P) - position, L = safeNormalize(target, -axis);
    const float d = max(length(target), LIGHT_EPSILON);
    const float attenuation = sun ? 1.f : LightFalloff(s.Range, d) / (d * d);
    float3 intensity = attenuation * s.Intensity * float3(s.Color);
    if (s.Cone || s.Focus > 0 || s.Profile != InvalidSlot) intensity *= AngularEmission(scene, s, world.Linear.Unpack(), axis, -L, profiles);
    return {intensity, L, target};
}

// Uniform solid angle about the central ray. Store 1-cos(a) directly for small angular diameters.
inline float3 SampleCap(float3 axis, float2 u, float extent) {
    const float h = u.x * extent, r = sqrt(max(0.f, h * (2 - h))), t = 2 * M_PI_F * u.y;
    return RayFrame(axis) * float3(r * cos(t), r * sin(t), 1 - h);
}

// Keep direct emitter sampling separate from shadow traversal without passing the surface closure across a call.
// It reads the light from its buffers. Arguments that hold copies take more registers than a call has, and callers then read wrong values of their own.
__attribute__((noinline)) EmitterLight SampleDirectEmitter(const thread Scene &scene, device const LightSource &s, device const PreparedAreaLight &p, Affine world, float3 position, float2 u, float choice) {
    if (!p.Valid) return {};
    const auto m = world.Linear.Unpack();
    float3 axis = getLightEmissionDirection(world);
    float3 color = s.Intensity * float3(s.Color);
    const float3 center = float3(world.P) - position;
    float3 L, target;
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
            if (d2 <= r2) return {};
            const float3 forward = center * rsqrt(d2);
            const float h = (r2 / d2) / (1 + sqrt(1 - r2 / d2));
            L = SampleCap(forward, u, h);
            const float projection = dot(L, center);
            const float3 perpendicular = cross(center, L);
            target = L * ((d2 - r2) / (projection + sqrt(max(0.f, r2 - dot(perpendicular, perpendicular)))));
            color *= 2 * M_PI_F * h * p.Radiance;
            color *= LightFalloff(s.Range, sqrt(d2));
            return {color * AngularEmission(scene, s, m, axis, -L), L, target};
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
        if (d2 <= 0) return {};
        L = target * rsqrt(d2);
        const float facing = s.Type == LightType::Cylinder && s.ShadowSize == 0 ? length(cross(normalize(x), L)) : saturate(dot(normal, -L));
        color *= (measure * p.Radiance * facing) / d2;
        color *= LightFalloff(s.Range, length(center));
    }
    return {color * AngularEmission(scene, s, m, axis, -L), L, target};
}
