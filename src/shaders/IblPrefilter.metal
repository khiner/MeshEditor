#pragma once
// Environment prefilter kernels bind source and destination textures directly.
#include "CubemapFace.metal"
#include "gpu/CubeFacePushConstants.h"
#include "gpu/PrefilterPushConstants.h"
using namespace metal;

constant float PI = 3.14159265358979323846f;
// The face size of the mip the diffuse irradiance sums.
constant uint IrradianceSourceSize = 32u;

kernel void EquirectToCubemapKernel(
    uint3 gid [[thread_position_in_grid]],
    texture2d<float> equirect_map [[texture(0)]],
    sampler equirect_sampler [[sampler(0)]],
    texture2d_array<float, access::write> cube_face [[texture(1)]],
    constant CubeFacePushConstants &pc [[buffer(0)]]
) {
    const uint face = gid.z;
    const int2 px = int2(gid.xy);
    if (px.x >= int(pc.FaceSize) || px.y >= int(pc.FaceSize)) return;

    const float2 uv = (float2(px) + 0.5f) / float(pc.FaceSize) * 2.0f - 1.0f;
    const float3 dir = FaceDirection(face, uv);

    const float lon = atan2(dir.z, dir.x) / (2.0f * PI) + 0.5f;
    const float lat = asin(clamp(dir.y, -1.0f, 1.0f)) / PI + 0.5f;

    // Equirect images put V=0 at the north pole, and lat 0 is the south pole.
    float2 st(lon, 1 - lat);
    if (pc.Mapping == 2 || pc.Mapping == 3) {
        const float radius = pc.Mapping == 2 ? sqrt((1 - dir.x) * .5f) : acos(clamp(dir.x, -1.f, 1.f)) / PI;
        st = .5f + .5f * radius * float2(-dir.z, -dir.y) / max(length(dir.yz), 1.e-8f);
    } else if (pc.Mapping == 4) {
        // Vertical cross with +Z at the center and -Z folded under the bottom.
        const float3 v(-dir.z, dir.y, dir.x), a = abs(v);
        if (a.x >= a.y && a.x >= a.z) st = float2(v.x > 0 ? 2.5f : .5f, 1.5f) + .5f * float2(v.x > 0 ? -v.z : v.z, -v.y) / a.x;
        else if (a.y >= a.z) st = float2(1.5f, v.y > 0 ? .5f : 2.5f) + .5f * float2(v.x, v.y > 0 ? v.z : -v.z) / a.y;
        else st = float2(1.5f, v.z > 0 ? 1.5f : 3.5f) + .5f * float2(v.x, v.z > 0 ? -v.y : v.y) / a.z;
        st /= float2(3, 4);
    }
    const float4 color = equirect_map.sample(equirect_sampler, st, level(0.0f));
    // Clamp inputs to the largest finite half for filtered cubemaps.
    cube_face.write(min(color, 65504.0f), uint2(px), face);
}

kernel void DiffuseIrradianceKernel(
    uint3 gid [[thread_position_in_grid]],
    texturecube<float> env_map [[texture(0)]],
    texture2d_array<float, access::write> irradiance_face [[texture(1)]],
    constant CubeFacePushConstants &pc [[buffer(0)]]
) {
    const uint face = gid.z;
    const int2 px = int2(gid.xy);
    if (px.x >= int(pc.FaceSize) || px.y >= int(pc.FaceSize)) return;

    const float2 uv = (float2(px) + 0.5f) / float(pc.FaceSize) * 2.0f - 1.0f;
    const float3 normal = FaceDirection(face, uv);

    // Weight each mip texel by solid angle to count environment energy once.
    const uint source_size = env_map.get_width();
    const uint mip = source_size > IrradianceSourceSize ? uint(log2(float(source_size / IrradianceSourceSize))) : 0u;
    const uint size = max(source_size >> mip, 1u);
    float3 irradiance = float3(0.0f);
    for (uint f = 0; f < 6u; ++f) {
        for (uint y = 0; y < size; ++y) {
            for (uint x = 0; x < size; ++x) {
                const float2 t = (float2(x, y) + 0.5f) / float(size) * 2.0f - 1.0f;
                const float cosine = dot(normal, FaceDirection(f, t));
                if (cosine <= 0.0f) continue;
                const float solid_angle = 4.0f / (float(size * size) * pow(1.0f + dot(t, t), 1.5f));
                irradiance += env_map.read(uint2(x, y), f, mip).rgb * cosine * solid_angle;
            }
        }
    }
    // The result is the radiance of a white Lambertian surface, the irradiance over pi.
    irradiance /= PI;
    irradiance_face.write(float4(irradiance, 1.0f), uint2(px), face);
}

inline float RadicalInverse_VdC(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10f;
}

inline float2 Hammersley(uint i, uint N) { return float2(float(i) / float(N), RadicalInverse_VdC(i)); }

inline float3 ImportanceSampleGGX(float2 Xi, float3 N, float roughness) {
    const float a = roughness * roughness;
    const float phi = 2.0f * PI * Xi.x;
    const float cos_theta = sqrt((1.0f - Xi.y) / (1.0f + (a * a - 1.0f) * Xi.y));
    const float sin_theta = sqrt(1.0f - cos_theta * cos_theta);
    const float3 H = float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    const float3 up = abs(N.z) < 0.999f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    const float3 tangent = normalize(cross(up, N));
    const float3 bitangent = cross(N, tangent);
    return normalize(tangent * H.x + bitangent * H.y + N * H.z);
}

inline float DistributionGGX(float NdotH, float roughness) {
    const float a = roughness * roughness;
    const float a2 = a * a;
    const float denom = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    return a2 / max(PI * denom * denom, 1e-6f);
}

kernel void SpecularPrefilterKernel(
    uint3 gid [[thread_position_in_grid]],
    texturecube<float> env_map [[texture(0)]],
    sampler env_sampler [[sampler(0)]],
    texture2d_array<float, access::write> prefilter_face [[texture(1)]],
    constant PrefilterPushConstants &pc [[buffer(0)]]
) {
    const uint face = gid.z;
    const int2 px = int2(gid.xy);
    if (px.x >= int(pc.FaceSize) || px.y >= int(pc.FaceSize)) return;

    const float2 uv = (float2(px) + 0.5f) / float(pc.FaceSize) * 2.0f - 1.0f;
    const float3 N = FaceDirection(face, uv);
    const float3 V = N;

    const uint SAMPLE_COUNT = 1024u;
    const float src_size = float(max(pc.SourceSize, 1u));
    const float max_src_lod = log2(src_size);

    float3 prefiltered = float3(0.0f);
    float total_weight = 0.0f;
    for (uint i = 0u; i < SAMPLE_COUNT; ++i) {
        const float2 Xi = Hammersley(i, SAMPLE_COUNT);
        const float3 H = ImportanceSampleGGX(Xi, N, pc.Roughness);
        const float3 L = normalize(2.0f * dot(V, H) * H - V);
        const float NdotL = max(dot(N, L), 0.0f);
        if (NdotL > 0.0f) {
            const float NdotH = max(dot(N, H), 0.0f);
            const float HdotV = max(dot(H, V), 0.0f);
            const float D = DistributionGGX(NdotH, pc.Roughness);
            const float pdf = max(D * NdotH / max(4.0f * HdotV, 1e-4f), 1e-4f);
            const float mip_level = pc.Roughness == 0.0f ? 0.0f : clamp(0.5f * log2(6.0f * src_size * src_size / (float(SAMPLE_COUNT) * max(pdf, 1e-4f))), 0.0f, max_src_lod);
            prefiltered += env_map.sample(env_sampler, L, level(mip_level)).rgb * NdotL;
            total_weight += NdotL;
        }
    }
    prefiltered = total_weight > 0.0f ? prefiltered / total_weight : float3(0.0f);
    prefilter_face.write(float4(prefiltered, 1.0f), uint2(px), face);
}
