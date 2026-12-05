#pragma once
#include <metal_stdlib>
using namespace metal;

// The lobes OpenPBR adds to the glTF lobe set, in the frame of the surface normal.
// Each value is the BSDF times the cosine of the light direction.

// Energy-compensated Oren-Nayar diffuse reflection (EON), on Fujii's single-scattering lobe.
constant float EonFujii1 = 0.5f - 2.0f / (3.0f * M_PI_F);
constant float EonFujii2 = 2.0f / 3.0f - 28.0f / (15.0f * M_PI_F);
// The directional albedo of the single-scattering lobe of unit color at the cosine `mu`.
inline float EonSingleAlbedo(float mu, float roughness) {
    const float a = 1.0f / (1.0f + EonFujii1 * roughness), b = roughness * a;
    const float c = clamp(mu, 1e-6f, 1.0f), s = sqrt(max(0.0f, 1.0f - c * c));
    const float g = s * (acos(c) - s * c) + 2.0f * ((s / c) * (1.0f - s * s * s) - s) / 3.0f;
    return a + b * g / M_PI_F;
}
// The hemispherical average of the single-scattering albedo.
inline float EonSingleAverage(float roughness) {
    const float a = 1.0f / (1.0f + EonFujii1 * roughness);
    return a * (1.0f + EonFujii2 * roughness);
}
// The color of the multiple-scattering lobe that restores the energy the single-scattering lobe loses.
inline float3 EonMultipleColor(float3 color, float roughness) {
    const float average = EonSingleAverage(roughness);
    return color * color * average / (1.0f - color * max(0.0f, 1.0f - average));
}
inline float3 EonValue(float3 color, float roughness, float NdotL, float NdotV, float LdotV) {
    if (NdotL <= 0.0f) return float3(0);
    const float s = LdotV - NdotL * NdotV;
    const float stinv = s > 0.0f ? s / max(max(NdotL, NdotV), 1e-6f) : s;
    const float3 single = color * (1.0f + roughness * stinv) / (1.0f + EonFujii1 * roughness);
    const float average = EonSingleAverage(roughness);
    const float3 multiple = EonMultipleColor(color, roughness) * max(1e-7f, 1.0f - EonSingleAlbedo(NdotV, roughness)) * max(1e-7f, 1.0f - EonSingleAlbedo(NdotL, roughness)) / max(1e-7f, 1.0f - average);
    return (single + multiple) * NdotL / M_PI_F;
}
inline float3 EonAlbedo(float3 color, float roughness, float NdotV) { return mix(EonMultipleColor(color, roughness), color, EonSingleAlbedo(NdotV, roughness)); }

// Zeltner's sheen: a linearly transformed cosine whose frame's x axis is the view direction projected onto the surface.
// Its distribution integrates to one over the hemisphere, and the lobe's value is the distribution times the directional albedo.
inline float ZeltnerRoughness(float roughness) { return clamp(roughness, 0.01f, 1.0f); }
// The directional albedo, by a Gaussian fit.
inline float ZeltnerAlbedo(float NdotV, float roughness) {
    const float x = NdotV, y = ZeltnerRoughness(roughness);
    const float s = y * (0.0206607f + 1.58491f * y) / (0.0379424f + y * (1.32227f + y));
    const float m = y * (-0.193854f + y * (-1.14885f + y * (1.7932f - 0.95943f * y * y))) / (0.046391f + y);
    const float o = y * (0.000654023f + (-0.0207818f + 0.119681f * y) * y) / (1.26264f + y * (-1.92021f + y));
    const float z = (x - m) / s;
    return exp(-0.5f * z * z) / (s * sqrt(2.0f * M_PI_F)) + o;
}
// The inverse transform's diagonal and shear, by rational fits.
inline float2 ZeltnerInverse(float NdotV, float roughness) {
    const float x = NdotV, y = ZeltnerRoughness(roughness);
    return {(2.58126f * x + 0.813703f * y) * y / (1.0f + 0.310327f * x * x + 2.60994f * x * y), sqrt(1.0f - x) * (y - 1.0f) * y * y * y / (0.0000254053f + 1.71228f * x - 1.71506f * x * y + 1.34174f * y * y)};
}
// The distribution of a light direction `w` in the lobe's frame, where `inverse` holds the inverse transform's diagonal and shear.
inline float ZeltnerDistribution(float3 w, float2 inverse) {
    const float3 original{inverse.x * w.x + inverse.y * w.z, inverse.x * w.y, w.z};
    const float length2 = dot(original, original), scale = inverse.x / length2;
    return max(original.z, 0.0f) / M_PI_F * scale * scale;
}
// Samples a direction in the lobe's frame by the distribution, which is its probability.
inline float3 ZeltnerSample(float2 u, float2 inverse, thread float &pdf) {
    const float radius = sqrt(u.x), phi = 2.0f * M_PI_F * u.y;
    const float3 original{radius * cos(phi), radius * sin(phi), sqrt(max(0.0f, 1.0f - u.x))};
    float3 w{(original.x - original.z * inverse.y) / inverse.x, original.y / inverse.x, original.z};
    const float length2 = dot(w, w);
    w *= rsqrt(length2);
    const float scale = inverse.x * length2;
    pdf = max(w.z, 0.0f) / M_PI_F * scale * scale;
    return w;
}

// The F82-tint Fresnel: a Schlick Fresnel from `f0` to `f90` less `b` times the cosine times its sixth power of one less it.
// `b` makes the value at the cosine of one seventh the Schlick value times the tint.
inline float3 F82Coefficient(float3 f0, float3 f90, float3 tint) {
    constexpr float f = 6.0f / 7.0f, f5 = f * f * f * f * f, f6 = f5 * f;
    return mix(f0, f90, f5) * (1.0f - tint) * (7.0f / f6);
}
inline float3 F82Fresnel(float3 f0, float3 f90, float3 b, float cosine) {
    const float c = saturate(cosine), m = 1.0f - c, m5 = m * m * m * m * m;
    return mix(f0, f90, m5) - b * c * m5 * m;
}

// OpenPBR's specular anisotropy: the GGX alphas along the tangent and the bitangent.
inline float2 OpenPbrAnisotropicAlpha(float alpha, float anisotropy) {
    const float t = alpha * sqrt(2.0f / (1.0f + (1.0f - anisotropy) * (1.0f - anisotropy)));
    return {t, (1.0f - anisotropy) * t};
}
