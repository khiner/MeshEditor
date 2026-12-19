#pragma once
#include "MaterialX.h"

struct EonLobe {
    float Roughness;
    float3 Color, Albedo;
    float3 Value(float nl, float nv, float lv) const {
        return nl > 0.f ? pbrlib::mx_oren_nayar_compensated_diffuse(max(nv, 1e-6f), nl, lv, Roughness, Color) * (nl / M_PI_F) : float3(0);
    }
};
inline EonLobe PrepareEon(float3 color, float roughness, float nv) {
    return {roughness, color, pbrlib::mx_oren_nayar_compensated_diffuse_dir_albedo(max(nv, 1e-6f), roughness, color)};
}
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
