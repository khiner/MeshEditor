#pragma once
#include "RayEnvironmentSampling.h"
#include "punctual.metal"

// Preserve handedness while removing scale and shear from angular coordinates.
inline float3x3 LightFrame(float3x3 m) {
    const float3 z = safeNormalize(m[2], float3(0, 0, 1));
    const float3 y = safeNormalize(cross(z, m[0]), float3(0, 1, 0));
    return float3x3(cross(y, z), determinant(m) < 0 ? -y : y, z);
}

inline float3x3 DomeFrame(float3x3 m, uint pole) {
    const auto f = LightFrame(m);
    return pole == 2 ? float3x3(-f[1], f[2], -f[0]) : float3x3(f[2], f[1], -f[0]);
}

// Locate a bracketing pair without resampling the irregular LM-63 grid.
inline uint ProfileInterval(device const float *axis, uint count, float angle, thread float &t) {
    uint i = RayCdfBin(axis, count, angle);
    if (i + 1 == count) {
        t = 0;
        return i;
    }
    t = saturate((angle - axis[i]) / (axis[i + 1] - axis[i]));
    return i;
}

inline float ProfileValue(device const float *table, float3 d, float scale, float3 up) {
    const uint type = uint(table[0]), nv = uint(table[1]), nh = uint(table[2]), tilt = uint(table[3]), nt = uint(table[4]);
    device const float *v = table + 5, *h = v + nv, *values = h + nh;
    float polar = acos(clamp(-d.z, -1.f, 1.f));
    if (scale != 0) {
        polar = scale > 0 ? polar / scale : M_PI_F + (polar - M_PI_F) / -scale;
        if (polar < 0 || polar > M_PI_F) return 0;
        d = float3(d.xy * (sin(polar) / max(length(d.xy), 1.e-10f)), -cos(polar));
    }
    float a, b;
    if (type == 1) {
        a = (180.f / M_PI_F) * (polar);
        b = (180.f / M_PI_F) * (atan2(d.y, d.x));
        if (b < 0) b += 360;
        if (nh == 1) b = h[0];
        else if (h[0] == 90 && h[nh - 1] == 270) b = 180 - abs(abs(b - 90) - 180) + 90;
        else if (h[nh - 1] <= 180) {
            b = min(b, 360 - b);
            if (h[nh - 1] == 90) b = min(b, 180 - b);
        }
    } else {
        // Type B planes rotate around a horizontal axis. Type A uses vertical planes.
        a = (180.f / M_PI_F) * (type == 2 ? atan2(d.y, -d.z) : asin(clamp(d.y, -1.f, 1.f)));
        b = (180.f / M_PI_F) * (type == 2 ? asin(clamp(d.x, -1.f, 1.f)) : atan2(d.x, -d.z));
        if (v[0] == 0) a = abs(a);
        if (h[0] == 0) b = abs(b);
    }
    if (a < v[0] || a > v[nv - 1] || b < h[0] || b > h[nh - 1]) return 0;
    float x, y;
    const uint i = ProfileInterval(v, nv, a, x), j = ProfileInterval(h, nh, b, y);
    const uint k = min(i + 1, nv - 1), l = min(j + 1, nh - 1);
    float value = mix(mix(values[j * nv + i], values[j * nv + k], x), mix(values[l * nv + i], values[l * nv + k], x), y);
    if (nt) {
        device const float *angles = values + nv * nh;
        const float cosine = tilt == 1 ? up.z : tilt == 2 ? up.y :
                                                            up.x;
        const float angle = (180.f / M_PI_F) * (acos(clamp(cosine, -1.f, 1.f)));
        const uint at = ProfileInterval(angles, nt, angle, x);
        value *= mix(angles[nt + at], angles[nt + min(at + 1, nt - 1)], x);
    }
    return value;
}

inline float3 AngularEmission(const thread Scene &scene, device const LightSource &s, float3x3 m, float3 axis, float3 outgoing, bool profiles = true) {
    const float d = clamp(dot(axis, outgoing), -1.f, 1.f);
    float3 factor(1);
    if (s.Cone == 1u) {
        if (d <= s.OuterConeCos) return float3(0);
        if (d < s.InnerConeCos) {
            const float attenuation = (d - s.OuterConeCos) / (s.InnerConeCos - s.OuterConeCos);
            factor *= attenuation * attenuation;
        }
    }
    if (s.Cone == 2u) {
        if (d < s.OuterConeCos) return float3(0);
        if (s.Softness > 0 && s.ConeAngle > 0)
            factor *= 1 - smoothstep(s.ConeAngle * (1 - saturate(s.Softness)), s.ConeAngle, acos(d));
    }
    if (s.Focus > 0) factor *= mix(float3(s.FocusTint), float3(1), pow(abs(d), s.Focus));
    if (profiles && s.Profile != InvalidSlot) {
        const float3x3 local = transpose(LightFrame(float3x3(m[0], m[1], -axis)));
        factor *= s.ProfileGain * ProfileValue(BindlessBuffer(float, scene.B, s.Profile), local * outgoing, s.AngleScale, local * float3(0, 1, 0));
    }
    return factor;
}

// Return the light from the domes along a direction, or from those that light a receiver.
inline float3 DomeBackground(const thread Scene &scene, float3 direction, float blur = 0, uint receiver = InvalidOffset, bool specular = false, bool primary = false) {
    float3 color(0);
    constant auto &view = scene.View;
    for (uint i = view.DomeStart; i < view.LightCount; ++i) {
        const auto light = LightAt(scene.B, view, i);
        if (primary && (scene.InstanceStates(view.InstanceStateSlot)[light.Instance.Transform] & InstancePrimaryHidden)) continue;
        if (receiver != InvalidOffset && !scene.Includes(light.Instance.Receivers, receiver)) continue;
        device const LightSource &s = light.Source;
        const auto world = scene.Model(light.Instance.Transform);
        const auto m = world.Linear.Unpack();
        const auto frame = DomeFrame(m, s.Pole);
        const float3 tex = s.Texture == InvalidSlot ? float3(1) : scene.SampleCubeLod(s.Texture, transpose(frame) * direction, blur * 8).rgb;
        const auto emission = AngularEmission(scene, s, m, getLightEmissionDirection(world), -direction);
        color += tex * float3(s.Color) * s.Intensity * (specular ? s.Specular : 1.f) * emission;
    }
    return color;
}
