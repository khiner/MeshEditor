#pragma once

inline float2 TopoProject(float3 p, float3 u, float3 v) { return float2(dot(p, u), dot(p, v)); }

inline void TopoPlaneFrame(float3 n, thread float3 &u, thread float3 &v) {
    const float3 axis = abs(n.x) < 0.6f ? float3(1.f, 0.f, 0.f) : abs(n.y) < 0.6f ? float3(0.f, 1.f, 0.f) :
                                                                                    float3(0.f, 0.f, 1.f);
    u = normalize(cross(n, axis));
    v = cross(n, u);
}
