#pragma once
#include "EditSelection.metal"
#include "MeshLightBinding.h"
#include "gpu/CornerClassMode.h"

struct LightTriangle {
    float3 P, E, F;
};
inline LightTriangle LightTriangleOf(const thread Scene &scene, DrawData draw, uint triangle) {
    float3 p[3];
    for (uint i = 0; i < 3; ++i) {
        const uint corner = TriangleCornerHandle(scene.B, draw.TriangleSlot, draw.Connectivity, triangle, i);
        p[i] = scene.GetLocalPosition(draw, scene.CornerVertex(draw, corner));
    }
    return {p[0], p[1] - p[0], p[2] - p[0]};
}
inline float TriangleArea(float3 e, float3 f) {
    const float3 a = cross(e, f);
    const float scale = max3(abs(a.x), abs(a.y), abs(a.z));
    return scale > 0 && isfinite(scale) ? .5f * scale * length(a / scale) : 0.f;
}
inline float SumWeights(float4 w) { return (w.x + w.y) + (w.z + w.w); }

// Each base-four digit selects one of four equal-area subtriangles.
// The central child reverses both axes. Use the same map for the pilot and the sampled endpoint.
// Return the mapped barycentrics and signed edge scale.
inline float3 MeshLightBary(uint code, uint depth, float2 point) {
    float3 b(point, 1);
    for (; depth; --depth, code >>= 2) {
        const uint child = code & 3u;
        b = .5f * (child == 3 ? float3(1, 1, 0) - b : b + float3(child & 1u, child >> 1u, 0));
    }
    return b;
}

// Test the canonical mask before touching connectivity or posed positions.
inline bool LightTriangleLive(const thread Scene &scene, DrawData draw, uint live, uint t) {
    const bool dense = draw.CornerClassMode == uint(CornerClassMode::Sampled);
    return (dense || MaskBit(BindlessBuffer(uint, scene.B, live), draw.Connectivity.Bases.Triangles + t)) &&
        !EditElementHidden(scene, draw, Element::Face, scene.TriangleFace(draw, t));
}

inline float LightScaleSquared(float3x3 m) {
    return (dot(m[0], m[0]) + dot(m[1], m[1]) + dot(m[2], m[2])) / 3.f;
}

template<typename Nodes>
inline MeshLightNode MeshLightCluster(Nodes children, uint n) {
    MeshLightNode parent{};
    float smallest = INFINITY, largest = 0;
    parent.Receivers = children[0].Receivers;
    // Combine the spatial moments of the emitted power. Repeatedly enclosing spheres
    // would grow the estimate with tessellation, especially where rows of a grid wrap.
    float3 moment(0);
    for (uint k = 0; k < n; ++k) {
        const auto child = children[k];
        moment += float3(child.Center) * child.Weight;
        parent.Area += child.Area;
        parent.Weight += child.Weight;
        parent.UniformCount += child.UniformCount;
        const float per_leaf = child.UniformCount ? child.Weight / float(child.UniformCount) : 0.f;
        smallest = min(smallest, per_leaf);
        largest = max(largest, per_leaf);
        if (parent.Receivers != child.Receivers) parent.Receivers = 0;
    }
    if (!(smallest > 0 && largest <= smallest * 1.001f)) parent.UniformCount = 0;
    if (parent.Weight > 0) {
        const float3 center = moment / parent.Weight;
        parent.Center = center;
        float spread = 0;
        for (uint k = 0; k < n; ++k) {
            const auto child = children[k];
            const float3 d = float3(child.Center) - center;
            spread += child.Weight * (dot(d, d) + child.Radius * child.Radius);
        }
        parent.Radius = sqrt(spread / parent.Weight);
    }
    return parent;
}
