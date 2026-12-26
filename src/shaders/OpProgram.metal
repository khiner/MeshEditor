#pragma once
#include "gpu/OpPoint.h"
#include "TRSUtils.metal"

// Build the frame only for programs that read it. Use the same fallback axis as surface shading.
inline float3 OpTangent(const thread OpPoint &p, bool world, bool bitangent) {
    float3 n = world ? TransformNormal(*p.World, p.Normal) : p.Normal;
    n = normalize(n);
    float3 t = world ? p.World->Linear.Unpack() * p.Tangent.xyz : p.Tangent.xyz;
    t -= n * dot(n, t);
    float sign = p.Tangent.w < 0 ? -1.f : 1.f;
    if (world && determinant(p.World->Linear.Unpack()) < 0) sign = -sign;
    if (dot(t, t) < 1e-12f) {
        t = cross(abs(n.y) < .999f ? float3(0, 1, 0) : float3(1, 0, 0), n);
        sign = 1;
    }
    t = normalize(t);
    return bitangent ? sign * cross(n, t) : t;
}

inline float OpLoad(float, device const uint *words, uint index) { return as_type<float>(words[index]); }
template<int N> inline vec<float, N> OpLoad(vec<float, N>, device const uint *words, uint index) {
    vec<float, N> value;
    for (int c = 0; c < N; ++c) value[c] = as_type<float>(words[index * N + c]);
    return value;
}
inline int OpLoad(int, device const uint *words, uint index) { return as_type<int>(words[index]); }
inline bool OpLoad(bool, device const uint *words, uint index) { return (words[index / 32u] >> (index % 32u)) & 1u; }

// Return fallback for missing attributes and zero for InvalidOffset on an existing attribute.
template<typename T> inline T OpElementAttribute(const thread OpPoint &p, uint slot, uint element, T fallback) {
    const OpAttributeRef a = p.Attributes[slot];
    if (a.Values.ValuesSlot == InvalidSlot) return fallback;
    return element == InvalidOffset ? T(0) : OpLoad(fallback, reinterpret_cast<device const uint *>(p.Buffers[a.Values.ValuesSlot]), a.Values.Offset + element);
}
// Read the element, first corner, corresponding vertex or corner face, with InvalidOffset for wire faces.
inline uint OpFirstElement(const thread OpPoint &p, OpElement element) {
    if (element == OpElement::Placement) return uint(p.Index);
    if (element == OpElement::Constant) return 0u;
    if (element == OpElement::Face) return p.Face;
    return element == OpElement::Vertex || element == OpElement::Vertices ? p.Vertex : p.Elements[0];
}

// Interpolate corner and vertex values for weighted points and use a single element otherwise.
template<typename T> inline T OpAttribute(const thread OpPoint &p, uint slot, T fallback) {
    const OpAttributeRef a = p.Attributes[slot];
    if (a.Values.ValuesSlot == InvalidSlot) return fallback;
    if (a.Element != OpElement::Corners && a.Element != OpElement::Vertices) return OpElementAttribute(p, slot, OpFirstElement(p, a.Element), fallback);
    device const uint *words = reinterpret_cast<device const uint *>(p.Buffers[a.Values.ValuesSlot]);
    const thread uint *elements = a.Element == OpElement::Vertices ? p.Vertices : p.Elements;
    T value = p.Weights[0] * OpLoad(fallback, words, a.Values.Offset + elements[0]);
    for (uint e = 1u; e < 3u; ++e) value += p.Weights[e] * OpLoad(fallback, words, a.Values.Offset + elements[e]);
    return value;
}
// An integer or boolean reads one element, the first corner's at a weighted point.
inline int OpAttribute(const thread OpPoint &p, uint slot, int fallback) { return OpElementAttribute(p, slot, OpFirstElement(p, p.Attributes[slot].Element), fallback); }
inline bool OpAttribute(const thread OpPoint &p, uint slot, bool fallback) { return OpElementAttribute(p, slot, OpFirstElement(p, p.Attributes[slot].Element), fallback); }
// The named attribute at a texel's corner of the largest weight, its vertex or its face.
template<typename T> inline T OpLargestAttribute(const thread OpPoint &p, uint slot, T fallback) {
    const OpElement element = p.Attributes[slot].Element;
    const uint corner = p.Weights[1] > p.Weights[0] ? (p.Weights[2] > p.Weights[1] ? 2u : 1u) : (p.Weights[2] > p.Weights[0] ? 2u : 0u);
    return OpElementAttribute(p, slot, element == OpElement::Face ? p.Face : element == OpElement::Vertices ? p.Vertices[corner] : p.Elements[corner], fallback);
}

// The baked layout's own coordinates are exact at the texel center.
inline float2 OpTexelAttribute(const thread OpPoint &p, uint slot, float2 fallback) {
    const NamedAttributeRef a = p.Attributes[slot].Values;
    if (a.ValuesSlot != InvalidSlot && a.ValuesSlot == p.Baked.ValuesSlot && a.Offset == p.Baked.Offset) return p.Texcoord;
    return OpAttribute(p, slot, fallback);
}
// Differentiate an interpolated attribute and use zero for one constant across the triangle.
inline float2 OpAttributeDerivative(const thread OpPoint &p, uint slot, const thread float *weights) {
    const OpAttributeRef a = p.Attributes[slot];
    if (a.Values.ValuesSlot == InvalidSlot || (a.Element != OpElement::Corners && a.Element != OpElement::Vertices)) return float2(0.0f);
    device const uint *words = reinterpret_cast<device const uint *>(p.Buffers[a.Values.ValuesSlot]);
    const thread uint *elements = a.Element == OpElement::Vertices ? p.Vertices : p.Elements;
    float2 value = float2(0.0f);
    for (uint e = 0u; e < 3u; ++e) value += weights[e] * OpLoad(float2(0.0f), words, a.Values.Offset + elements[e]);
    return value;
}

// A named grid's value at a voxel. Scalar grids fill every component.
inline float3 OpVoxelAttribute(const thread OpPoint &p, uint slot, float3 fallback) { return p.GridMask >> slot & 1u ? as_type<float3>(p.Grids[slot].xyz) : fallback; }
inline float2 OpVoxelAttribute(const thread OpPoint &p, uint slot, float2 fallback) { return p.GridMask >> slot & 1u ? as_type<float2>(p.Grids[slot].xy) : fallback; }
inline float4 OpVoxelAttribute(const thread OpPoint &p, uint slot, float4 fallback) { return p.GridMask >> slot & 1u ? float4(as_type<float3>(p.Grids[slot].xyz), 1.f) : fallback; }
inline float OpVoxelAttribute(const thread OpPoint &p, uint slot, float fallback) { return p.GridMask >> slot & 1u ? as_type<float>(p.Grids[slot].x) : fallback; }
inline int OpVoxelAttribute(const thread OpPoint &p, uint slot, int fallback) { return p.GridMask >> slot & 1u ? int(p.Grids[slot].w) : fallback; }
inline bool OpVoxelAttribute(const thread OpPoint &p, uint slot, bool fallback) { return p.GridMask >> slot & 1u ? p.Grids[slot].w != 0u : fallback; }
