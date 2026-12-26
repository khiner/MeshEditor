#pragma once
#include "Bindless.metal"
#include "Quaternion.metal"
#include "gpu/AABB.h"
#include "gpu/MeshletRecord.h"
#include "gpu/PointGeometry.h"
#include "gpu/SplatLayers.h"

template<class T> inline T PointValue(device const uint *words, PointField f, uint i, T fallback) {
    using Packed = typename metal::conditional<metal::is_same<T, float>::value, float, packed_float3>::type;
    return f.Offset ? T(reinterpret_cast<device const Packed *>(words + f.Offset)[f.Indices ? words[f.Indices + i] : i]) : fallback;
}

// The unit axes of a splat and the standard deviation along each one.
struct SplatAxes {
    float3x3 Rotation;
    float3 Scale;
};
inline SplatAxes ReadSplatAxes(device const BindlessSet &b, SplatShape shape, uint handle) {
    return {
        QuaternionMatrix(float4(BindlessBuffer(packed_float4, b, shape.Rotations.Slot)[shape.Rotations.Offset + handle])),
        abs(float3(BindlessBuffer(packed_float3, b, shape.Scales.Slot)[shape.Scales.Offset + handle])),
    };
}
inline float SplatOpacity(device const BindlessSet &b, SlotOffset opacities, uint handle) {
    return opacities.Slot == InvalidSlot ? 1.f : saturate(BindlessBuffer(float, b, opacities.Slot)[opacities.Offset + handle]);
}

struct PointSpan {
    device const uint *Words;
    PointBasis Basis;
    CurveStencil Stencil;
    uint Owner;
    CubicHull<float3> Position;
    CubicHull<float> Radius;
    SplatAxes Splat; // Of a Gaussian

    device const PointGeometry &Shape() const { return *reinterpret_cast<device const PointGeometry *>(Words); }
    template<class T> CubicHull<T> Field(PointField f, T fallback) const {
        if (!f.Offset) return {fallback, fallback, fallback, fallback};
        return FieldHull(f.Domain, Basis, Stencil, Owner, [&](uint i) { return PointValue(Words, f, i, fallback); });
    }
    // Splats end at `extent` standard deviations.
    AABB Bounds(float extent = SplatExtent) const {
        if (Basis == PointBasis::Gaussians) {
            const float3 x = Splat.Rotation[0] * Splat.Scale.x, y = Splat.Rotation[1] * Splat.Scale.y, z = Splat.Rotation[2] * Splat.Scale.z;
            const float3 half_size = extent * sqrt(x * x + y * y + z * z);
            return {Position.A - half_size, Position.A + half_size};
        }
        const auto a = Position.A, b = Position.B, c = Position.C, d = Position.D;
        const float4 r = max(float4(Radius.A, Radius.B, Radius.C, Radius.D), 0.f);
        return {min(min(a - r.x, b - r.y), min(c - r.z, d - r.w)), max(max(a + r.x, b + r.y), max(c + r.z, d + r.w))};
    }
};

template<class F>
inline PointSpan ReadSpan(device const BindlessSet &b, SlotOffset data, SplatShape splats, uint control_id, F position) {
    PointSpan span{};
    span.Words = BindlessBuffer(uint, b, data.Slot) + data.Offset;
    device const auto &shape = span.Shape();
    span.Basis = shape.Basis;
    Strand strand{};
    if (shape.Curves) {
        span.Owner = span.Words[shape.Owners + control_id];
        strand = StrandAt(span.Words, shape, span.Owner);
    }
    const auto s = StencilOf(shape.Basis, shape.Wrap, strand, control_id);
    span.Stencil = s;
    if (!s.Valid) return span;
    span.Position = PositionHull(shape, s, position, [&](uint i) { return float3(reinterpret_cast<device const packed_float3 *>(span.Words + shape.Tangents)[i]); });
    span.Radius = span.Field(shape.Radius, DefaultPointRadius);
    if (shape.Basis == PointBasis::Gaussians) span.Splat = ReadSplatAxes(b, splats, control_id);
    return span;
}

template<class F>
inline void FitPointBounds(thread MeshletRecord &record, device const BindlessSet &b, SlotOffset data, SplatShape splats, device const uint *vertices, F position) {
    float3 lo(INFINITY), hi(-INFINITY);
    for (uint i = 0; i < record.VertexCount; ++i) {
        const auto span = ReadSpan(b, data, splats, vertices[i], position);
        if (!span.Stencil.Valid) continue;
        const auto box = span.Bounds();
        lo = min(lo, float3(box.Min));
        hi = max(hi, float3(box.Max));
    }
    if (lo.x > hi.x) lo = hi = position(vertices[0]);
    record.Center = packed_float3((lo + hi) * .5f);
    record.Radius = length(hi - lo) * .50001f;
    record.ConeAxisCutoff = 127u << 24u;
}
