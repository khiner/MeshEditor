#pragma once
#include "gpu/PointGeometry.h"
#include "gpu/AABB.h"
#include "gpu/MeshletRecord.h"
#include "Bindless.metal"

template<class T> inline T PointValue(device const uint *words, PointField f, uint i, T fallback) {
    using Packed = typename metal::conditional<metal::is_same<T, float>::value, float, packed_float3>::type;
    return f.Offset ? T(reinterpret_cast<device const Packed *>(words + f.Offset)[f.Indices ? words[f.Indices + i] : i]) : fallback;
}

struct PointSpan {
    device const uint *Words;
    PointBasis Basis;
    CurveStencil Stencil;
    uint Owner;
    CubicHull<float3> Position;
    CubicHull<float> Radius;

    device const PointGeometry &Shape() const { return *reinterpret_cast<device const PointGeometry *>(Words); }
    template<class T> CubicHull<T> Field(PointField f, T fallback) const {
        if (!f.Offset) return {fallback, fallback, fallback, fallback};
        return FieldHull(f.Domain, Basis, Stencil, Owner, [&](uint i) { return PointValue(Words, f, i, fallback); });
    }
    AABB Bounds() const {
        const auto a = Position.A, b = Position.B, c = Position.C, d = Position.D;
        const float4 r = max(float4(Radius.A, Radius.B, Radius.C, Radius.D), 0.f);
        return {min(min(a - r.x, b - r.y), min(c - r.z, d - r.w)), max(max(a + r.x, b + r.y), max(c + r.z, d + r.w))};
    }
};

template<class F>
inline PointSpan ReadSpan(device const BindlessSet &b, SlotOffset data, uint control_id, F position) {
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
    return span;
}

template<class F>
inline void FitPointBounds(thread MeshletRecord &record, device const BindlessSet &b, SlotOffset data, device const uint *vertices, F position) {
    float3 lo(INFINITY), hi(-INFINITY);
    for (uint i = 0; i < record.VertexCount; ++i) {
        const auto span = ReadSpan(b, data, vertices[i], position);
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
