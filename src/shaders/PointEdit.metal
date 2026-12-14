#include "PointSpan.metal"
#include "RadixSort.metal"
#include "gpu/MeshElementBlock.h"
#include "gpu/PointEdit.h"
#include "gpu/Vertex.h"

inline device uint *EditWords(device const BindlessSet &b, SlotOffset binding) {
    return BindlessBufferMutable(uint, b, binding.Slot) + binding.Offset;
}
inline bool PointPicked(device const BindlessSet &b, SlotOffset bits, uint v) {
    return bits.Slot == InvalidSlot || ((BindlessBuffer(uint, b, bits.Slot)[bits.Offset + v / 32] >> (v % 32)) & 1u);
}
inline void MarkPoint(device uint *dst, uint mask = 1u) {
    atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint *>(dst), mask, memory_order_relaxed);
}
inline uint FloatKey(float v) {
    const uint bits = as_type<uint>(v);
    if ((bits << 1) == 0) return 0x80000000u;
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 31) ? 0u : ~0u;
    return bits >> 31 ? ~bits : bits ^ 0x80000000u;
}

kernel void PointClassify(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, v);
    if (v >= j.Count) return;
    auto x = EditWords(b, j.Scratch);
    if (j.Op == PointOp::Connect) {
        x[j.Order + v] = v;
        x[j.Keys + 2 * v] = j.Weight.ValuesSlot == InvalidSlot ? 0u : FloatKey(BindlessBuffer(float, b, j.Weight.ValuesSlot)[j.Weight.Offset + v]);
        x[j.Keys + 2 * v + 1] = j.Group.ValuesSlot == InvalidSlot ? 0u : BindlessBuffer(uint, b, j.Group.ValuesSlot)[j.Group.Offset + v] ^ 0x80000000u;
        return;
    }
    auto w = EditWords(b, j.Src);
    const PointGeometry g = *reinterpret_cast<device PointGeometry *>(w);
    const bool picked = PointPicked(b, j.Mask, v);
    if (j.Op == PointOp::Radius) {
        if (v && w[g.Owners + v] == w[g.Owners + v - 1] && picked != PointPicked(b, j.Mask, v - 1)) MarkPoint(x + j.Flags);
        return;
    }
    if (j.Op == PointOp::Reverse || j.Op == PointOp::SelectStrands) {
        const uint owner = w[g.Owners + v];
        if (picked && (!v || w[g.Owners + v - 1] != owner || !PointPicked(b, j.Mask, v - 1))) MarkPoint(x + j.Prefix + owner);
        return;
    }
    bool count = picked;
    if (j.Op == PointOp::Split || (g.Basis == PointBasis::Bezier && j.Op == PointOp::Delete)) {
        const Strand s = StrandAt(w, g, w[g.Owners + v]);
        if (g.Basis == PointBasis::Bezier) count &= (v - s.First) % 3 == 0;
        if (j.Op == PointOp::Split && g.Wrap != CurveWrap::Periodic) count &= v + 1 < s.First + s.Count;
    }
    x[j.Prefix + v] = count;
    if (j.Op == PointOp::Duplicate && g.Ids) {
        const uint lo = w[g.Ids + 2 * v], hi = w[g.Ids + 2 * v + 1];
        if (!hi && lo < 2 * j.Count) MarkPoint(x + j.IdBits + lo / 32, 1u << (lo % 32));
    }
}

inline RadixSortView PointSort(device const BindlessSet &b, constant PointEdit &j, uint pass) {
    auto x = EditWords(b, j.Scratch);
    const uint blocks = (j.Count + 255) / 256;
    auto keys = x + j.Keys;
    if (j.Op == PointOp::Join) {
        auto dst = EditWords(b, j.Dst);
        keys = dst + reinterpret_cast<device PointGeometry *>(dst)->Ids;
    }
    return {keys, x + j.Order, x + j.Sort, x + j.Sort + j.Count, x + j.Sort + j.Count + 16 * blocks, j.Count, blocks, 2, pass / 32, pass % 32, bool(pass & 4u)};
}
kernel void PointSortHistogram(JOB_TABLE_ARGS(PointEdit)) {
    JOB_TILE(j);
    threadgroup atomic_uint counts[16];
    RadixHistogram(PointSort(b, j, table.Parameter), lane, tile, counts);
}
kernel void PointSortPrefix(JOB_TABLE_ARGS(PointEdit), uint sl [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    JOB_TILE(j);
    threadgroup uint sums[9];
    RadixPrefix(PointSort(b, j, table.Parameter), lane, tile, sl, sg, sums);
}
kernel void PointSortScatter(JOB_TABLE_ARGS(PointEdit), uint sl [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    JOB_TILE(j);
    threadgroup uint groups[128];
    RadixScatter(PointSort(b, j, table.Parameter), lane, tile, sl, sg, groups);
}
kernel void PointGroups(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, i);
    if (i >= j.Count) return;
    auto x = EditWords(b, j.Scratch);
    const auto key = [&](uint k) { return x[j.Keys + 2 * x[j.Order + k] + 1]; };
    const bool last = i + 1 == j.Count || key(i) != key(i + 1);
    x[j.Prefix + i] = last;
    if (last && (!i || key(i - 1) != key(i))) MarkPoint(x + j.Flags);
}

kernel void PointCounts(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, c);
    auto x = EditWords(b, j.Scratch);
    if (j.IdBits) {
        const uint count = j.Op == PointOp::Join ? j.ResultCount : 2 * j.Count;
        if (c < (count + 31) / 32) x[j.IdRanks + c] = popcount(~x[j.IdBits + c]);
        return;
    }
    if (c >= j.Curves) return;
    auto w = EditWords(b, j.Src);
    const PointGeometry g = *reinterpret_cast<device PointGeometry *>(w);
    const Strand s = StrandAt(w, g, c);
    const uint k = x[j.Prefix + s.First + s.Count] - x[j.Prefix + s.First];
    const bool periodic = g.Wrap == CurveWrap::Periodic;
    const uint step = g.Basis == PointBasis::Bezier ? 3 : 1;
    const uint repeats = j.Op == PointOp::Duplicate && k ? 2 : 1;
    uint n = s.Count;
    if (j.Op == PointOp::Split) n += k * step;
    if (j.Op == PointOp::Delete) {
        if (k == s.Spans + !periodic && step == 3) n = 0;
        else n -= step * k;
        if (n && (!ValidStrand(g, n) || (k && InteriorBasis(g.Basis) && g.Wrap == CurveWrap::Open))) MarkPoint(x + j.Flags);
    }
    x[j.Starts + c] = n * repeats;
    x[j.Strands + c] = n ? repeats : 0;
}

// Uniform and varying values have one writer even when several selected handles address the same value.
kernel void PointFields(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, i);
    auto w = EditWords(b, j.Src), dst = EditWords(b, j.Dst);
    if (i >= PointHeaderWords && i < j.PrefixWords) dst[i] = w[i];
    if (i >= j.ResultCount) return;
    const uint v = j.Blocks ? EditWords(b, j.Scratch)[j.Blocks + i / MeshElementBlockSize] * MeshElementBlockSize + i % MeshElementBlockSize : i;
    if (v >= j.Count && j.Mask.Slot != InvalidSlot) return;
    const PointGeometry g = *reinterpret_cast<device PointGeometry *>(w);
    if (j.Op == PointOp::Tangent) {
        if (PointPicked(b, j.Mask, v)) reinterpret_cast<device packed_float3 *>(dst + g.Tangents)[v] = j.Tangent;
        return;
    }
    const PointField target = reinterpret_cast<device PointGeometry *>(dst)->Radius;
    if (target.Domain == PointDomain::Constant) {
        dst[target.Offset] = as_type<uint>(j.Factor);
        return;
    }
    const uint c = g.Curves ? w[g.Owners + v] : 0;
    uint at = v;
    bool pick = PointPicked(b, j.Mask, v);
    if (target.Domain == PointDomain::Uniform) {
        if (StrandAt(w, g, c).First != v) return;
        at = c;
    } else if (target.Domain == PointDomain::Varying && g.Curves) {
        const auto s = StrandAt(w, g, c);
        at = RadiusWriter(g, s, v);
        const uint k = v - s.First;
        const bool periodic = g.Wrap == CurveWrap::Periodic;
        if (g.Basis == PointBasis::Bezier) {
            if (k % 3) return;
            if (k || periodic) pick |= PointPicked(b, j.Mask, k ? v - 1 : s.First + s.Count - 1);
            if (k + 1 < s.Count) pick |= PointPicked(b, j.Mask, v + 1);
        } else if (InteriorBasis(g.Basis) && periodic) {
            pick = PointPicked(b, j.Mask, k + 1 == s.Count ? s.First : v + 1);
        } else if (InteriorBasis(g.Basis) && g.Wrap == CurveWrap::Open) {
            if (!k || k + 1 == s.Count) return;
            if (k == 1) pick |= PointPicked(b, j.Mask, v - 1);
            if (k + 2 == s.Count) pick |= PointPicked(b, j.Mask, v + 1);
        }
    }
    if (pick) dst[target.Offset + at] = as_type<uint>(j.Factor);
    else if (j.PrefixWords) {
        const auto f = g.Radius;
        const uint source = f.Domain == PointDomain::Constant ? 0u : (f.Domain == PointDomain::Uniform ? c : at);
        dst[target.Offset + at] = as_type<uint>(PointValue(w, f, source, DefaultPointRadius));
    }
}

// A direct copy or the three blossom parameters for sampling and splitting a cubic.
struct PointRow {
    uint Source, Anchor;
    float3 Params;
    template<class T> T Eval(CubicHull<T> h) const {
        const T a = h.A + (h.B - h.A) * Params.x, b = h.B + (h.C - h.B) * Params.x, c = h.C + (h.D - h.C) * Params.x;
        const T d = a + (b - a) * Params.y, e = b + (c - b) * Params.y;
        return d + (e - d) * Params.z;
    }
};
inline PointRow Direct(uint v) { return {v, InvalidOffset, {}}; }

inline void WritePointPosition(device const BindlessSet &b, constant PointEdit &j, uint v, float3 position) {
    const uint address = j.Target + v;
    BindlessBufferMutable(Vertex, b, j.VertexSlot)[address].Position = position;
    BindlessBufferMutable(packed_uint2, b, j.Roots)[address] = packed_uint2(InvalidOffset, 0);
    BindlessBufferMutable(packed_float3, b, j.Normals)[address] = packed_float3(0.f);
}
template<class Job> struct PointOutput {
    device const BindlessSet &B;
    constant Job &J;
    device const uint *W;
    device uint *Dst;
    device uint *X;
    PointGeometry G, Out;
    uint Owner;
    Strand Curve;

    float3 Position(uint v) const { return float3(BindlessBuffer(Vertex, B, J.VertexSlot)[J.First + v].Position); }
    CurveStencil Stencil(uint anchor) const { return StencilOf(G.Basis, G.Wrap, Curve, anchor); }
    template<class F> auto Sample(PointRow row, F read) const {
        if (row.Anchor == InvalidOffset) return read(row.Source);
        return row.Eval(FieldHull(PointDomain::Vertex, G.Basis, Stencil(row.Anchor), Owner, read));
    }
    template<class T> T Field(PointRow row, PointField f, T fallback) const {
        if (!f.Offset) return fallback;
        const auto read = [&](uint i) { return PointValue(W, f, i, fallback); };
        if (row.Anchor != InvalidOffset) return row.Eval(FieldHull(f.Domain, G.Basis, Stencil(row.Anchor), Owner, read));
        if (f.Domain == PointDomain::Constant) return read(0);
        return read(f.Domain == PointDomain::Uniform ? Owner : row.Source);
    }
    void Fields(PointRow row, PointDomain d, uint at) const {
        if (Out.Radius.Offset && Out.Radius.Domain == d) Dst[Out.Radius.Offset + at] = as_type<uint>(Field(row, G.Radius, DefaultPointRadius));
        if (Out.Opacity.Offset && Out.Opacity.Domain == d) Dst[Out.Opacity.Offset + at] = as_type<uint>(Field(row, G.Opacity, 1.f));
        if (Out.Color.Offset && Out.Color.Domain == d) reinterpret_cast<device packed_float3 *>(Dst + Out.Color.Offset)[at] = Field(row, G.Color, float3(1));
        if (Out.Orientation.Offset && Out.Orientation.Domain == d) reinterpret_cast<device packed_float3 *>(Dst + Out.Orientation.Offset)[at] = Field(row, G.Orientation, float3(0));
    }
    void EndStrand(uint owner, uint end) const {
        Dst[PointHeaderWords + owner] = end;
        Fields(Direct(Owner), PointDomain::Uniform, owner);
    }
    void CopyId(uint at, uint v) const {
        reinterpret_cast<device packed_uint2 *>(Dst + Out.Ids)[at] = reinterpret_cast<device const packed_uint2 *>(W + G.Ids)[v];
    }
    uint Material(uint v) const { return J.Materials.Slot == InvalidSlot ? 0u : BindlessBuffer(uint, B, J.Materials.Slot)[J.Materials.Offset + v]; }
    float4 Color(PointRow row) const {
        return Sample(row, [&](uint v) { return float4(BindlessBuffer(packed_float4, B, J.Colors.Slot)[J.Colors.Offset + v]); });
    }
    void Emit(uint at, PointRow row, uint owner = 0, bool copy = false, bool flip = false) const {
        const uint v = row.Source;
        const bool sweep = J.Op == PointOp::Sweep;
        const auto position = [&](uint k) { return Position(k); };
        const float3 p = row.Anchor == InvalidOffset ? Position(v) : row.Eval(ReadSpan(B, J.Src, row.Anchor, position).Position);
        if (sweep) {
            reinterpret_cast<device packed_float3 *>(X + J.Centers)[at] = p;
        } else {
            WritePointPosition(B, J, at, p);
            BindlessBufferMutable(uint, B, J.Outgoing)[J.Target + at] = InvalidOffset;
            if (Out.Curves) Dst[Out.Owners + at] = owner;
            Fields(row, PointDomain::Vertex, at);
            if (!Out.Curves && Out.Basis == PointBasis::Points) Fields(row, PointDomain::Varying, at);
            if (Out.Tangents) {
                const float3 t = reinterpret_cast<device const packed_float3 *>(W + G.Tangents)[v];
                reinterpret_cast<device packed_float3 *>(Dst + Out.Tangents)[at] = flip ? -t : t;
            }
            if (Out.Ids && !copy) CopyId(at, v);
            if (J.OutMaterials.Slot != InvalidSlot) EditWords(B, J.OutMaterials)[at] = Material(v);
            if (J.OutColors.Slot != InvalidSlot) BindlessBufferMutable(packed_float4, B, J.OutColors.Slot)[J.OutColors.Offset + at] = Color(row);
            const bool picked = J.Op == PointOp::Duplicate ? copy : PointPicked(B, J.Mask, v);
            if (J.Selection != InvalidSlot && picked) WriteMaskBit(BindlessBufferMutable(uint, B, J.Selection), J.Target + at, true);
            if (J.Copies.ValuesSlot != InvalidSlot && picked) WriteNamedAttribute(B, J.Copies, AttributeType::Bool, at, uint4(1));
            if (J.Hidden != InvalidSlot && MaskBit(BindlessBuffer(uint, B, J.Hidden), J.First + v)) WriteMaskBit(BindlessBufferMutable(uint, B, J.Hidden), J.Target + at, true);
        }
        const auto attrs = reinterpret_cast<device const TopologyAttribute *>(X + J.Attributes);
        for (uint k = 0; k < J.AttributeCount; ++k) {
            const TopologyAttribute a = attrs[k];
            const auto read = [&](uint i) { return ReadNamedAttribute(B, a.Source, a.Type, i); };
            const uint4 val = a.Type == AttributeType::Bool || a.Type == AttributeType::Int ? read(v) :
                                                                                              as_type<uint4>(Sample(row, [&](uint i) { return as_type<float4>(read(i)); }));
            const uint n = sweep ? J.Sides : 1u;
            for (uint i = 0; i < n; ++i) WriteNamedAttribute(B, a.Destination, a.Type, at * n + i, val);
        }
    }
    uint SampleStart(uint c, Strand s) const {
        const uint endpoints = G.Wrap == CurveWrap::Periodic ? 0u : c;
        return (s.Boundary - endpoints) * J.Resolution + endpoints;
    }
    PointRow SampleAt(uint at) const {
        const uint k = at - SampleStart(Owner, Curve), span = min(k / J.Resolution, Curve.Spans - 1);
        const float t = float(k - span * J.Resolution) / float(J.Resolution);
        const bool shift = InteriorBasis(G.Basis) && G.Wrap != CurveWrap::Pinned;
        const uint anchor = Curve.First + (span * (G.Basis == PointBasis::Bezier ? 3 : 1) + uint(shift)) % Curve.Count;
        const auto h = Stencil(anchor);
        return {t < .5f ? anchor : G.Basis == PointBasis::Bezier ? h.D :
                                                                   h.C,
                anchor, float3(t)};
    }
};

inline PointOutput<PointEdit> OutputFor(device const BindlessSet &b, constant PointEdit &j, uint i) {
    auto w = EditWords(b, j.Src);
    const PointGeometry g = *reinterpret_cast<device PointGeometry *>(w);
    auto dst = j.Op == PointOp::Sweep ? nullptr : EditWords(b, j.Dst);
    PointGeometry out{};
    if (dst) out = *reinterpret_cast<device const PointGeometry *>(dst);
    PointOutput<PointEdit> p{b, j, w, dst, EditWords(b, j.Scratch), g, out, 0, {}};
    if (g.Curves) {
        if (j.Op == PointOp::Sample || j.Op == PointOp::Sweep) {
            p.Owner = PartitionPoint(g.Curves, [&](uint c) { return p.SampleStart(c, StrandAt(w, g, c)) <= i; }) - 1;
        } else p.Owner = w[g.Owners + i];
        p.Curve = StrandAt(w, g, p.Owner);
    }
    return p;
}

kernel void PointEmit(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, i);
    const bool sample = j.Op == PointOp::Sample || j.Op == PointOp::Sweep;
    if (i >= (sample ? j.ResultCount : max(j.Count, 1u))) return;
    const auto p = OutputFor(b, j, i);
    const auto x = p.X;
    const auto g = p.G;
    if (i == 0 && p.Dst) {
        p.Fields(Direct(0), PointDomain::Constant, 0);
        if (g.Basis == PointBasis::Points && j.Op != PointOp::Connect) p.Fields(Direct(0), PointDomain::Uniform, 0);
    }
    if (!j.Count) return;
    if (sample) {
        p.Emit(i, p.SampleAt(i));
        return;
    }
    if (j.Op == PointOp::Connect) {
        const uint c = j.Group.ValuesSlot != InvalidSlot ? x[j.Prefix + i] : 0;
        const bool end = i + 1 == j.Count || (j.Group.ValuesSlot != InvalidSlot && x[j.Prefix + i + 1] != c);
        if (end) p.EndStrand(c, i + 1);
        p.Emit(i, Direct(j.Order ? x[j.Order + i] : i), c);
        return;
    }
    const bool erase = j.Op == PointOp::Delete;
    if (g.Basis == PointBasis::Points) {
        const uint rank = x[j.Prefix + i];
        const bool picked = x[j.Prefix + i + 1] != rank;
        if (!erase || !picked) p.Emit(erase ? i - rank : i, Direct(i));
        if (!erase && picked) p.Emit(g.Controls + rank, Direct(i), 0, true);
        return;
    }
    const auto c = p.Owner;
    const auto s = p.Curve;
    const uint k = i - s.First, n = s.Count;
    const bool cyclic = g.Wrap == CurveWrap::Periodic, bezier = g.Basis == PointBasis::Bezier;
    const uint boundaries = s.Spans + !cyclic;
    if (j.Op == PointOp::Reverse) {
        const bool flip = j.Mask.Slot == InvalidSlot || x[j.Prefix + c] != 0;
        if (!k) p.EndStrand(c, s.First + n);
        // Periodic splines start at control one. Reflect each domain about its own seam.
        const auto source = [&](uint count, uint shift) {
            if (!flip) return k;
            return cyclic ? (2 * count - k - shift) % count : count - 1 - k;
        };
        p.Emit(i, Direct(s.First + source(n, 0)), c, false, flip);
        if (k < boundaries) {
            const auto src = source(boundaries, InteriorBasis(g.Basis) ? 2 : 0);
            p.Fields(Direct(s.Boundary + src), PointDomain::Varying, s.Boundary + k);
        }
        return;
    }
    const uint first = x[j.Starts + c], owner = x[j.Strands + c], boundary = BoundaryCount(g, first, owner);
    const uint copies = x[j.Strands + c + 1] - owner;
    if (!copies) return;
    if (j.Op == PointOp::Duplicate) {
        for (uint r = 0; r < copies; ++r) {
            if (!k) p.EndStrand(owner + r, first + n * (r + 1));
            p.Emit(first + r * n + k, Direct(i), owner + r, r != 0);
            if (k < boundaries) p.Fields(Direct(s.Boundary + k), PointDomain::Varying, boundary + r * boundaries + k);
        }
        return;
    }
    const uint total = x[j.Starts + c + 1] - first;
    if (!k) p.EndStrand(owner, first + total);
    if (bezier && k % 3) return;
    const uint rank = x[j.Prefix + i] - x[j.Prefix + s.First];
    if (erase && x[j.Prefix + i + 1] != x[j.Prefix + i]) return;
    const uint step = bezier ? 3 : 1;
    const uint at = first + k + (erase ? 0u - rank : rank) * step;
    const uint l = k / step;
    if (erase) {
        p.Emit(at, Direct(i), owner);
        if (bezier) {
            if (at != first || cyclic) p.Emit(at == first ? first + total - 1 : at - 1, Direct(k ? i - 1 : s.First + n - 1), owner);
            if (at + 1 < first + total) p.Emit(at + 1, Direct(i + 1), owner);
        }
        if (InteriorBasis(g.Basis) && g.Wrap != CurveWrap::Pinned) {
            if (g.Wrap == CurveWrap::Open && (k == 0 || k + 1 >= n)) return;
            const uint u = at - first;
            p.Fields(Direct(s.Boundary + (k ? k - 1 : n - 1)), PointDomain::Varying, boundary + (u ? u - 1 : total - 1));
        } else p.Fields(Direct(s.Boundary + l), PointDomain::Varying, boundary + l - rank);
        return;
    }
    p.Emit(at, Direct(i), owner);
    const uint out = boundary + l + rank;
    p.Fields(Direct(s.Boundary + l), PointDomain::Varying, out);
    if (l >= s.Spans) return;
    const auto h = p.Stencil(i);
    if (x[j.Prefix + i + 1] != x[j.Prefix + i]) {
        const float t = j.Factor;
        p.Emit(at + step, {i, i, float3(t)}, owner);
        p.Fields({h.Left, i, float3(t)}, PointDomain::Varying, out + 1);
        if (bezier) {
            p.Emit(at + 1, {h.B, i, float3(0, 0, t)}, owner);
            p.Emit(at + 2, {h.B, i, float3(0, t, t)}, owner);
            p.Emit(at + 4, {h.C, i, float3(t, t, 1)}, owner);
            p.Emit(at + 5, {h.C, i, float3(t, 1, 1)}, owner);
        }
    } else if (bezier) {
        p.Emit(at + 1, Direct(h.B), owner);
        p.Emit(at + 2, Direct(h.C), owner);
    }
}

kernel void PointDuplicateIds(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, i);
    if (i >= (j.Op == PointOp::Join ? j.ResultCount : 2 * j.Count)) return;
    auto x = EditWords(b, j.Scratch);
    const uint bits = x[j.IdBits + i / 32], bit = 1u << (i % 32);
    if (bits & bit) return;
    const uint rank = x[j.IdRanks + i / 32] + popcount(~bits & (bit - 1));
    if (rank >= (j.Op == PointOp::Join ? x[j.Prefix + j.ResultCount] : j.ResultCount - j.Count)) return;
    const uint at = j.Op == PointOp::Join ? x[j.Order + rank] : j.Count + rank;
    auto dst = EditWords(b, j.Dst);
    auto ids = dst + reinterpret_cast<device PointGeometry *>(dst)->Ids;
    ids[2 * at] = i;
    ids[2 * at + 1] = 0;
}

inline float3 SweepAxis(device const packed_float3 *centers, uint at, uint first, uint end, bool periodic) {
    const float3 d = float3(centers[at + 1 < end ? at + 1 : periodic ? first :
                                                                       at]) -
        float3(centers[at > first ? at - 1 : periodic ? end - 1 :
                                                        at]);
    return dot(d, d) > 0.f ? normalize(d) : float3(0, 1, 0);
}
inline float3 SweepNormal(float3 axis, float3 x) {
    if (dot(x, x) < 1.e-8f) x = cross(axis, abs(axis.y) < .9f ? float3(0, 1, 0) : float3(1, 0, 0));
    return normalize(x);
}
// Tube frames depend on the previous ring. The independent rings and all ribbon frames run in parallel.
kernel void PointFrames(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, c);
    if (c >= j.Curves) return;
    auto p = OutputFor(b, j, 0);
    const auto s = StrandAt(p.W, p.G, c);
    const bool cyclic = p.G.Wrap == CurveWrap::Periodic;
    const uint first = p.SampleStart(c, s), end = first + s.Spans * j.Resolution + !cyclic;
    auto center = reinterpret_cast<device const packed_float3 *>(p.X + j.Centers);
    auto frame = reinterpret_cast<device packed_float3 *>(p.X + j.Frames);
    float3 x = 0;
    for (uint i = first; i < end; ++i) {
        const auto axis = SweepAxis(center, i, first, end, cyclic);
        x = SweepNormal(axis, x - axis * dot(axis, x));
        frame[i] = x;
    }
}
kernel void PointSweep(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, v);
    if (v >= j.ResultCount * j.Sides) return;
    const uint at = v / j.Sides, k = v % j.Sides;
    const auto p = OutputFor(b, j, at);
    const bool cyclic = p.G.Wrap == CurveWrap::Periodic, ribbon = j.Sides == 2;
    const uint first = p.SampleStart(p.Owner, p.Curve), end = first + p.Curve.Spans * j.Resolution + !cyclic;
    auto center = reinterpret_cast<device const packed_float3 *>(p.X + j.Centers);
    const auto axis = SweepAxis(center, at, first, end, cyclic);
    const auto row = p.SampleAt(at);
    const auto x = ribbon ? SweepNormal(axis, cross(axis, p.Field(row, p.G.Orientation, float3(0)))) : float3(reinterpret_cast<device packed_float3 *>(p.X + j.Frames)[at]);
    const float r = max(0.f, p.Field(row, p.G.Radius, DefaultPointRadius));
    const float angle = 2 * M_PI_F * k / j.Sides;
    WritePointPosition(b, j, v, float3(center[at]) + r * (x * cos(angle) + cross(axis, x) * sin(angle)));
    if ((!cyclic && at + 1 == end) || (ribbon && k)) return;
    const uint f = (at - (cyclic ? 0 : p.Owner)) * (ribbon ? 1 : j.Sides) + k;
    const uint next = at + 1 == end ? first : at + 1, l = (k + 1) % j.Sides;
    const uint4 corners = uint4(v, at * j.Sides + l, next * j.Sides + l, next * j.Sides + k);
    BindlessBufferMutable(packed_uint2, b, j.Faces.Slot)[j.Faces.Offset + f] = packed_uint2(4 * f, 4 * f + 4);
    EditWords(b, j.OutMaterials)[f] = p.Material(row.Source);
    for (uint a = 0; a < 4; a++) {
        EditWords(b, j.Corners)[4 * f + a] = corners[a];
        if (j.OutColors.Slot != InvalidSlot) {
            const auto sample = p.SampleAt(corners[a] / j.Sides);
            const auto color = p.G.Color.Offset || p.G.Opacity.Offset ? float4(p.Field(sample, p.G.Color, float3(1)), p.Field(sample, p.G.Opacity, 1.f)) : p.Color(sample);
            BindlessBufferMutable(packed_float4, b, j.OutColors.Slot)[j.OutColors.Offset + 4 * f + a] = color;
        }
    }
}

kernel void PointJoin(JOB_TABLE_ARGS(PointPart)) {
    JOB_THREAD(j, i);
    if (i >= j.Count) return;
    const auto src = EditWords(b, j.Src), dst = EditWords(b, j.Dst);
    const PointGeometry g = *reinterpret_cast<device PointGeometry *>(src), out = *reinterpret_cast<device PointGeometry *>(dst);
    const uint v = i % g.Controls, k = i / g.Controls, at = j.First + i;
    const uint c = g.Curves ? src[g.Owners + v] : 0, owner = j.Curve + k * g.Curves + c;
    const auto s = g.Curves ? StrandAt(src, g, c) : Strand{};
    const PointOutput<PointPart> p{b, j, src, dst, EditWords(b, j.Scratch), g, out, c, s};
    p.Fields(Direct(v), PointDomain::Vertex, at);
    if (g.Curves) {
        dst[out.Owners + at] = owner;
        if (v == s.First) p.EndStrand(owner, at + s.Count);
        const uint k = v - s.First;
        if (k < s.Spans + uint(g.Wrap != CurveWrap::Periodic)) p.Fields(Direct(s.Boundary + k), PointDomain::Varying, BoundaryCount(out, at - k, owner) + k);
    }
    if (g.Tangents)
        for (uint l = 0; l < 3; ++l) dst[out.Tangents + 3 * at + l] = src[g.Tangents + 3 * v + l];
    if (out.Ids) {
        auto x = EditWords(b, j.Scratch);
        x[j.Missing + at] = 1;
        if (g.Ids && !k) {
            x[j.Order + v] = at;
            p.CopyId(at, v);
        }
    }
}
kernel void PointIdentify(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, i);
    if (i >= j.Count) return;
    auto x = EditWords(b, j.Scratch), dst = EditWords(b, j.Dst);
    auto ids = dst + reinterpret_cast<device PointGeometry *>(dst)->Ids;
    const auto at = x[j.Order + i], lo = ids[2 * at], hi = ids[2 * at + 1];
    if (i) {
        const auto prev = x[j.Order + i - 1];
        if (lo == ids[2 * prev] && hi == ids[2 * prev + 1]) return;
    }
    x[j.Prefix + at] = 0;
    if (!hi && lo < j.ResultCount) MarkPoint(x + j.IdBits + lo / 32, 1u << (lo % 32));
}
kernel void PointMissingIds(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, i);
    if (i >= j.ResultCount) return;
    auto x = EditWords(b, j.Scratch);
    if (x[j.Prefix + i] != x[j.Prefix + i + 1]) x[j.Order + x[j.Prefix + i]] = i;
}

kernel void PointIdSelection(JOB_TABLE_ARGS(PointIdMask)) {
    JOB_THREAD(j, v);
    if (v >= j.Controls) return;
    auto w = EditWords(b, j.Data);
    auto ids = w + reinterpret_cast<device PointGeometry *>(w)->Ids;
    const uint lo = ids[v * 2], hi = ids[v * 2 + 1];
    auto keys = EditWords(b, j.Keys);
    const uint first = PartitionPoint(j.Count, [&](uint i) {
        const int h = int(keys[2 * i + 1]);
        return h < int(hi) || (h == int(hi) && keys[2 * i] < lo);
    });
    if (first == j.Count || keys[first * 2] != lo || keys[first * 2 + 1] != hi) return;
    auto x = BindlessBufferMutable(uint, b, j.Keys.Slot);
    const uint bit = 1u << (first % 32);
    if (atomic_fetch_or_explicit(AtomicWord(x + j.Seen + first / 32), bit, memory_order_relaxed) & bit) MarkPoint(x + j.Fault);
    WriteMaskBit(EditWords(b, j.Bits), v, true);
}

kernel void PointSelectStrands(JOB_TABLE_ARGS(PointEdit)) {
    JOB_THREAD(j, v);
    if (v >= j.Count) return;
    auto w = EditWords(b, j.Src);
    const auto owner = w[reinterpret_cast<device const PointGeometry *>(w)->Owners + v];
    const bool selected = EditWords(b, j.Scratch)[j.Prefix + owner] && !MaskBit(BindlessBuffer(uint, b, j.Hidden), j.First + v);
    WriteMaskBit(EditWords(b, j.Mask), v, selected);
}
