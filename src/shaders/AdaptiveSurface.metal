#include "VertexTransform.metal"
#include "gpu/MeshletRecord.h"
#include "gpu/PolygonTriangulation.h"
#include "gpu/SurfacePatch.h"

template<uint Width> inline float4 EvaluateControl(device const BindlessSet &b, constant SurfaceControlJob &pc, uint index) {
    const auto rows = BindlessBuffer(uint, b, pc.Table) + (pc.RowBase == InvalidOffset ? 0u : pc.RowBase);
    const auto weights = BindlessBuffer(SurfaceWeight, b, pc.Table);
    const uint width = Width ? Width : pc.Components;
    const auto source = BindlessBuffer(float, b, pc.Source) + pc.SourceBase * width;
    float4 origin = 0.f, sum = 0.f;
    const uint base = (pc.Gather ? (pc.RowBase == InvalidOffset ? index : rows[index]) : weights[rows[index]].Vertex) * width;
    for (uint c = 0; c < width; ++c) origin[c] = source[base + c];
    if (pc.Gather) return origin;
    for (uint i = rows[index]; i < rows[index + 1]; ++i) {
        const auto term = weights[i];
        for (uint c = 0; c < width; ++c)
            sum[c] += (source[term.Vertex * width + c] - origin[c]) * term.Weight;
    }
    return origin + sum;
}

template<typename Compare, typename Storage, typename T>
inline void StoreControl(device const BindlessSet &b, uint dirty, uint index, device Storage &value, T next) {
    if (dirty != InvalidSlot) {
        const bool changed = any(as_type<Compare>(T(value)) != as_type<Compare>(next));
        BindlessBufferMutable(uchar, b, dirty)[index] = changed;
        if (!changed) return;
    }
    value = Storage(next);
}

kernel void SurfaceFieldControls(JOB_TABLE_ARGS(SurfaceControlJob)) {
    JOB_THREAD(pc, index);
    if (index >= pc.Count) return;
    const uint i = pc.ControlBase + index;
    StoreControl<uint4>(b, pc.Dirty, i, BindlessBufferMutable(float4, b, pc.Controls)[i], EvaluateControl<0>(b, pc, index));
}

kernel void SurfaceControls(JOB_TABLE_ARGS(SurfaceControlJob)) {
    JOB_THREAD(pc, index);
    if (index >= pc.Count) return;
    const uint i = pc.ControlBase + index;
    StoreControl<uint3>(b, pc.Dirty, i, BindlessBufferMutable(packed_float3, b, pc.Controls)[i], EvaluateControl<3>(b, pc, index).xyz);
}

// Refine one isolated fan per SIMD group. A sector owns the positive quadrant.
// The adjacent sectors supply the two negative axes. No child connectivity or
// repeated stencil rows are needed, regardless of the number of requested rings.
template<typename T, typename Read>
inline T FanValue(device const SurfaceSector *sectors, Read read, uint s, int x, int y) {
    if (x < 0) {
        const uint adjacent = sectors[s].Prev;
        if (adjacent != InvalidOffset) return read(adjacent, y, 1);
        return 2.f * read(s, 0, y) - read(s, 1, y);
    }
    if (y < 0) {
        const uint adjacent = sectors[s].Next;
        if (adjacent != InvalidOffset) return read(adjacent, 1, x);
        return 2.f * read(s, x, 0) - read(s, x, 1);
    }
    return read(s, x, y);
}

template<typename T, typename Storage, bool Geometry>
inline void RefineFan(device const BindlessSet &b, constant SurfaceFanJob &pc, uint i, uint lane) {
    const bool probe = pc.Runs == InvalidOffset;
    const auto fan = BindlessBuffer(SurfaceFan, b, pc.Table)[pc.Fans + i];
    uint demand = SurfaceDomain::Isolation - fan.Depth;
    const auto run = probe ? SurfaceFanRun{32 * (fan.First - pc.FirstSector), demand} :
                               BindlessBuffer(SurfaceFanRun, b, pc.Table)[pc.Runs + i];
    const auto sectors = BindlessBuffer(SurfaceSector, b, pc.Table) + pc.Sectors + fan.First;
    auto values = BindlessBufferMutable(Storage, b, pc.Controls) + pc.Base;
    const auto store = [&](uint k, T p) { StoreControl<T>(b, pc.Dirty, pc.Base + k, values[k], p); };
    const uint stride = 16 * fan.Count;
    uint next = pc.Start + run.First;
    uint previous = 0;
    for (uint step = 0; ; ++step) {
        const auto read = [&](uint s, int x, int y) {
            return T(values[step ? previous + 16 * s + 4 * y + x : sectors[s].Net[3 * y + x]]);
        };
        if (pc.Demand != InvalidSlot && step < demand) {
            // Stop as soon as the remaining control hull fits. Measure fields
            // separately on either side of a seam, including every component.
            T lo = INFINITY, hi = -INFINITY;
            for (uint s = lane; s < fan.Count; s += 32) {
                const T origin = Geometry ? T(0.f) : read(s, 0, 0);
                for (int k = 0; k < 9; ++k) {
                    const T q = read(s, k % 3, k / 3) - origin;
                    lo = min(lo, q);
                    hi = max(hi, q);
                }
            }
            const T extent = simd_max(hi) - simd_min(lo);
            // Wide rings use the shared hull in SurfaceProject without its per-corner test.
            const float margin = fan.Count > SurfaceRingThreshold ? SurfaceProjectionMargin : 1.f;
            if (Geometry ? length(extent) <= margin * pc.Tolerance : all(extent <= pc.Tolerance)) demand = step;
        }
        if (step == run.Steps || (probe && step == demand)) break;
        // All sectors of a smooth center have the same value. Accumulate
        // differences so translation never enters a tangent or an error bound.
        T delta = 0.f;
        for (uint s = lane; s < fan.Count; s += 32) {
            const T v = read(s, 0, 0);
            const T x = read(s, 1, 0) - v;
            delta += x + .25f * (x + (read(s, 0, 1) - v) + (read(s, 1, 1) - v));
        }
        delta = simd_sum(delta) / (float(fan.Count) * float(fan.Count));
        for (uint s = lane; s < fan.Count; s += 32) {
            const auto sector = sectors[s];
            const T origin = read(s, 0, 0);
            const auto ray = [&](uint r) { return read(r / 2, r & 1, 1 - int(r & 1)) - origin; };
            const T center = sector.A == InvalidOffset ? delta : sector.A == sector.B ? T(0.f) : .125f * (ray(sector.A) + ray(sector.B));
            const auto q = [&](int x, int y) { return FanValue<T>(sectors, read, s, x, y) - origin; };
            // Tensor cubic refinement everywhere except the central vertex.
            // The missing diagonal (-1,-1) is never read.
            const uint base = next + 16 * s;
            store(base, origin + center);
            for (int y = 0; y < 4; ++y) {
                const auto col = [&](int x) {
                    const int j = y / 2;
                    const T m = q(x, j), r = q(x, j + 1);
                    if (y & 1) return .5f * (m + r);
                    return .125f * (q(x, j - 1) + 6.f * m + r);
                };
                const T a = col(0), c = col(1), d = col(2);
                if (y) store(base + y * 4, origin + .125f * (col(-1) + 6.f * a + c));
                store(base + y * 4 + 1, origin + .5f * (a + c));
                store(base + y * 4 + 2, origin + .125f * (a + 6.f * c + d));
                store(base + y * 4 + 3, origin + .5f * (c + d));
            }
        }
        simdgroup_barrier(mem_flags::mem_device);
        previous = next;
        next = probe && (step & 1) ? pc.Start + run.First : next + stride;
    }
    if (pc.Demand != InvalidSlot && !lane) {
        device auto &request = BindlessBufferMutable(uint, b, pc.Demand)[pc.First + i];
        request = max(request, demand);
    }
    if (probe || !run.Steps) return;
    // A dart has one sharp edge but a smooth vertex. Its smooth limit
    // stencil depends on the last refined ring, unlike a stationary corner.
    // The other three corners are ordinary spline knots of the last ring.
    const auto read = [&](uint s, int x, int y) { return T(values[next - stride + 16 * s + 4 * y + x]); };
    if (sectors[0].A == InvalidOffset && sectors[0].B) {
        const T p = read(0, 0, 0);
        T delta = 0.f;
        for (uint s = lane; s < fan.Count; s += 32)
            delta += 4.f * (read(s, 1, 0) - p) + (read(s, 1, 1) - p);
        const T limit = p + simd_sum(delta) / (float(fan.Count) * (fan.Count + 5.f));
        if (!lane) store(next + 9 * fan.Count, limit);
    }
    for (uint s = lane; s < fan.Count; s += 32) {
        const uint base = next + 9 * s;
        for (uint j = 0; j < 3; ++j) {
            const int x = int(j != 2), y = int(j != 0);
            const T origin = read(s, x, y);
            T p = 0.f, du = 0.f, dv = 0.f;
            for (int v = -1; v <= 1; ++v)
                for (int u = -1; u <= 1; ++u) {
                    const T q = FanValue<T>(sectors, read, s, x + u, y + v) - origin;
                    const float a = u ? 1.f : 4.f, c = v ? 1.f : 4.f;
                    p += (a * c) * q;
                    du += (u * c) * q;
                    dv += (v * a) * q;
                }
            const T point = origin + p / 36.f;
            store(base + j, point);
            if constexpr (Geometry) {
                store(base + 3 + j, point + du / 12.f);
                store(base + 6 + j, point + dv / 12.f);
            }
        }
    }
}

kernel void SurfaceFans(JOB_TABLE_ARGS(SurfaceFanJob)) { JOB_TILE(pc); RefineFan<float3, packed_float3, true>(b, pc, tile, lane); }
kernel void SurfaceFieldFans(JOB_TABLE_ARGS(SurfaceFanJob)) { JOB_TILE(pc); RefineFan<float4, float4, false>(b, pc, tile, lane); }

// Restore the phantom row or column on a smooth boundary before differencing.
template<typename T> inline void ExtendNet(thread T *p, uint mask) {
    for (uint i = 0; i < 4; ++i) {
        if (mask & 8u) p[4 * i] = 2.f * p[4 * i + 1] - p[4 * i + 2];
        if (mask & 2u) p[4 * i + 3] = 2.f * p[4 * i + 2] - p[4 * i + 1];
    }
    for (uint i = 0; i < 4; ++i) {
        if (mask & 1u) p[i] = 2.f * p[4 + i] - p[8 + i];
        if (mask & 4u) p[12 + i] = 2.f * p[8 + i] - p[4 + i];
    }
}

// Convert one uniform cubic span to Bernstein form, including the two endpoints.
template<typename T> inline void BezierSpan(thread T *p, uint step) {
    const T a = p[0], c = p[step], d = p[2 * step], e = p[3 * step];
    p[0] = (a + 4.f * c + d) / 6.f;
    p[step] = (2.f * c + d) / 3.f;
    p[2 * step] = (c + 2.f * d) / 3.f;
    p[3 * step] = (c + 4.f * d + e) / 6.f;
}

template<typename T> inline void BezierNet(thread T *p) {
    for (uint i = 0; i < 4; ++i) BezierSpan(p + 4 * i, 1);
    for (uint i = 0; i < 4; ++i) BezierSpan(p + i, 4);
}

// Relative controls keep the derivatives independent of the distance from the origin.
template<typename T, typename Control>
inline T RelativeBezier(thread T *p, device const SurfacePatch &patch, Control read) {
    const T origin = T(read(patch.Controls[5]));
    for (uint i = 0; i < 16; ++i) p[i] = T(read(patch.Controls[i])) - origin;
    ExtendNet(p, patch.Boundary);
    BezierNet(p);
    return origin;
}

// On a single cubic span the Bernstein derivative hulls are tighter than the full spline support.
// Geometry uses distance and shading fields bound each component independently.
template<typename T> struct SecondBounds {
    T UU, UV, VV;
    T Sum() const { return UU + VV + 2.f * UV; }
};
template<typename T> inline auto BezierSecond(thread const T *p) {
    // Take square roots after the maxima, once per derivative.
    const auto norm = [](T d) {
        if constexpr (metal::is_same<T, float3>::value) return length_squared(d);
        else return abs(d);
    };
    using Error = decltype(norm(p[0]));
    SecondBounds<Error> q{};
    for (uint i = 0; i < 16; ++i) {
        if (i % 4 < 2) q.UU = max(q.UU, norm(p[i] - 2.f * p[i + 1] + p[i + 2]));
        if (i < 8) q.VV = max(q.VV, norm(p[i] - 2.f * p[i + 4] + p[i + 8]));
        if (i < 12 && i % 4 < 3) q.UV = max(q.UV, norm((p[i + 5] - p[i + 4]) - (p[i + 1] - p[i])));
    }
    if constexpr (metal::is_same<T, float3>::value) return SecondBounds<float>{6.f * sqrt(q.UU), 9.f * sqrt(q.UV), 6.f * sqrt(q.VV)};
    else return SecondBounds<Error>{6.f * q.UU, 9.f * q.UV, 6.f * q.VV};
}

// Bound the normal's second partials on the entire patch. Bernstein derivative controls
// enclose every tangent and every higher derivative, including points between samples.
inline float BezierNormalError(thread const float3 *p, SecondBounds<float> bounds, thread float &slope) {
    const float3 dx = (p[3] - p[0]) + (p[15] - p[12]);
    const float3 dz = cross(dx, (p[12] - p[0]) + (p[15] - p[3]));
    if (!(length(dx) > 0.f && length(dz) > 0.f)) return -1.f;
    const float3 x = normalize(dx), z = normalize(dz);
    const float3 y = cross(z, x);
    // Sweep the same derivative hull along the rows and the columns.
    struct Axis {
        float First, Along, Across, Third, Mixed;
    };
    const auto axis = [&](uint step, uint stride, float3 along, float3 across) {
        Axis a{0.f, INFINITY};
        for (uint i = 0; i < 4; ++i) {
            const auto row = p + i * stride;
            a.Third = max(a.Third, length_squared((row[3 * step] - row[0]) - 3.f * (row[2 * step] - row[step])));
            for (uint j = 0; j < 3; ++j) {
                const auto q = row + j * step;
                const float3 d = q[step] - q[0];
                a.First = max(a.First, length_squared(d));
                a.Along = min(a.Along, dot(along, d));
                a.Across = max(a.Across, abs(dot(across, d)));
                if (i < 3 && j < 2) {
                    const auto next = q + stride;
                    const float3 above = (next[2 * step] - next[step]) - (next[step] - next[0]);
                    a.Mixed = max(a.Mixed, length_squared(above - ((q[2 * step] - q[step]) - d)));
                }
            }
        }
        return Axis{3.f * sqrt(a.First), 3.f * a.Along, 3.f * a.Across, 6.f * sqrt(a.Third), 18.f * sqrt(a.Mixed)};
    };
    const auto u = axis(1, 4, x, y), v = axis(4, 1, y, x);
    // Project G = Su x Sv onto z. A strictly positive lower bound excludes singularities.
    const float lower = u.Along * v.Along - u.Across * v.Across;
    if (!(u.Along > 0.f && v.Along > 0.f && lower > max(1e-20f, 1e-4f * u.First * v.First))) return -1.f;
    const float uu = bounds.UU, uv = bounds.UV, vv = bounds.VV;
    const float first = ((uu + uv) * v.First + u.First * (uv + vv)) / lower;
    const float second = ((u.Third + 2.f * u.Mixed + v.Mixed) * v.First + u.First * (u.Mixed + 2.f * v.Mixed + v.Third) +
                          2.f * (uu * uv + uu * vv + uv * vv)) / lower;
    // Differentiating G / |G| twice adds at most three products of normalized first derivatives.
    slope = first;
    return (second + 3.f * first * first) * .125f;
}

inline float4 CubicWeights(float u) {
    const float v = 1.f - u;
    return float4(v * v * v, 4.f - 6.f * u * u + 3.f * u * u * u, 4.f - 6.f * v * v + 3.f * v * v * v, u * u * u) / 6.f;
}
inline float4 CubicTangent(float u) {
    const float v = 1.f - u;
    return float4(-0.5f * v * v, -2.f * u + 1.5f * u * u, 2.f * v - 1.5f * v * v, 0.5f * u * u);
}
inline float4 BoundaryWeights(float4 w, uint mask, uint lo, uint hi) {
    if (mask & lo) w.xyz = float3(0.f, w.y + 2.f * w.x, w.z - w.x);
    if (mask & hi) w.yzw = float3(w.y - w.w, w.z + 2.f * w.w, 0.f);
    return w;
}

// Geometry, shading attributes and displacement coordinates use the same basis.
// Accumulate relative to an interior control to preserve small differences far from the origin.
template<typename T> struct SurfaceJet {
    T P, Du, Dv, Duu, Duv, Dvv;
};

inline float4 CubicSecond(float u) {
    return float4(1.f - u, 3.f * u - 2.f, 1.f - 3.f * u, u);
}

inline uint LimitCorner(float2 uv) {
    return uv.y > 0.f ? (uv.x > 0.f ? 2u : 3u) : (uv.x > 0.f ? 1u : 0u);
}

template<typename T> inline SurfaceJet<T> BilinearJet(T a, T c, T d, T e, float2 uv, float h = 1.f) {
    return {mix(mix(a, c, uv.x), mix(e, d, uv.x), uv.y), h * mix(c - a, d - e, uv.y), h * mix(e - a, d - c, uv.x)};
}

template<typename T, bool Second = false, typename Read>
inline SurfaceJet<T> CubicJet(uint boundary, float2 uv, Read value) {
    const float4 u = BoundaryWeights(CubicWeights(uv.x), boundary, 8u, 2u);
    const float4 v = BoundaryWeights(CubicWeights(uv.y), boundary, 1u, 4u);
    const float4 du = BoundaryWeights(CubicTangent(uv.x), boundary, 8u, 2u);
    const float4 dv = BoundaryWeights(CubicTangent(uv.y), boundary, 1u, 4u);
    const float4 duu = BoundaryWeights(CubicSecond(uv.x), boundary, 8u, 2u);
    const float4 dvv = BoundaryWeights(CubicSecond(uv.y), boundary, 1u, 4u);
    const T origin = value(5);
    SurfaceJet<T> s{};
    for (uint j = 0; j < 4; ++j) {
        T row = T(0.f), tangent = T(0.f);
        for (uint i = 0; i < 4; ++i) {
            const T q = value(4 * j + i) - origin;
            row += u[i] * q;
            tangent += du[i] * q;
            if constexpr (Second) s.Duu += v[j] * duu[i] * q;
        }
        s.P += v[j] * row;
        s.Du += v[j] * tangent;
        s.Dv += dv[j] * row;
        if constexpr (Second) {
            s.Duv += dv[j] * tangent;
            s.Dvv += dvv[j] * row;
        }
    }
    s.P += origin;
    return s;
}

// Linear fields keep one set of corner values per root, independent of the cut.
inline float4 FieldControl(device const BindlessSet &b, SurfaceFieldRef field, uint index) {
    index += field.ControlShift;
    if (field.Width == 4u) return BindlessBuffer(float4, b, field.Controls)[index];
    if (field.Width == 3u) return float4(BindlessBuffer(packed_float3, b, field.Controls)[index], 0.f);
    if (field.Width == 2u) return float4(BindlessBuffer(float2, b, field.Controls)[index], 0.f, 0.f);
    return float4(BindlessBuffer(float, b, field.Controls)[index], 0.f, 0.f, 0.f);
}

inline SurfaceJet<float4> FieldJet(device const BindlessSet &b, SurfaceFieldRef field, uint index, float2 uv) {
    const auto at = [&](uint i) { return FieldControl(b, field, i); };
    const uint id = SurfaceIndex(field.PatchShift, index);
    if (field.LinearRoots == InvalidOffset) {
        device const auto &patch = BindlessBuffer(SurfacePatch, b, field.Patches)[id];
        const auto value = [&](uint i) { return at(patch.Controls[i]); };
        if (patch.LimitCorners) return {value(LimitCorner(uv))};
        return CubicJet<float4>(patch.Boundary, uv, value);
    }
    const auto domain = BindlessBuffer(SurfaceDomain, b, field.Patches)[id];
    const uint4 ids = BindlessBuffer(uint4, b, field.Patches)[field.LinearRoots + domain.Root];
    const float h = float(domain.Span) / float(1u << SurfaceDomain::Bits);
    uv = float2(domain.X, domain.Y) / float(1u << SurfaceDomain::Bits) + h * uv;
    return BilinearJet(at(ids.x), at(ids.y), at(ids.z), at(ids.w), uv, h);
}

#include "SurfaceHeight.h"

kernel void SurfaceOffsetBounds(JOB_TABLE_ARGS(SurfaceEmit)) {
    JOB_THREAD(pc, local);
    if (local >= pc.Count) return;
    const uint index = local + pc.FirstPatch;
    const auto grids = BindlessBufferMutable(SurfaceGrid, b, pc.Grids);
    const uint component = grids[index].Owner;
    if (component == InvalidOffset) return;
    device const auto &patch = BindlessBuffer(SurfacePatch, b, pc.Patches)[SurfaceIndex(pc.PatchBase, index - pc.FirstPatch)];
    const auto points = BindlessBuffer(packed_float3, b, pc.Points) + pc.ControlBase;
    float3 p[16];
    const float3 origin = RelativeBezier(p, patch, [&](uint k) { return points[k]; });
    float slope = 0.f, peak = 0.f, linear = 0.f;
    uint aligned = InvalidOffset;
    float error = BezierNormalError(p, BezierSecond(p), slope);
    const uint function = grids[pc.FirstPatch].Function;
    bool valid = error >= 0.f && isfinite(error);
    if (valid && function != InvalidOffset)
        valid = HeightBounds(b, BindlessBuffer(SurfaceHeight, b, pc.Heights)[function], index, p, origin, slope, error, peak, linear, aligned);
    grids[index].Amplitude = peak;
    grids[index].LinearError = linear;
    grids[index].BreakDepth = aligned;
    grids[index].OffsetError = error;
    if (!valid)
        atomic_store_explicit(reinterpret_cast<device atomic_uint *>(&grids[component].Rejected), 1u, memory_order_relaxed);
}

// A residual cell lies in the convex hull of its refined one-ring.
// Wide fans share a single reduction across all sectors.
inline SurfaceEnvelope SupportBounds(device const packed_float3 *points, device const uint *support, uint count) {
    float3 lo = INFINITY, hi = -INFINITY;
    for (uint i = 0; i < count; ++i) {
        const float3 q = points[support[i]];
        lo = min(lo, q);
        hi = max(hi, q);
    }
    return {packed_float3(lo), packed_float3(hi), length(hi - lo)};
}
kernel void SurfaceRingBounds(JOB_TABLE_ARGS(SurfaceRingJob)) {
    JOB_THREAD(pc, i);
    if (i >= pc.Count) return;
    const auto ring = BindlessBuffer(uint2, b, pc.Table)[pc.Rings + i];
    BindlessBufferMutable(SurfaceEnvelope, b, pc.Envelopes)[pc.FirstRing + i] = SupportBounds(BindlessBuffer(packed_float3, b, pc.Points) + pc.ControlBase, BindlessBuffer(uint, b, pc.Table) + pc.Support + ring.x, ring.y);
}

kernel void SurfaceBounds(JOB_TABLE_ARGS(SurfaceEmit)) {
    JOB_THREAD(pc, i);
    if (i >= pc.Count) return;
    const uint index = pc.FirstPatch + i;
    device auto &envelope = BindlessBufferMutable(SurfaceEnvelope, b, pc.Envelopes)[pc.FirstEnvelope + i];
    uint changed = 1u;
    device const auto &patch = BindlessBuffer(SurfacePatch, b, pc.Patches)[SurfaceIndex(pc.PatchBase, index - pc.FirstPatch)];
    const auto points = BindlessBuffer(packed_float3, b, pc.Points) + pc.ControlBase;
    if (pc.Dirty != InvalidSlot) {
        const auto dirty = BindlessBuffer(uchar, b, pc.Dirty) + pc.ControlBase;
        changed = 0;
        for (uint j = 0; j < (patch.LimitCorners ? 12u : 16u); ++j) changed |= dirty[patch.Controls[j]];
        if (patch.LimitCorners && patch.LimitCorners != SurfaceRing) {
            const auto support = BindlessBuffer(uint, b, pc.Patches) + pc.Support + patch.Boundary;
            for (uint j = 0; j < patch.LimitCorners && !changed; ++j) changed |= dirty[support[j]];
        }
        // Changing or removing an authored normal needs the analytic normal again.
        if (pc.Fields != InvalidSlot) changed |= BindlessBuffer(uint2, b, pc.Fields)[index].y & 2u;
    }
    if (pc.Grids != InvalidSlot) {
        const auto grids = BindlessBuffer(SurfaceGrid, b, pc.Grids);
        device const auto &g = grids[index];
        if (g.Owner != InvalidOffset) changed |= SurfaceChange::Geometry | (g.Size ? SurfaceChange::Topology : 0u);
        else if (g.Size && g.Source != InvalidOffset) changed |= grids[BindlessBuffer(uint, b, pc.Sites)[g.First]].Changed;
    }
    if (!changed && patch.LimitCorners != SurfaceRing) {
        envelope.Dirty = 0u;
        return;
    }
    float3 lo = INFINITY, hi = -INFINITY;
    float error;
    if (patch.LimitCorners) {
        const auto box = patch.LimitCorners == SurfaceRing ? BindlessBuffer(SurfaceEnvelope, b, pc.Envelopes)[pc.FirstRing + patch.Boundary] :
            SupportBounds(points, BindlessBuffer(uint, b, pc.Patches) + pc.Support + patch.Boundary, patch.LimitCorners);
        lo = box.Min;
        hi = box.Max;
        error = box.Error;
    } else {
        float3 p[16];
        const float3 origin = RelativeBezier(p, patch, [&](uint k) { return points[k]; });
        error = BezierSecond(p).Sum() * .125f;
        // Extrapolated boundary controls may lie behind the eye even if the
        // entire span is in front. Bound only the actual Bezier segment.
        for (uint i = 0; i < 16; ++i) {
            lo = min(lo, p[i]);
            hi = max(hi, p[i]);
        }
        lo += origin;
        hi += origin;
    }
    if (pc.Grids != InvalidSlot) {
        const auto grids = BindlessBuffer(SurfaceGrid, b, pc.Grids);
        const auto grid = grids[index];
        if (OffsetMethod(grids, index) == SurfaceMethod::Continuous) {
            device const auto &owner = grids[grid.Source];
            const bool uniform = owner.Function == InvalidOffset;
            const float height = uniform ? abs(owner.Height) : grid.Amplitude;
            lo -= height;
            hi += height;
            error += uniform ? height * grid.OffsetError : grid.OffsetError;
            BindlessBufferMutable(SurfaceGrid, b, pc.Grids)[index].BreakError = 0.f;
        } else if (grid.Size && grid.Source != InvalidOffset) {
            BindlessBufferMutable(SurfaceGrid, b, pc.Grids)[index].LinearError = 0.f;
            float3 low = INFINITY, high = -INFINITY;
            float mixed = 0.f, uu = 0.f, vv = 0.f;
            const auto offsets = BindlessBuffer(packed_float3, b, pc.Offsets) + grid.First;
            for (uint j = uint(grid.V); float(j) < grid.V + grid.Span; ++j)
                for (uint i = uint(grid.U); float(i) < grid.U + grid.Span; ++i) {
                    const auto q = offsets + 4u * (j * grid.Size + i);
                    const float3 a = q[0], c = q[1], d = q[2], e = q[3];
                    low = min(low, min(min(a, c), min(d, e)));
                    high = max(high, max(max(a, c), max(d, e)));
                    mixed = max(mixed, length_squared((a - c) + (d - e)));
                    if (float(i + 1) < grid.U + grid.Span) {
                        uu = max(uu, length_squared((a - c) + (float3(q[5]) - c)));
                        uu = max(uu, length_squared((e - d) + (float3(q[6]) - d)));
                    }
                    if (float(j + 1) < grid.V + grid.Span) {
                        const auto above = q + 4 * grid.Size;
                        vv = max(vv, length_squared((a - e) + (float3(above[3]) - e)));
                        vv = max(vv, length_squared((c - d) + (float3(above[2]) - d)));
                    }
                }
            // Across m intervals a discrete curve differs from its chord by at most m² max|Δ²| / 8.
            // Apply in both directions, counting the residual at the hit and at the triangle vertices.
            // A triangle interpolant differs from the bilinear cell by at most |mixed| / 4.
            // Charge it twice for a coarse cut. At lattice resolution all descendants
            // follow that cell's diagonal, so the offset is exactly affine again.
            const float scale = .25f * grid.Span * grid.Span;
            const float breaks = scale * (sqrt(uu) + sqrt(vv) + sqrt(mixed)) + .5f * sqrt(mixed);
            BindlessBufferMutable(SurfaceGrid, b, pc.Grids)[index].BreakError = breaks;
            BindlessBufferMutable(SurfaceGrid, b, pc.Grids)[index].BreakDepth = ctz(max(1u, uint(grid.Span)));
            lo += low;
            hi += high;
        }
    }
    envelope = {packed_float3(lo), packed_float3(hi), error, changed};
}

// Boundary corners can have collinear partials on a flat sheet. Keep the
// limit point and take a one-sided frame from inside its chart.
template<bool Offset = false>
inline SurfaceJet<float3> EvaluatePatch(device const SurfacePatch &patch, device const packed_float3 *points, float2 uv) {
    const auto at = [&](uint i) { return float3(points[patch.Controls[i]]); };
    // Continuous offsets have already passed the regularity and normal bounds.
    if constexpr (Offset) return CubicJet<float3, true>(patch.Boundary, uv, at);
    const uint i = LimitCorner(uv);
    const auto s = patch.LimitCorners ? SurfaceJet<float3>{at(i), at(i + 4) - at(i), at(i + 8) - at(i)} : CubicJet<float3>(patch.Boundary, uv, at);
    if (length_squared(cross(s.Du, s.Dv)) > 1e-10f * length_squared(s.Du) * length_squared(s.Dv)) return s;
    const auto frame = patch.LimitCorners ? BilinearJet(at(0), at(1), at(2), at(3), uv) :
        CubicJet<float3>(patch.Boundary, mix(uv, float2(.5f), 1.f / 256.f), at);
    return {s.P, frame.Du, frame.Dv};
}

template<bool Displaced>
inline SurfaceJet<float3> SampleGeometry(device const BindlessSet &b, constant SurfaceEmit &pc, uint index, float2 uv) {
    device const auto &patch = BindlessBuffer(SurfacePatch, b, pc.Patches)[SurfaceIndex(pc.PatchBase, index - pc.FirstPatch)];
    const auto points = BindlessBuffer(packed_float3, b, pc.Points) + pc.ControlBase;
    if constexpr (!Displaced) return EvaluatePatch(patch, points, uv);
    const auto grids = BindlessBuffer(SurfaceGrid, b, pc.Grids);
    uint source = index;
    SurfaceGrid grid;
    if (pc.MotionRoots.Slot != InvalidSlot) {
        const uint p = index - pc.FirstPatch;
        const auto d = BindlessBuffer(SurfaceDomain, b, pc.Patches)[SurfaceIndex(pc.MotionDomains, p)];
        source = BindlessBuffer(uint, b, pc.MotionRoots.Slot)[pc.MotionRoots.Offset + d.Root];
        grid = grids[source];
        const float scale = float(grid.Size) / float(1u << SurfaceDomain::Bits);
        grid.U = d.X * scale;
        grid.V = d.Y * scale;
        grid.Span = d.Span * scale;
        // Continuous components contain only the original regular patches.
        index = grid.Source + p;
    } else grid = grids[index];
    if (OffsetMethod(grids, source) == SurfaceMethod::Continuous) {
        auto s = EvaluatePatch<true>(patch, points, uv);
        device const auto &owner = grids[grid.Source];
        const auto height = owner.Function == InvalidOffset ? float3(owner.Height, 0.f, 0.f) :
                                                              EvaluateHeight(b, BindlessBuffer(SurfaceHeight, b, pc.Heights)[owner.Function], index, uv, s.P, s.Du, s.Dv);
        const float3 g = cross(s.Du, s.Dv), n = normalize(g);
        const float3 gu = cross(s.Duu, s.Dv) + cross(s.Du, s.Duv);
        const float3 gv = cross(s.Duv, s.Dv) + cross(s.Du, s.Dvv);
        const float scale = height.x / length(g);
        s.P += height.x * n;
        s.Du += height.y * n + scale * (gu - n * dot(gu, n));
        s.Dv += height.z * n + scale * (gv - n * dot(gv, n));
        return s;
    }
    auto s = EvaluatePatch(patch, points, uv);
    if (!grid.Size || grid.Source == InvalidOffset) return s;
    const float2 xy = float2(grid.U, grid.V) + uv * grid.Span;
    const uint2 cell = min(uint2(xy), uint2(grid.Size - 1u));
    const float2 t = xy - float2(cell);
    const auto q = BindlessBuffer(packed_float3, b, pc.Offsets) + grid.First + 4u * (cell.y * grid.Size + cell.x);
    const float3 a = q[0], c = q[1], d = q[2], e = q[3];
    const bool flip = BindlessBuffer(uchar, b, pc.Diagonals)[grid.First / 4u + cell.y * grid.Size + cell.x] & 1u;
    const float3 twist = (a - c) + (d - e);
    const bool upper = flip ? t.x + t.y > 1.f : t.x > t.y;
    const float weight = flip ? max(0.f, t.x + t.y - 1.f) : min(t.x, t.y);
    s.P += a + (c - a) * t.x + (e - a) * t.y + twist * weight;
    s.Du += ((flip ? upper : !upper) ? d - e : c - a) * grid.Span;
    s.Dv += (upper ? d - c : e - a) * grid.Span;
    return s;
}

// Four consecutive sites trace a cell in winding order. Only the incident patch varies at a crease.
inline float2 SiteUV(device const SurfaceGrid &grid, uint i) {
    const uint cell = (i - grid.First) / 4;
    const uint2 corner = uint2(cell % grid.Size, cell / grid.Size) + uint2(((i + 1) & 2) >> 1, (i & 2) >> 1);
    return (float2(corner) - float2(grid.U, grid.V)) / grid.Span;
}

inline packed_float3 SurfaceNormal(SurfaceJet<float3> s) {
    const float3 n = cross(s.Du, s.Dv);
    return packed_float3(dot(n, n) > 0.f ? normalize(n) : float3(0));
}

kernel void SurfaceSites(JOB_TABLE_ARGS(SurfaceEmit)) {
    JOB_THREAD(pc, local);
    if (local >= pc.Count) return;
    const uint index = local + pc.FirstSite;
    const uint p = BindlessBuffer(uint, b, pc.Sites)[index];
    const auto grids = BindlessBuffer(SurfaceGrid, b, pc.Grids);
    device const auto &grid = grids[p];
    device const auto &patch = BindlessBuffer(SurfacePatch, b, pc.Patches)[SurfaceIndex(pc.PatchBase, p - pc.FirstPatch)];
    const auto s = EvaluatePatch(patch, BindlessBuffer(packed_float3, b, pc.Points) + pc.ControlBase, SiteUV(grid, index));
    BindlessBufferMutable(packed_float3, b, pc.Positions)[index] = packed_float3(s.P);
    BindlessBufferMutable(packed_float3, b, pc.Normals)[index] = SurfaceNormal(s);
    BindlessBufferMutable(uint, b, pc.Corners)[index] = index;
    BindlessBufferMutable(uint, b, pc.CornerFaces)[index] = patch.Face;
    // The fixed operator starts each child at its inherited parent corner.
    // Restore that winding before triangulating the undisplaced logical quad.
    const float3 p1 = simd_shuffle_xor(s.P, 1), p2 = simd_shuffle_xor(s.P, 2), p3 = simd_shuffle_xor(s.P, 3);
    if (index % 4u) return;
    const float3 vertices[4] = {s.P, p1, p2, p3};
    const uint cell = (index - grid.First) / 4u;
    const uint x = cell % grid.Size & 1u, y = cell / grid.Size & 1u;
    const uint start = y ? 3u - x : x;
    uint links[4 * PolygonTriangulationWords];
    float values[4 * PolygonTriangulationWords];
    // Retain the first corner on each side for categorical fields.
    uint order = 0;
    TriangulatePolygon(4u, [&](uint i) { return vec3(vertices[(i + start) % 4u]); }, links, values, [&](uvec3 tri, uint) {
        const uint missing = (6u - tri.x - tri.y - tri.z + start) & 3u;
        const bool upper = missing == 0u || missing == 3u;
        order |= ((missing + 1u) & 1u) | (((tri.x + start) & 3u) << (upper ? 3u : 1u));
    });
    device auto &old = BindlessBufferMutable(uchar, b, pc.Diagonals)[index / 4u];
    if (grid.Source != InvalidOffset && ((old ^ order) & 1u)) {
        const uint root = BindlessBuffer(uint, b, pc.Sites)[grid.First];
        device auto &changed = BindlessBufferMutable(SurfaceGrid, b, pc.Grids)[root].Changed;
        atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint *>(&changed), SurfaceChange::Topology, memory_order_relaxed);
    }
    old = uchar(order);
}

// Triangle vertices are tile-local. A perimeter event splits its unique incident triangle in two.
inline uint CellMask(SurfaceTile tile, uint i, uint j) {
    const uint n = tile.Size;
    return tile.Splits & ((j == 0 ? 1u << i : 0u) | (i + 1 == n ? 1u << (n + j) : 0u) | (j + 1 == n ? 1u << (3 * n - 1 - i) : 0u) | (i == 0 ? 1u << (4 * n - 1 - j) : 0u));
}

inline uint TileCornerCount(SurfaceTile tile) { return (tile.Size + 1) * (tile.Size + 1) + popcount(tile.Splits); }
inline float2 TileCoordinates(SurfaceTile tile, uint i) {
    const uint n = tile.Size, grid = (n + 1) * (n + 1);
    float2 local;
    if (i < grid) local = float2(i % (n + 1), i / (n + 1));
    else {
        uint bits = tile.Splits;
        for (uint k = grid; k < i; ++k) bits &= bits - 1;
        const uint bit = ctz(bits);
        const float t = float(bit % n) + 0.5f;
        local = bit < n ? float2(t, 0) : bit < 2 * n ? float2(n, t) :
            bit < 3 * n                              ? float2(n - t, n) :
                                                       float2(0, n - t);
    }
    return (float2(tile.U, tile.V) + local) / float(tile.Divisions);
}

// Resolve authored offsets in the same posed corner frame used by the polygon shader.
kernel void SurfaceNormals(SCENE_JOB_ARGS(SurfaceNormalSource)) {
    JOB_THREAD(pc, h);
    if (h >= pc.Count) return;
    const Scene scene{b, view, theme, workspace};
    const auto draw = scene.InstanceDraw(pc.Instance);
    if (!MaskBit(BindlessBuffer(uint, b, pc.Live), scene.CornerAddress(draw, h))) return;
    const auto face = scene.CornerFace(draw, h);
    if (face == InvalidOffset) return;
    const bool authored = draw.MorphShadingAuthored || (draw.SkinGroups && draw.SkinShadingAuthored) ||
        (draw.CustomNormals.Slot != InvalidSlot && CustomNormalOffset(b, draw.CustomNormals, h).x >= 0.f);
    const auto n = CornerNormal(scene, draw, h, scene.CornerVertex(draw, h), face, false, 0.f);
    BindlessBufferMutable(float4, b, pc.Output)[pc.First + h] = float4(n, float(authored));
}

// An affine geometric chart can still contain curved data or a bilinear saddle.
// Bound interpolation in the field's own units before taking the finest request per patch.
kernel void SurfaceFieldBounds(JOB_TABLE_ARGS(SurfaceFieldJob)) {
    JOB_THREAD(pc, index);
    if (index >= pc.Count) return;
    const auto field = pc.Field;
    const uint id = SurfaceIndex(field.PatchShift, pc.FirstPatch + index);
    // Keep the finest request and the union of changed controls in the
    // same reduction. Directly borrowed fields have no previous copy.
    bool changed = pc.Dirty == InvalidSlot;
    const auto v = [&](uint i) {
        if (!changed) changed = BindlessBuffer(uchar, b, pc.Dirty)[field.ControlShift + i];
        return FieldControl(b, field, i);
    };
    const auto request = [&](uint p, uint depth) {
        device auto &r = BindlessBufferMutable(uint2, b, pc.Depths)[pc.FirstPatch + p];
        r.x = max(r.x, depth);
        if (changed) r.y |= pc.Normal ? 2u : 1u;
    };
    float4 delta;
    if (field.LinearRoots != InvalidOffset) {
        const auto domain = BindlessBuffer(SurfaceDomain, b, field.Patches)[id];
        const uint4 ids = BindlessBuffer(uint4, b, field.Patches)[field.LinearRoots + domain.Root];
        const float h = float(domain.Span) / float(1u << SurfaceDomain::Bits);
        delta = (.25f * h * h) * abs((v(ids.x) - v(ids.y)) + (v(ids.z) - v(ids.w)));
        if (pc.Normal) delta.w = 0.f;
    } else {
        device const auto &patch = BindlessBuffer(SurfacePatch, b, field.Patches)[id];
        // A residual can only emit a corner quad. Bound the complete one-sided
        // support, including values between those corners, before accepting it.
        if (patch.LimitCorners) {
            // Only the first sector reduces a shared fan. The field passes
            // are ordered, so it can publish the result to every sector.
            if (patch.Controls[14]) return;
            const auto support = BindlessBuffer(uint, b, field.Patches) + pc.Support + patch.Controls[12];
            float4 lo = INFINITY, hi = -INFINITY;
            for (uint j = 0; j < patch.Controls[13]; ++j) {
                const auto value = v(support[j]);
                lo = min(lo, value);
                hi = max(hi, value);
            }
            const bool refine = any(hi - lo > pc.Tolerance);
            if (refine || changed) {
                const auto patches = BindlessBuffer(SurfacePatch, b, field.Patches);
                uint p = index;
                do {
                    request(p, uint(refine));
                    p = patches[SurfaceIndex(field.PatchShift, pc.FirstPatch + p)].Controls[15];
                } while (p);
            }
            return;
        }
        float4 p[16];
        RelativeBezier(p, patch, v);
        delta = BezierSecond(p).Sum() * .125f;
    }
    uint depth = 0;
    while (any(delta > pc.Tolerance) && depth < 11) {
        ++depth;
        delta *= .25f;
    }
    // The chain orders fields. Within this dispatch each patch has one writer.
    request(index, depth);
}

inline void WriteField(device const BindlessSet &b, constant SurfaceFieldJob &pc, uint p, uint corner, float2 uv) {
    if (!pc.Components) {
        const auto grid = BindlessBuffer(SurfaceGrid, b, pc.Grids)[p];
        BindlessBufferMutable(float4, b, pc.Values)[pc.ValueBase + corner] = float4(float2(grid.U, grid.V) + uv * grid.Span, as_type<float2>(uint2(grid.First, grid.Size)));
        return;
    }
    const auto value = FieldJet(b, pc.Field, p, uv).P;
    if (pc.Normal) {
        // Only override the analytic limit normal when an authored corner contributes.
        if (value.w > 0.f && dot(value.xyz, value.xyz) > 1e-20f)
            BindlessBufferMutable(packed_float3, b, pc.Values)[corner] = packed_float3(normalize(value.xyz));
        return;
    }
    const uint offset = (pc.ValueBase + corner) * pc.Components;
    for (uint c = 0; c < pc.Components; ++c) BindlessBufferMutable(float, b, pc.Values)[offset + c] = value[c];
}

kernel void SurfaceFieldSites(JOB_TABLE_ARGS(SurfaceFieldJob)) {
    JOB_THREAD(pc, index);
    if (index >= pc.Count) return;
    const uint corner = pc.FirstSite + index;
    const uint p = BindlessBuffer(uint, b, pc.Sites)[corner];
    WriteField(b, pc, p, corner, SiteUV(BindlessBuffer(SurfaceGrid, b, pc.Grids)[p], corner));
}

kernel void SurfaceFieldSamples(JOB_TABLE_ARGS(SurfaceFieldJob)) {
    uint local;
    constant auto &pc = TileJobOf(jobs, b, table, group, local);
    const auto tile = BindlessBuffer(SurfaceTile, b, pc.Tiles)[pc.FirstTile + local];
    if (pc.Placement != InvalidSlot) {
        const auto dirty = BindlessBuffer(SurfacePlacement, b, pc.Placement)[tile.Patch].Dirty;
        const bool sample = (dirty & SurfaceChange::Topology) || (pc.Normal && (dirty & SurfaceChange::Geometry));
        if (!sample && (pc.Depths == InvalidSlot || !BindlessBuffer(uint2, b, pc.Depths)[tile.Patch].y)) return;
    }
    const uint count = TileCornerCount(tile);
    for (uint i = lane; i < count; i += 32)
        WriteField(b, pc, tile.Patch, tile.FirstCorner + i, TileCoordinates(tile, i));
}

template<bool Displaced>
kernel void EmitMeshlets(JOB_TABLE_ARGS(SurfaceEmit)) {
    uint tile_id;
    constant auto &pc = TileJobOf(jobs, b, table, group, tile_id);
    const auto tile = BindlessBuffer(SurfaceTile, b, pc.Tiles)[pc.FirstTile + tile_id];
    if (pc.Dirty != InvalidSlot && !BindlessBuffer(SurfaceEnvelope, b, pc.Envelopes)[pc.FirstEnvelope + (tile.Patch - pc.FirstPatch)].Dirty) return;
    const uint dirty = pc.Triangles == InvalidSlot ? SurfaceChange::Geometry :
        BindlessBuffer(SurfacePlacement, b, pc.Placement)[tile.Patch].Dirty;
    const bool sample = dirty & (SurfaceChange::Topology | SurfaceChange::Geometry);
    const bool indices = (dirty & (SurfaceChange::Topology | SurfaceChange::Indices)) ||
        (pc.RayIndices != InvalidSlot && (dirty & SurfaceChange::Connect));
    if (!sample && !indices) return;
    const uint p = tile.Patch + pc.PatchShift;
    const auto corners = BindlessBuffer(uint, b, pc.Corners) + tile.FirstCorner;
    const uint n = tile.Size, grid = (n + 1) * (n + 1);
    const uint count = TileCornerCount(tile);
    for (uint i = lane; sample && i < count; i += 32) {
        const bool owner = tile.Owners[i / 32] & (1u << lane);
        if (!owner && pc.Normals == InvalidSlot) continue;
        const auto s = SampleGeometry<Displaced>(b, pc, p, TileCoordinates(tile, i));
        if (owner) BindlessBufferMutable(packed_float3, b, pc.Positions)[corners[i] + pc.VertexShift] = packed_float3(s.P);
        if (pc.Normals == InvalidSlot) continue;
        const uint corner = tile.FirstCorner + i;
        if (dirty & SurfaceChange::Topology) BindlessBufferMutable(uint, b, pc.CornerFaces)[corner] = BindlessBuffer(SurfacePatch, b, pc.Patches)[SurfaceIndex(pc.PatchBase, p - pc.FirstPatch)].Face;
        BindlessBufferMutable(packed_float3, b, pc.Normals)[corner] = SurfaceNormal(s);
    }
    if (!indices) return;
    const uint i = lane % n, j = lane / n;
    const uint mask = lane < n * n ? CellMask(tile, i, j) : 0u;
    uint offset = tile.FirstTriangle + 2 * lane + simd_prefix_exclusive_sum(popcount(mask));
    if (lane >= n * n) return;
    const uint a = j * (n + 1) + i;
    const uint ids[4] = {a, a + 1, a + n + 2, a + n + 1};
    uint3 tris[6] = {uint3(ids[0], ids[1], ids[2]), uint3(ids[0], ids[2], ids[3])};
    if (Displaced) {
        const auto grids = BindlessBuffer(SurfaceGrid, b, pc.Grids);
        device const auto &g = grids[tile.Patch];
        if (g.Size && g.Source != InvalidOffset && g.Span <= float(tile.Divisions) && OffsetMethod(grids, tile.Patch) != SurfaceMethod::Continuous) {
            const uint2 cell = uint2(float2(g.U, g.V) + float2(tile.U + i, tile.V + j) * (g.Span / float(tile.Divisions)));
            if (BindlessBuffer(uchar, b, pc.Diagonals)[g.First / 4u + cell.y * g.Size + cell.x] & 1u) {
                tris[0] = uint3(ids[0], ids[1], ids[3]);
                tris[1] = uint3(ids[1], ids[2], ids[3]);
            }
        }
    }
    uint emitted = 2;
    for (uint bits = mask; bits; bits &= bits - 1) {
        const uint bit = ctz(bits), edge = bit / n;
        const uint x = ids[edge], y = ids[(edge + 1) % 4];
        const uint mid = grid + popcount(tile.Splits & ((1u << bit) - 1));
        for (uint t = 0; t < emitted; ++t) {
            uint3 tri = tris[t];
            if (tri.y == x) tri = tri.yzx;
            else if (tri.z == x) tri = tri.zxy;
            if (tri.x != x || tri.y != y) continue;
            tris[t] = uint3(x, mid, tri.z);
            tris[emitted++] = uint3(mid, y, tri.z);
            break;
        }
    }
    for (uint t = 0; t < emitted; ++t, ++offset) {
        const uint3 tri = tris[t];
        BindlessBufferMutable(packed_uint3, b, pc.Triangles)[offset] = packed_uint3(tri + tile.FirstCorner);
        if (pc.RayIndices != InvalidSlot) {
            BindlessBufferMutable(packed_uint3, b, pc.RayIndices)[offset] = packed_uint3(corners[tri.x], corners[tri.y], corners[tri.z]);
        }
        BindlessBufferMutable(packed_uchar3, b, pc.LocalTriangles)[offset] = packed_uchar3(uchar3(tri + tile.LocalBase));
    }
}

// Keep the ordinary patch kernels free of displacement reads and derivative state.
template [[host_name("SurfaceMeshlets")]] kernel void EmitMeshlets<false>(uint, uint, device const BindlessSet &, constant JobTablePushConstants &, constant SurfaceEmit *);
template [[host_name("SurfaceOffsetMeshlets")]] kernel void EmitMeshlets<true>(uint, uint, device const BindlessSet &, constant JobTablePushConstants &, constant SurfaceEmit *);
#include "SurfaceCut.h"
