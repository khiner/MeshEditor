#pragma once

#include "gpu/Types.h"

enum class PointBasis : uint32_t { Points,
                                   Gaussians,
                                   Linear,
                                   Bezier,
                                   BSpline,
                                   CatmullRom,
                                   Hermite };
enum class CurveWrap : uint32_t { Open,
                                  Periodic,
                                  Pinned };
enum class PointDomain : uint32_t { Constant,
                                    Uniform,
                                    Vertex,
                                    Varying };

struct PointField {
    PointDomain Domain DEFAULT();
    uint32_t Offset DEFAULT();
    uint32_t Count DEFAULT();
    uint32_t Indices DEFAULT();
};

struct Strand {
    uint32_t First, Count, Boundary, Spans;
};

// Radius indices and values come last so edits can resize the field without relocating the others.
// Offsets are words relative to this header. A zero offset denotes an absent field.
// Control order follows the control_id handles of these dense sources. Point clouds have no topology.
struct PointGeometry {
    PointBasis Basis DEFAULT();
    CurveWrap Wrap DEFAULT();
    uint32_t Controls DEFAULT(), Curves DEFAULT();
    uint32_t Owners DEFAULT(), Tangents DEFAULT(), Ids DEFAULT();
    uint32_t SplatFlags DEFAULT(); // Of a Gaussian cloud
    PointField Radius DEFAULT(), Orientation DEFAULT(), Color DEFAULT(), Opacity DEFAULT();
};
GPU_CONSTANT uint32_t SplatLinear = 1u; // The harmonics give linear colors in place of sRGB ones.
GPU_CONSTANT uint32_t SplatByDistance = 2u; // Blend in order of distance from the camera in place of depth.

GPU_CONSTANT uint32_t PointHeaderWords = sizeof(PointGeometry) / 4;
GPU_CONSTANT float DefaultPointRadius = 0.0005f;

// Points and Gaussians have no strands.
inline bool CloudBasis(PointBasis basis) { return basis == PointBasis::Points || basis == PointBasis::Gaussians; }
inline bool InteriorBasis(PointBasis basis) { return basis == PointBasis::BSpline || basis == PointBasis::CatmullRom; }

inline bool ValidStrand(PointGeometry g, uint32_t n) {
    const bool periodic = g.Wrap == CurveWrap::Periodic;
    if (g.Basis == PointBasis::Bezier) return n >= (periodic ? 3u : 4u) && (n - !periodic) % 3 == 0;
    return n >= (InteriorBasis(g.Basis) && g.Wrap == CurveWrap::Open ? 4u : 2u);
}

// One exclusive control end per strand follows the header. The basis and wrap
// determine the number of varying values in any prefix of complete strands.
inline uint32_t BoundaryCount(PointGeometry g, uint32_t controls, uint32_t curves) {
    if (g.Basis == PointBasis::Bezier) {
        const uint32_t ends = g.Wrap == CurveWrap::Periodic ? 0 : curves;
        return (controls - ends) / 3 + ends;
    }
    return InteriorBasis(g.Basis) && g.Wrap == CurveWrap::Open ? controls - 2 * curves : controls;
}
template<class Words> inline Strand StrandAt(Words words, PointGeometry g, uint32_t c) {
    const uint32_t first = c ? words[PointHeaderWords + c - 1] : 0;
    const uint32_t n = words[PointHeaderWords + c] - first;
    return {first, n, BoundaryCount(g, first, c), BoundaryCount(g, n, 1) - uint32_t(g.Wrap != CurveWrap::Periodic)};
}

inline uint32_t PointFieldSize(PointDomain domain, PointGeometry g) {
    switch (domain) {
        case PointDomain::Constant: return 1u;
        case PointDomain::Uniform: return CloudBasis(g.Basis) ? 1u : g.Curves;
        case PointDomain::Varying: return BoundaryCount(g, g.Controls, g.Curves);
        default: return g.Controls;
    }
}

// A Bezier handle edits its anchor's boundary. Pinned splines start at the first control.
inline uint32_t ControlBoundary(PointBasis basis, CurveWrap wrap, Strand s, uint32_t v) {
    uint32_t k = v - s.First;
    if (basis == PointBasis::Bezier) k = (k + 1) / 3;
    if (InteriorBasis(basis) && wrap != CurveWrap::Pinned) k = k ? k - 1 : wrap == CurveWrap::Periodic ? s.Spans - 1 :
                                                                                                         0;
    if (k >= s.Spans) k = wrap == CurveWrap::Periodic ? 0 : s.Spans;
    return s.Boundary + k;
}

// Assign consecutive varying writes to consecutive anchors so history captures one range per block run.
inline uint32_t RadiusWriter(PointGeometry g, Strand s, uint32_t v) {
    if (g.Basis == PointBasis::Bezier) return s.Boundary + (v - s.First) / 3;
    if (g.Wrap == CurveWrap::Periodic) return s.Boundary + (v - s.First);
    return ControlBoundary(g.Basis, g.Wrap, s, v);
}

// Each outgoing span belongs to its starting anchor. Periodic spline span zero starts at control one.
struct CurveStencil {
    uint32_t A, B, C, D, Left, Right;
    bool PinStart, PinEnd, Valid;
};
inline CurveStencil StencilOf(PointBasis basis, CurveWrap wrap, Strand s, uint32_t control_id) {
    if (CloudBasis(basis)) return {control_id, control_id, control_id, control_id, control_id, control_id, false, false, true};
    const uint32_t k = control_id - s.First;
    const bool interior = InteriorBasis(basis);
    const bool periodic = wrap == CurveWrap::Periodic;
    const uint32_t step = basis == PointBasis::Bezier ? 3u : 1u;
    if (k % step || (interior && wrap == CurveWrap::Open && !k)) return {};
    const uint32_t span = interior && wrap != CurveWrap::Pinned ? (k ? k - 1 : s.Count - 1) : k / step;
    if (span >= s.Spans) return {};
    const auto control = [&](uint32_t i) { return s.First + (i >= s.Count ? i - s.Count : i); };
    const uint32_t next = control(k + step);
    const uint32_t right = periodic && span + 1 == s.Spans ? 0u : span + 1;
    return {
        interior ? control(k ? k - 1 : s.Count - 1) : control_id,
        basis == PointBasis::Bezier ? control(k + 1) : control_id,
        basis == PointBasis::Bezier ? control(k + 2) : next,
        interior ? control(k + 2) : next,
        s.Boundary + span,
        s.Boundary + right,
        !k && wrap == CurveWrap::Pinned,
        k + 2 == s.Count && wrap == CurveWrap::Pinned,
        true,
    };
}

template<class T> struct CubicHull {
    T A, B, C, D;
};
template<class T> inline CubicHull<T> LinearHull(T a, T b) {
    const T step = (b - a) * (1.f / 3.f);
    return {a, a + step, b - step, b};
}
template<class T> inline CubicHull<T> ControlHull(PointBasis basis, CurveStencil s, T a, T b, T c, T d) {
    if (basis == PointBasis::Bezier) return {a, b, c, d};
    if (!InteriorBasis(basis)) return LinearHull(b, c);
    if (s.PinStart) a = b * 2.f - c;
    if (s.PinEnd) d = c * 2.f - b;
    if (basis == PointBasis::CatmullRom) return {b, b + (c - a) * (1.f / 6.f), c - (d - b) * (1.f / 6.f), c};
    return {(a + b * 4.f + c) * (1.f / 6.f), (b * 2.f + c) * (1.f / 3.f), (b + c * 2.f) * (1.f / 3.f), (b + c * 4.f + d) * (1.f / 6.f)};
}
template<class T> inline CubicHull<T> HermiteHull(T a, T b, T da, T db) {
    return {a, a + da * (1.f / 3.f), b - db * (1.f / 3.f), b};
}
template<class Position, class Tangent> inline auto PositionHull(PointGeometry g, CurveStencil s, Position position, Tangent tangent) {
    if (CloudBasis(g.Basis)) {
        const auto p = position(s.A);
        return CubicHull<decltype(position(s.A))>{p, p, p, p};
    }
    if (g.Tangents) return HermiteHull(position(s.B), position(s.C), tangent(s.B), tangent(s.C));
    return ControlHull(g.Basis, s, position(s.A), position(s.B), position(s.C), position(s.D));
}
template<class T> inline T EvaluateHull(CubicHull<T> h, float t) {
    const float u = 1.f - t;
    return h.A * (u * u * u) + h.B * (3.f * u * u * t) + h.C * (3.f * u * t * t) + h.D * (t * t * t);
}
template<class F> inline auto FieldHull(PointDomain domain, PointBasis basis, CurveStencil s, uint32_t owner, F read) {
    if (domain == PointDomain::Vertex) return ControlHull(basis, s, read(s.A), read(s.B), read(s.C), read(s.D));
    if (domain == PointDomain::Varying) return LinearHull(read(s.Left), read(s.Right));
    const auto value = read(domain == PointDomain::Uniform ? owner : 0u);
    return CubicHull<decltype(read(0u))>{value, value, value, value};
}
