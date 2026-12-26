#pragma once

#include "MeshletShared.metal"
#include "PointSpan.metal"
#include "SceneUBO.metal"
#include "TransformUtils.metal"
#include "gpu/SphericalHarmonics.h"

inline PointSpan ReadPoint(const thread Scene &scene, DrawData draw, uint control_id) {
    return ReadSpan(scene.B, draw.PointData, scene.SplatsOf(draw).Shape, control_id, [&](uint i) { return scene.GetLocalPosition(draw, i); });
}

inline device const PointGeometry &PointShape(const thread Scene &scene, DrawData draw) {
    return *reinterpret_cast<device const PointGeometry *>(BindlessBuffer(uint, scene.B, draw.PointData.Slot) + draw.PointData.Offset);
}
inline float3 EncodeSrgb(float3 c) { return select(1.055f * pow(max(c, 0.f), 1.f / 2.4f) - .055f, 12.92f * c, c <= .0031308f); }
// The color of a splat in its cloud's color space along a world direction.
// Colors turn with the object and ignore its scale.
inline float3 SplatColor(const thread Scene &scene, device const SplatLayers &layers, float3x3 linear, uint handle, float3 direction) {
    float3 color(.5f);
    if (layers.HarmonicCount) {
        const float3 lengths = float3(length_squared(linear[0]), length_squared(linear[1]), length_squared(linear[2]));
        const float3 seen = normalize((direction * linear) * rsqrt(max(lengths, FLT_MIN)));
        const auto basis = HarmonicsAt(seen.x, seen.y, seen.z);
        const auto coefficients = BindlessBuffer(packed_float3, scene.B, layers.HarmonicSlot);
        for (uint k = 0; k < layers.HarmonicCount; ++k) color += basis[k] * float3(coefficients[layers.Harmonics[k] + handle]);
    }
    return max(color, 0.f);
}

// Project a radius-expanded Bernstein hull. Crossing the eye requires clipping in the fragment.
inline float4 PointProxy(const thread Scene &scene, DrawData draw, Affine world, uint control_id, float2 corner) {
    const auto span = ReadPoint(scene, draw, control_id);
    if (!span.Stencil.Valid) return float4(0, 0, -1, 1);
    const auto bounds = span.Bounds(1.f);
    const float3 center = (float3(bounds.Min) + float3(bounds.Max)) * .5f;
    const float3 extent = float3(bounds.Max) - center;
    const auto project = [&](float3 p) { return scene.ViewProj() * float4(TransformPoint(world, p), 1.f); };
    const float4 h = project(center);
    const float4 pad = abs(project(center + float3(extent.x, 0, 0)) - h) + abs(project(center + float3(0, extent.y, 0)) - h) + abs(project(center + float3(0, 0, extent.z)) - h);
    if (h.w + pad.w <= 0.f) return float4(0, 0, -1, 1);
    if (h.w <= pad.w) return float4(corner, 1.f, 1.f);
    const float2 xy = h.xy + corner * pad.xy;
    const float2 ndc = xy / (h.w - copysign(float2(pad.w), xy * corner));
    return float4(ndc + corner / float2(scene.View.ViewportSize), 1.f, 1.f);
}

// Lift a control marker toward the eye to keep it pickable on its own surface.
inline float4 ControlClip(const thread Scene &scene, DrawData draw, uint v) {
    const auto world = MeshletWorld(scene, draw);
    float4 clip = MeshletPosition(scene, draw, world, v);
    if (draw.PointData.Slot == InvalidSlot) return clip;
    const auto words = BindlessBuffer(uint, scene.B, draw.PointData.Slot) + draw.PointData.Offset;
    device const auto &shape = *reinterpret_cast<device const PointGeometry *>(words);
    const auto field = shape.Radius;
    uint i = 0;
    if (field.Domain == PointDomain::Vertex || (field.Domain == PointDomain::Varying && !shape.Curves)) i = v;
    else if (field.Domain != PointDomain::Constant && shape.Curves) {
        i = words[shape.Owners + v];
        if (field.Domain == PointDomain::Varying) {
            const auto s = StrandAt(words, shape, i);
            i = ControlBoundary(shape.Basis, shape.Wrap, s, v);
        }
    }
    const float r = PointValue(words, field, i, DefaultPointRadius);
    const auto p = TransformPoint(world, scene.GetLocalPosition(draw, v));
    const float3 eye = normalize(TowardViewer(scene.View, p));
    const float distance = r / length(InverseVector(world, eye));
    const float4 front = clip + scene.ViewProj() * float4(eye * distance, 0.f);
    if (front.w > 0.f) clip.z = min(clip.w, front.z * clip.w / front.w);
    return clip;
}

struct PointRay {
    float3 Origin, Direction;
    float Near, Far;
};
struct PointHit {
    float Distance, Parameter;
    float3 Normal;
    bool Valid;
};

inline void RoundInterval(PointRay ray, float3 a, float3 b, float ra, float rb, float t0, float dt, thread PointHit &hit) {
    const float3 axis = b - a, d = ray.Direction;
    const float dr = rb - ra;
    const float k = dot(axis, axis) - dr * dr;
    // Shift close to the primitive before solving, retaining small radii at large eye distances.
    const float shift = dot(a - ray.Origin, d);
    const float3 o = fma(d, float3(shift), ray.Origin - a);
    const float m = dot(o, axis) + ra * dr, n = dot(d, axis);
    const auto solve = [&](float A, float B, float C, int region) {
        const float det = fma(B, B, -A * C);
        if (det < 0.f) return;
        const float q = -B - copysign(sqrt(det), B);
        const float2 roots = float2(A != 0.f ? q / A : INFINITY, q != 0.f ? C / q : 0.f);
        for (uint j = 0; j < 2; ++j) {
            const float t = roots[j];
            const float distance = shift + t;
            if (!(distance >= ray.Near && distance < hit.Distance)) continue;
            const float w = m + n * t;
            if (k > 0.f && (region < 0 ? w > 0.f : region > 0 ? w < k :
                                                                w <= 0.f || w >= k)) continue;
            const float u = region < 0 ? 0.f : region > 0 ? 1.f :
                                                            w / k;
            if (ra + dr * u <= 0.f) continue;
            hit = {distance, t0 + dt * u, normalize(o + d * t - axis * u), true};
        }
    };
    if (k > 0.f) solve(k - n * n, k * dot(o, d) - m * n, k * (dot(o, o) - ra * ra) - m * m, 0);
    if ((k > 0.f || ra >= rb) && ra > 0.f) solve(1.f, dot(d, o), dot(o, o) - ra * ra, -1);
    if ((k > 0.f || rb > ra) && rb > 0.f) solve(1.f, dot(d, o - axis), dot(o - axis, o - axis) - rb * rb, 1);
}

// A ray in the space where one standard deviation of a splat is the unit sphere.
struct SplatRay {
    float3 Origin, Direction, Scale;
    float Middle; // The distance to the point nearest to the center
    float3 At(float t) const { return Origin + Direction * t; }
};
inline SplatRay ToSplat(float3 origin, float3 direction, float3 center, SplatAxes axes) {
    // A flat splat gets a small thickness.
    const float3 scale = max(axes.Scale, max(1e-4f * max3(axes.Scale.x, axes.Scale.y, axes.Scale.z), FLT_MIN));
    const float3 o = (origin - center) * axes.Rotation / scale, d = direction * axes.Rotation / scale;
    return {o, d, scale, -dot(o, d) / dot(d, d)};
}
inline void Ellipsoid(PointRay ray, float3 center, SplatAxes axes, thread PointHit &hit) {
    const auto splat = ToSplat(ray.Origin, ray.Direction, center, axes);
    const float inside = 1.f - length_squared(splat.At(splat.Middle));
    if (!(inside >= 0.f)) return;
    const float half_length = sqrt(inside / length_squared(splat.Direction));
    for (const float t : {splat.Middle - half_length, splat.Middle + half_length}) {
        if (!(t >= ray.Near && t < hit.Distance)) continue;
        hit = {t, 0.f, normalize(axes.Rotation * (splat.At(t) / splat.Scale)), true};
        return;
    }
}

inline void RibbonTriangle(PointRay ray, float3 a, float3 b, float3 c, float3 parameters, thread PointHit &hit) {
    const float3 e = b - a, f = c - a, p = cross(ray.Direction, f);
    const float det = dot(e, p);
    if (det == 0.f) return;
    const float3 o = ray.Origin - a, q = cross(o, e);
    const float3 uvw = float3(dot(p, o), dot(q, ray.Direction), dot(q, f)) / det;
    if (min(uvw.x, uvw.y) < 0.f || uvw.x + uvw.y > 1.f || uvw.z < ray.Near || uvw.z >= hit.Distance) return;
    hit = {uvw.z, dot(parameters, float3(1.f - uvw.x - uvw.y, uvw.xy)), normalize(cross(e, f)), true};
}

inline uint SpanSteps(const thread PointSpan &span, float tolerance) {
    const auto h = span.Position;
    const auto r = span.Radius;
    const float curvature = max(length(h.A - 2.f * h.B + h.C), length(h.B - 2.f * h.C + h.D)) + max(abs(r.A - 2.f * r.B + r.C), abs(r.B - 2.f * r.C + r.D));
    return span.Basis == PointBasis::Linear ? 1u : uint(clamp(ceil(sqrt(.75f * curvature / tolerance)), 1.f, 128.f));
}

inline PointHit IntersectPoint(PointRay ray, const thread PointSpan &span, float tolerance) {
    PointHit hit{ray.Far};
    if (!span.Stencil.Valid) return hit;
    const auto h = span.Position;
    const auto r = span.Radius;
    const auto f = span.Shape().Orientation;
    if (span.Basis == PointBasis::Points) {
        RoundInterval(ray, h.A, h.A, r.A, r.A, 0.f, 0.f, hit);
        return hit;
    }
    if (span.Basis == PointBasis::Gaussians) {
        Ellipsoid(ray, h.A, span.Splat, hit);
        return hit;
    }
    const uint steps = SpanSteps(span, tolerance);
    const float dt = 1.f / float(steps);
    float3 a = h.A;
    float ra = max(r.A, 0.f);
    const auto normals = span.Field(f, float3(0));
    const auto side = [&](float t) {
        const float u = 1.f - t;
        const float3 tangent = (h.B - h.A) * (u * u) + (h.C - h.B) * (2.f * t * u) + (h.D - h.C) * (t * t);
        const float3 v = cross(EvaluateHull(normals, t), tangent);
        return dot(v, v) > 0.f ? normalize(v) : float3(0);
    };
    float3 left = f.Offset ? side(0.f) * ra : float3(0);
    for (uint i = 0; i < steps; ++i) {
        const float t = float(i + 1) * dt;
        const float3 b = EvaluateHull(h, t);
        const float rb = max(0.f, EvaluateHull(r, t));
        if (f.Offset) {
            const float3 right = side(t) * rb;
            RibbonTriangle(ray, a - left, b - right, a + left, float3(t - dt, t, t - dt), hit);
            RibbonTriangle(ray, a + left, b - right, b + right, float3(t - dt, t, t), hit);
            left = right;
        } else RoundInterval(ray, a, b, ra, rb, t - dt, dt, hit);
        a = b;
        ra = rb;
    }
    return hit;
}

struct PointSurface {
    float3 Position, Normal, GeometricNormal;
    float4 Color;
    float Depth, Parameter;
    bool Valid;
};

inline float4 PointColor(const thread Scene &scene, DrawData draw, const thread PointSpan &span, float t) {
    // Named attributes replace the curve's own fields.
    const auto g = span.Shape();
    const auto refs = scene.ColorsOf(draw);
    const auto named = [&](auto read) { return FieldHull(PointDomain::Vertex, span.Basis, span.Stencil, span.Owner, read); };
    const auto color = Held(refs.Color) ? named([&](uint i) { return scene.ColorAt(draw, refs.Color, i); }) : span.Field(g.Color, float3(1));
    const auto opacity = Held(refs.Opacity) ? named([&](uint i) { return scene.OpacityAt(draw, refs.Opacity, i); }) : span.Field(g.Opacity, 1.f);
    return float4(EvaluateHull(color, t), EvaluateHull(opacity, t));
}

inline float3 PointNormal(const thread PointSpan &span, float3 geometric) {
    const auto field = span.Shape().Orientation;
    if (span.Basis != PointBasis::Points || !field.Offset) return geometric;
    const auto n = span.Field(field, float3(0)).A;
    return dot(n, n) > 0.f ? n : geometric;
}

inline PointSurface TracePoint(const thread Scene &scene, DrawData draw, uint control_id, float2 pixel) {
    const Affine world = MeshletWorld(scene, draw);
    const auto span = ReadPoint(scene, draw, control_id);
    const float2 ndc = pixel / float2(scene.View.ViewportSize) * float2(2, -2) + float2(-1, 1);
    const float4x4 vp = scene.ViewProj();
    const float3 origin = CameraRayOrigin(scene, ndc), direction = WorldBackgroundDirection(scene, ndc);
    const auto local = [&](float3 p) { return InverseTransformPoint(world, p); };
    const float3 o = local(origin), d = local(origin + direction) - o;
    const float clip_w = (vp * float4(TransformPoint(world, span.Position.A), 1)).w;
    const float tolerance = max(1.e-8f, abs(scene.View.ScreenPixelScale) * clip_w * .2f / MaxStretch(world));
    const auto hit = IntersectPoint({o, normalize(d), scene.View.CameraNear * length(d), INFINITY}, span, tolerance);
    if (!hit.Valid) return {};
    const float3 p = origin + direction * (hit.Distance / length(d));
    const float4 clip = vp * float4(p, 1);
    const float depth = clip.z / clip.w;
    const auto normal = [&](float3 n) { return normalize(TransformNormal(world, n)); };
    const float4 color = PointColor(scene, draw, span, hit.Parameter);
    return {p, normal(PointNormal(span, hit.Normal)), normal(hit.Normal), color, depth, hit.Parameter, depth >= 0.f && depth <= 1.f};
}
