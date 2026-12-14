#pragma once

#include "PointSpan.metal"
#include "TransformUtils.metal"
#include "MeshletShared.metal"

inline PointSpan ReadPoint(const thread Scene &scene, DrawData draw, uint control_id) {
    return ReadSpan(scene.B, draw.PointData, control_id, [&](uint i) { return scene.GetLocalPosition(draw, i); });
}

// Project a radius-expanded Bernstein hull. Crossing the eye requires clipping in the fragment.
inline float4 PointProxy(const thread Scene &scene, DrawData draw, Transform world, uint control_id, float2 corner) {
    const auto span = ReadPoint(scene, draw, control_id);
    if (!span.Stencil.Valid) return float4(0, 0, -1, 1);
    const auto bounds = span.Bounds();
    const float3 center = (float3(bounds.Min) + float3(bounds.Max)) * .5f;
    const float3 extent = float3(bounds.Max) - center;
    const auto project = [&](float3 p) { return scene.ViewProj() * float4(apply_object_pending_transform(scene, draw, trs_transform_point(world, p)), 1.f); };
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
    const auto p = trs_transform_point(world, scene.GetLocalPosition(draw, v));
    const float3 eye = scene.View.ScreenPixelScale < 0.f ? transpose(scene.View.ViewRotation.Unpack())[2] : normalize(float3(scene.View.CameraPosition) - p);
    const float distance = r / length(quat_rotate(quat_conjugate(world.R), eye) / float3(world.S));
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
    const auto g = span.Shape();
    float4 color(EvaluateHull(span.Field(g.Color, float3(1)), t), EvaluateHull(span.Field(g.Opacity, 1.f), t));
    if (draw.CornerColor.Slot != InvalidSlot) {
        const auto colors = FieldHull(PointDomain::Vertex, span.Basis, span.Stencil, span.Owner, [&](uint i) { return scene.CornerColor(draw.CornerColor, i); });
        color = EvaluateHull(colors, t);
    }
    return color;
}

inline float3 PointNormal(const thread PointSpan &span, float3 geometric) {
    const auto field = span.Shape().Orientation;
    if (span.Basis != PointBasis::Points || !field.Offset) return geometric;
    const auto n = span.Field(field, float3(0)).A;
    return dot(n, n) > 0.f ? n : geometric;
}

inline PointSurface TracePoint(const thread Scene &scene, DrawData draw, uint control_id, float2 pixel) {
    const Transform world = MeshletWorld(scene, draw);
    const auto span = ReadPoint(scene, draw, control_id);
    const float2 ndc = pixel / float2(scene.View.ViewportSize) * float2(2, -2) + float2(-1, 1);
    const float4x4 vp = scene.ViewProj();
    const float3 camera = float3(scene.View.CameraPosition);
    const float3x3 axes = transpose(scene.View.ViewRotation.Unpack());
    const float4 at_unit = vp * float4(camera - axes[2], 1);
    const float2 scale = float2((vp * float4(axes[0], 0)).x, (vp * float4(axes[1], 0)).y);
    const bool ortho = scene.View.ScreenPixelScale < 0.f;
    const float2 xy = (ndc * at_unit.w - at_unit.xy) / scale;
    const float3 offset = axes[0] * xy.x + axes[1] * xy.y;
    const float3 origin = ortho ? camera + offset : camera;
    const float3 direction = ortho ? -axes[2] : offset - axes[2];
    const bool pending = scene.View.IsTransforming && scene.View.InteractionMode != InteractionMode::Edit && (scene.InstanceState(draw) & STATE_SELECTED);
    const Transform delta{scene.View.PendingTranslation, scene.View.PendingRotation, scene.View.PendingScale};
    const float3 pivot = float3(scene.View.PendingPivot);
    const auto local = [&](float3 p) { return trs_inverse_transform_point(world, pending ? pivot + trs_inverse_transform_point(delta, p - pivot) : p); };
    const float3 o = local(origin), d = local(origin + direction) - o;
    const float3 s = abs(float3(world.S));
    const float clip_w = (vp * float4(trs_transform_point(world, span.Position.A), 1)).w;
    const float tolerance = max(1.e-8f, abs(scene.View.ScreenPixelScale) * clip_w * .2f / max(s.x, max(s.y, s.z)));
    const auto hit = IntersectPoint({o, normalize(d), scene.View.CameraNear * length(d), INFINITY}, span, tolerance);
    if (!hit.Valid) return {};
    const float3 p = origin + direction * (hit.Distance / length(d));
    const float4 clip = vp * float4(p, 1);
    const float depth = clip.z / clip.w;
    const auto normal = [&](float3 n) {
        const float3 v = trs_transform_normal(world, n);
        return normalize(pending ? trs_transform_normal(delta, v) : v);
    };
    const float4 color = PointColor(scene, draw, span, hit.Parameter);
    return {p, normal(PointNormal(span, hit.Normal)), normal(hit.Normal), color, depth, hit.Parameter, depth >= 0.f && depth <= 1.f};
}
