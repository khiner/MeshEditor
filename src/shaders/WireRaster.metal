#pragma once
// Each byte contains one coverage class.
// Integer maxima make crossing wires deterministic.
#include "gpu/WireCoverage.h"
#include "MeshletEditGeometry.metal"
#include "OverlayOcclusion.metal"
#include "gpu/WireRasterPushConstants.h"

// Four 8-bit coverage maxima share one word.
constant float WireCoverageScale = 255.0f;
constant float WireDiscRadius = 0.5641895835477563f * 1.05f;

inline uint WireClassOf(const thread Scene &scene, DrawData draw, uint edit_selection_color, uint edge, uint vertex_id) {
    if (scene.View.InteractionMode == InteractionMode::Object && scene.View.ShowOverlays != 0u) {
        const uint instance_state = scene.InstanceState(draw);
        if ((instance_state & STATE_SELECTED) == 0u) return uint(WireCoverage::Base);
        return (instance_state & STATE_ACTIVE) != 0u ? uint(WireCoverage::Active) : uint(WireCoverage::Selected);
    }
    if (edit_selection_color == 0u || draw.Selection.Summary.Slot == InvalidSlot) return uint(WireCoverage::Base);

    const uint element_state = edge == InvalidOffset ? EditVertexState(scene, draw, vertex_id) : EditEdgeEndpointState(scene, draw, edge, vertex_id);
    if ((element_state & STATE_ACTIVE) != 0u) return uint(WireCoverage::Active);
    if ((element_state & STATE_SELECTED) == 0u) return uint(WireCoverage::Base);
    return scene.View.InteractionMode == InteractionMode::Edit && scene.View.EditElement == Element::Edge ?
        uint(WireCoverage::Selected) :
        uint(WireCoverage::Incidental);
}

inline void WireAccumulate(device atomic_uint *words, uint2 extent, int2 pixel, uint wire_class, float coverage) {
    if (pixel.x < 0 || pixel.y < 0 || uint(pixel.x) >= extent.x || uint(pixel.y) >= extent.y) return;
    device atomic_uint *word = &words[uint(pixel.y) * extent.x + uint(pixel.x)];
    const uint shift = wire_class * 8u;
    const uint value = uint(coverage * WireCoverageScale + 0.5f);
    uint previous = atomic_load_explicit(word, memory_order_relaxed);
    while (((previous >> shift) & 255u) < value) {
        const uint next = (previous & ~(255u << shift)) | (value << shift);
        if (atomic_compare_exchange_weak_explicit(word, &previous, next, memory_order_relaxed, memory_order_relaxed)) break;
    }
}

// Clips to Metal's six clip planes before the divide by w, with a width guard that keeps offscreen strokes.
inline bool WireClip(thread float4 &a, thread float4 &b, float2 guard) {
    const float4 p = a, q = b;
    const float pa[6] = {p.z, p.w - p.z, p.w * guard.x + p.x, p.w * guard.x - p.x, p.w * guard.y + p.y, p.w * guard.y - p.y};
    const float pb[6] = {q.z, q.w - q.z, q.w * guard.x + q.x, q.w * guard.x - q.x, q.w * guard.y + q.y, q.w * guard.y - q.y};
    float lo = 0.0f, hi = 1.0f;
    for (uint i = 0u; i < 6u; ++i) {
        if (pa[i] < 0.0f && pb[i] < 0.0f) return false;
        if (pa[i] < 0.0f) lo = max(lo, pa[i] / (pa[i] - pb[i]));
        if (pb[i] < 0.0f) hi = min(hi, pa[i] / (pa[i] - pb[i]));
    }
    a = mix(p, q, lo); b = mix(p, q, hi);
    return lo <= hi && a.w > 0.0f && b.w > 0.0f;
}

kernel void WireRasterKernel(
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threadgroup_position [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant WireRasterPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const MeshletWork work = ResolveMeshletWork(scene, pc.Meshlet, threadgroup_position.x);
    if (!work.Valid) return;
    const uint topology = MeshletPrimitiveTopology(work.Meshlet);
    const auto raster = [&](MeshletEditEdgeGeometry geometry) {
        float4 clip0 = geometry.Clip0;
        float4 clip1 = geometry.Clip1;
        const float half_width = max(theme.EdgeWidth, 1.0f) * 0.5f;
        const float reach = half_width + WireDiscRadius;
        if (!WireClip(clip0, clip1, 1.0f + 2.0f * reach / float2(scene.View.ViewportSize))) return;

        const float2 viewport = float2(scene.View.ViewportSize);
        const uint2 extent = uint2(scene.View.ViewportSize);
        device atomic_uint *coverage_words = BindlessBufferMutable(atomic_uint, bindless, pc.CoverageSlot);
        const float2 p0 = ndc_to_uv(clip0.xy / clip0.w) * viewport;
        const float2 p1 = ndc_to_uv(clip1.xy / clip1.w) * viewport;

        const uint edit_selection_color = topology == uint(MeshPrimitiveTopology::Line) ||
                scene.View.InteractionMode == InteractionMode::Edit ?
            1u :
            0u;
        const uint class0 = WireClassOf(
            scene, work.Draw, edit_selection_color, geometry.Edge, geometry.Vertex0
        );
        const uint class1 = WireClassOf(
            scene, work.Draw, edit_selection_color, geometry.Edge, geometry.Vertex1
        );

        const float2 delta = p1 - p0;
        const float length_px = length(delta);
        const float2 direction = length_px > 0.0f ? delta / length_px : float2(1.0f, 0.0f);

        const bool x_major = abs(delta.x) >= abs(delta.y);
        const float major0 = x_major ? p0.x : p0.y, major1 = x_major ? p1.x : p1.y;
        const int begin = max(0, int(floor(min(major0, major1) - reach)));
        const int end = min(int(x_major ? extent.x : extent.y) - 1, int(ceil(max(major0, major1) + reach)));
        const int spread = int(ceil(reach));
        for (int step = begin; step <= end; ++step) {
            const float t = major0 != major1 ? saturate((float(step) + 0.5f - major0) / (major1 - major0)) : 0.0f;
            const float2 at = mix(p0, p1, t);
            const float opacity = OverlayOpacity(scene, at, mix(clip0.z / clip0.w, clip1.z / clip1.w, t));
            if (opacity <= 0.0f) continue;
            const int2 center = x_major ? int2(step, int(floor(at.y))) : int2(int(floor(at.x)), step);
            for (int offset = -spread; offset <= spread; ++offset) {
                const int2 pixel = x_major ? int2(center.x, center.y + offset) : int2(center.x + offset, center.y);
                const float2 sample_point = float2(pixel) + 0.5f;
                const float along = clamp(dot(sample_point - p0, direction), 0.0f, length_px);
                const float2 closest = p0 + direction * along;
                const float distance = length(sample_point - closest);
                const float coverage = opacity * smoothstep(half_width + WireDiscRadius, half_width - WireDiscRadius, distance);
                if (coverage <= 0.0f) continue;
                const float u = length_px > 0.0f ? along / length_px : 0.0f;
                WireAccumulate(coverage_words, extent, pixel, u < 0.5f ? class0 : class1, coverage);
            }
        }
    };
    if (work.Draw.PointData.Slot != InvalidSlot) {
        if (thread_index >= work.Meshlet.VertexCount) return;
        const uint v = MeshletSourceVertex(work.Payloads, work.Meshlet, thread_index);
        const auto span = ReadPoint(scene, work.Draw, v);
        if (!span.Stencil.Valid || EditElementHidden(scene, work.Draw, Element::Vertex, v)) return;
        const auto world = MeshletWorld(scene, work.Draw);
        const auto project = [&](float3 p) {
            return scene.ViewProj() * float4(apply_object_pending_transform(scene, work.Draw, trs_transform_point(world, p)), 1);
        };
        const auto h = span.Position;
        float4 a = project(h.A);
        if (span.Basis == PointBasis::Points) {
            const float2 delta = 2.f * a.w / float2(view.ViewportSize);
            raster({a - float4(delta.x, 0, 0, 0), a + float4(delta.x, 0, 0, 0), InvalidOffset, v, v});
            raster({a - float4(0, delta.y, 0, 0), a + float4(0, delta.y, 0, 0), InvalidOffset, v, v});
            return;
        }
        const uint next = span.Basis == PointBasis::Bezier ? span.Stencil.D : span.Stencil.C;
        const auto scale = abs(float3(world.S));
        const uint steps = SpanSteps(span, max(1.e-8f, abs(view.ScreenPixelScale) * a.w * .2f / max(scale.x, max(scale.y, scale.z))));
        for (uint i = 1; i <= steps; ++i) {
            const float4 b = project(EvaluateHull(h, float(i) / steps));
            raster({a, b, InvalidOffset, v, next});
            a = b;
        }
        return;
    }
    MeshletEditEdgeGeometry geometry;
    const bool triangles = topology == uint(MeshPrimitiveTopology::Triangle);
    if (!ResolveMeshletEditEdgeCandidate(scene, work, bindless, triangles ? thread_index / 3u : thread_index, triangles ? thread_index % 3u : 0u, geometry)) return;

    raster(geometry);
}
