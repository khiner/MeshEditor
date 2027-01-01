#pragma once
#include "VisibilityDecode.metal"
#include "gpu/MotionBlurTilesFlattenPushConstants.h"

inline bool SameTransform(Affine a, Affine b) {
    return all(float3(a.P) == float3(b.P)) && all(a.Linear.Unpack()[0] == b.Linear.Unpack()[0]) && all(a.Linear.Unpack()[1] == b.Linear.Unpack()[1]) && all(a.Linear.Unpack()[2] == b.Linear.Unpack()[2]);
}

inline float3 ShutterLocalPosition(const thread Scene &scene, DrawData draw, uint vertex_id) {
    float3 position = float3(scene.Vertices(draw.VertexSlot)[scene.VertexAddress(draw, vertex_id)].Position);
    float3 unused = 0;
    return DeformPoint(scene, draw, position, vertex_id, unused);
}

inline float3 ShutterPosition(const thread Scene &scene, DrawData draw, uint vertex_id) {
    return TransformPoint(MeshletWorld(scene, draw), ShutterLocalPosition(scene, draw, vertex_id));
}

// A shutter endpoint behind the camera gives zero motion instead of an unbounded or NaN streak.
inline float2 ShutterMotion(float2 uv, float4 clip) {
    return clip.w > 1e-6f && all(isfinite(clip)) ? uv - ndc_to_uv(clip.xy / clip.w) : float2(0.0f);
}

inline float4 VisibilityMotion(
    const thread Scene &scene, const thread Scene &previous, const thread Scene &next,
    constant MotionBlurTilesFlattenPushConstants &pc, uint id, float depth, float2 uv
) {
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float4 homogeneous = pc.InvViewProj.Unpack() * float4(ndc, depth, 1.0f);
    const float3 world = homogeneous.xyz / homogeneous.w;
    float4 prev_world = float4(world, 1.0f), next_world = prev_world;
    if (id == VisibilityBackground) {
        if (pc.CameraMotion == 0u || scene.View.ScreenPixelScale < 0.0f) return float4(0.0f);
        prev_world = next_world = float4(WorldBackgroundDirection(scene, ndc), 0.0f);
    } else {
        const ResolvedVisibility resolved = ResolveVisibilityId(id, scene.B, scene.View, scene.Theme, scene.Workspace, pc.Visibility);
        const DrawData draw = resolved.Draw;
        const Affine current = MeshletWorld(scene, draw);
        const Affine prev = MeshletWorld(previous, draw), after = MeshletWorld(next, draw);
        DrawData before_draw = draw, after_draw = draw;
        const auto sample_draw = [&](const thread Scene &sample, uint slot, thread DrawData &out) {
            if (draw.CornerClassMode == uint(CornerClassMode::Sampled)) {
                // Sampled vertex handles never index the control mesh.
                if (slot == InvalidSlot) return;
                const auto ref = BindlessBuffer(SurfaceMotionRef, scene.B, slot)[draw.FirstInstance];
                if (ref.Slot == InvalidSlot) return;
                out.VertexSlot = ref.Slot;
                out.Connectivity.Bases.Vertices = MeshletPrimitiveTopology(resolved.Meshlet) == uint(MeshPrimitiveTopology::Triangle) ? ref.Vertices : ref.Loose;
            } else if (sample.View.SurfaceMeshes != InvalidSlot && sample.View.SurfaceMeshes != scene.View.SurfaceMeshes) {
                const auto mesh = sample.Mesh(resolved.Instance.Mesh);
                out.VertexSlot = mesh.VertexSlot;
                out.PointData = mesh.PointData;
            }
        };
        sample_draw(previous, pc.SurfaceMotionSlot, before_draw);
        sample_draw(next, pc.NextSurfaceMotionSlot, after_draw);
        const bool deformed = draw.SkinGroups != 0u || draw.MorphWeightsOffset != InvalidOffset ||
            before_draw.VertexSlot != draw.VertexSlot || after_draw.VertexSlot != draw.VertexSlot ||
            before_draw.PointData.Slot != draw.PointData.Slot || after_draw.PointData.Slot != draw.PointData.Slot;
        if (!deformed && SameTransform(current, prev) && SameTransform(current, after)) {
            if (pc.CameraMotion == 0u) return float4(0.0f);
        } else if (!deformed && scene.View.EditingPositions == 0u && determinant(current.Linear.Unpack()) != 0.f) {
            const float3 local = InverseTransformPoint(current, world);
            prev_world = float4(TransformPoint(prev, local), 1.0f);
            next_world = float4(TransformPoint(after, local), 1.0f);
        } else if (draw.PointData.Slot != InvalidSlot) {
            const auto hit = TracePoint(scene, draw, resolved.Triangle, uv * float2(scene.View.ViewportSize));
            const auto span = ReadPoint(scene, draw, resolved.Triangle);
            const auto center = EvaluateHull(span.Position, hit.Parameter);
            const float radius = EvaluateHull(span.Radius, hit.Parameter);
            const auto local = InverseTransformPoint(current, world);
            const float3 offset = radius > 0.f ? (local - center) / radius : float3(0);
            const auto at = [&](const thread Scene &sample, DrawData d) {
                const auto other = ReadSpan(sample.B, d.PointData, {}, resolved.Triangle, [&](uint v) { return ShutterLocalPosition(sample, d, v); });
                const auto p = EvaluateHull(other.Position, hit.Parameter) + offset * max(0.f, EvaluateHull(other.Radius, hit.Parameter));
                return float4(TransformPoint(MeshletWorld(sample, d), p), 1);
            };
            prev_world = at(previous, before_draw);
            next_world = at(next, after_draw);
        } else {
            const uint topology = MeshletPrimitiveTopology(resolved.Meshlet);
            const bool triangle = topology == uint(MeshPrimitiveTopology::Triangle);
            const uint3 corners = triangle ? MeshletCornerIds(scene.B, resolved.Payloads, resolved.Meshlet, resolved.Draw, resolved.Triangle, resolved.LocalTriangle) : uint3(0);
            float4 clip[3];
            float3 prev_position[3], next_position[3];
            for (uint i = 0; i < 3; ++i) {
                const uint quad_corner = line_quad_corner((resolved.LocalTriangle & 1u) * 3u + i);
                const uint vertex_id = triangle ? scene.CornerVertex(draw, corners[i]) :
                                                  NonTriangleVertexId(resolved.Payloads, resolved.Meshlet, topology, resolved.LocalTriangle / 2u, quad_corner);
                clip[i] = triangle ? MeshletPosition(scene, draw, current, vertex_id) :
                                     NonTrianglePosition(scene, resolved.Payloads, draw, resolved.Meshlet, topology, resolved.LocalTriangle / 2u, quad_corner);
                if (draw.FirstPosition != InvalidOffset && previous.View.PosedPositionSlot != scene.View.PosedPositionSlot) {
                    prev_position[i] = TransformPoint(prev, previous.GetLocalPosition(before_draw, vertex_id));
                    next_position[i] = TransformPoint(after, next.GetLocalPosition(after_draw, vertex_id));
                } else {
                    prev_position[i] = ShutterPosition(previous, before_draw, vertex_id);
                    next_position[i] = ShutterPosition(next, after_draw, vertex_id);
                }
            }
            const float3 weights = TriangleWeights(uv * float2(scene.View.ViewportSize), clip[0], clip[1], clip[2], float2(scene.View.ViewportSize)).Value;
            prev_world = float4(PerspectiveValue(weights, prev_position[0], prev_position[1], prev_position[2]), 1.0f);
            next_world = float4(PerspectiveValue(weights, next_position[0], next_position[1], next_position[2]), 1.0f);
        }
    }
    return float4(-ShutterMotion(uv, previous.ViewProj() * prev_world), ShutterMotion(uv, next.ViewProj() * next_world));
}
