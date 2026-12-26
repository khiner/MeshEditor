#pragma once
#include "BoxWire.metal"
#include "LineQuad.metal"
#include "ObjectExtrasTransform.metal"
#include "gpu/AABB.h"
#include "gpu/OverlayDispatch.h"
#include "gpu/OverlayJob.h"
#include "gpu/OverlayJobDrawPushConstants.h"

constant uint OverlayJobGroupLines = uint(OverlayDispatch::LineGroupLines);
constant uint LightRangeSegments = uint(OverlayDispatch::LightRangeSegments);
constant uint SpotConeSegments = uint(OverlayDispatch::SpotConeSegments);
constant float SpotConeDepth = 2.0f;
constant uint ColliderCircleSegments = uint(OverlayDispatch::ColliderCircleSegments);
constant uint ColliderArcSegments = ColliderCircleSegments / 2u;
constant uint ColliderCapLines = ColliderCircleSegments + 4u * ColliderArcSegments;
using OverlayJobLineOutput = metal::mesh<EdgeQuadVaryings, void, OverlayJobGroupLines * 4u, OverlayJobGroupLines * 2u, metal::topology::triangle>;

inline bool IsColliderKind(ExtrasLineKind kind) { return kind >= ExtrasLineKind::ColliderBox && kind <= ExtrasLineKind::ColliderCapsule; }

struct ExtrasLineVertex {
    float3 Position;
    uint Class;
};

inline float3 CirclePoint(uint segment, uint end, uint segments, float radius, float z) {
    const float angle = 2.0f * M_PI_F * float(segment + end) / float(segments);
    return float3(radius * cos(angle), radius * sin(angle), z);
}

inline float3 DiamondPoint(uint corner, float radius, float3 axis1, float3 axis2) {
    const float3 axes[4] = {axis1, axis2, -axis1, -axis2};
    return axes[corner % 4u] * radius;
}

inline ExtrasLineVertex LightHaloVertex(uint line, uint end) {
    if (line < 4u) return {DiamondPoint(line + end, 2.7f, float3(1, 0, 0), float3(0, 1, 0)), VCLASS_SCREENSPACE};
    if (line < 12u) return {CirclePoint((line - 4u) * 2u, end, 16u, 9.0f, 0.0f), VCLASS_SCREENSPACE};
    if (line < 22u) return {CirclePoint((line - 12u) * 2u, end, 20u, 9.0f * 1.33f, 0.0f), VCLASS_SCREENSPACE};
    if (line < 23u) return {end == 0u ? float3(0, 1, 0) : float3(0, 0, 0), VCLASS_GROUNDPOINT};
    return {DiamondPoint(line - 23u + end, 3.0f, float3(1, 0, 0), float3(0, 0, 1)), VCLASS_GROUNDPOINT};
}

inline float3 ColliderCapPoint(uint line, uint end) {
    if (line < ColliderCircleSegments) {
        const float angle = 2.0f * M_PI_F * float(line + end) / float(ColliderCircleSegments);
        return float3(cos(angle), 0.0f, sin(angle));
    }
    const uint arc = (line - ColliderCircleSegments) / ColliderArcSegments;
    const uint segment = (line - ColliderCircleSegments) % ColliderArcSegments;
    const float angle = 0.5f * M_PI_F * float(segment + end) / float(ColliderArcSegments);
    const float3 axis = arc == 0u ? float3(1, 0, 0) : arc == 1u ? float3(-1, 0, 0) :
        arc == 2u                                               ? float3(0, 0, 1) :
                                                                  float3(0, 0, -1);
    return axis * cos(angle) + float3(0, 1, 0) * sin(angle);
}

inline float3 ColliderRingPoint(uint segment, uint end, float radius, float height) {
    const float angle = 2.0f * M_PI_F * float(segment + end) / float(ColliderCircleSegments);
    return float3(cos(angle) * radius, height, sin(angle) * radius);
}

inline float3 ColliderWirePoint(OverlayJob job, uint line, uint end) {
    const float4 params = job.Params;
    if (job.ExtrasKind == ExtrasLineKind::ColliderBox) {
        const uint corner = BoxEdgeCorners[line * 2u + end];
        const float3 half_size = params.xyz * 0.5f;
        return mix(-half_size, half_size, float3(float(corner & 1u), float((corner >> 1u) & 1u), float((corner >> 2u) & 1u)));
    }
    if (job.ExtrasKind == ExtrasLineKind::ColliderSphere) {
        const uint circle = line / ColliderCircleSegments;
        const float angle = 2.0f * M_PI_F * float(line % ColliderCircleSegments + end) / float(ColliderCircleSegments);
        const float c = cos(angle) * params.x, s = sin(angle) * params.x;
        return circle == 0u ? float3(c, s, 0) : circle == 1u ? float3(c, 0, s) :
                                                               float3(0, c, s);
    }

    const float radius_top = params.x, radius_bottom = params.y, half_height = params.z * 0.5f;
    const uint profile_lines = job.ExtrasKind == ExtrasLineKind::ColliderCapsule ? ColliderCapLines : ColliderCircleSegments;
    if (line >= profile_lines * 2u) {
        const uint side = line - profile_lines * 2u;
        const float angle = 0.5f * M_PI_F * float(side);
        const float c = cos(angle), s = sin(angle);
        return end == 0u ? float3(radius_top * c, half_height, radius_top * s) :
                           float3(radius_bottom * c, -half_height, radius_bottom * s);
    }
    const bool top = line < profile_lines;
    const uint profile_line = top ? line : line - profile_lines;
    const float radius = top ? radius_top : radius_bottom;
    const float height = top ? half_height : -half_height;
    if (job.ExtrasKind == ExtrasLineKind::ColliderCylinder) return ColliderRingPoint(profile_line, end, radius, height);
    const float3 point = ColliderCapPoint(profile_line, end) * radius;
    return float3(point.x, height + (top ? point.y : -point.y), point.z);
}

// `look_through` draws a camera as the frame the view looks through.
inline ExtrasLineVertex ExtrasLineVertexAt(OverlayJob job, uint line, uint end, bool look_through) {
    if (IsColliderKind(job.ExtrasKind)) return {float3(job.LocalOffset) + ColliderWirePoint(job, line, end), VCLASS_NONE};
    const float4 params = job.Params;
    if (job.ExtrasKind == ExtrasLineKind::Empty) {
        if (end == 0u) return {float3(0), VCLASS_NONE};
        return {line == 0u ? float3(1, 0, 0) : line == 1u ? float3(0, 1, 0) :
                                                            float3(0, 0, -1),
                VCLASS_NONE};
    }
    if (job.ExtrasKind == ExtrasLineKind::Camera) {
        const float half_w = params.x, half_h = params.y, depth = params.z;
        const float tria_size = 0.7f * 0.5f, tria_y = half_h + 0.1f * 0.5f;
        const float3 frame[4] = {
            float3(-half_w, -half_h, -depth), float3(half_w, -half_h, -depth),
            float3(half_w, half_h, -depth), float3(-half_w, half_h, -depth)
        };
        const float3 shift = float3(float2(job.LocalOffset.xy), 0);
        const bool parallel = job.LocalOffset.z > 0.f;
        if (line >= 11u) {
            const float2 xy = (frame[(line - 11u + end) % 4u] + shift).xy;
            return {float3(xy * (parallel ? 1.f : params.w / depth), -params.w), VCLASS_NONE};
        }
        if (line < 4u) return {frame[(line + end) % 4u] + shift, VCLASS_NONE};
        if (line < 8u) {
            const float3 corner = frame[line - 4u] + shift;
            if (end == 0u || look_through) return {corner, VCLASS_NONE};
            return {parallel ? float3(corner.xy, 0) : float3(0), VCLASS_NONE};
        }
        const float3 tria[3] = {
            float3(-tria_size, tria_y, -depth), float3(tria_size, tria_y, -depth), float3(0, tria_y + tria_size, -depth)
        };
        return {(look_through ? frame[0] : tria[(line - 8u + end) % 3u]) + shift, VCLASS_NONE};
    }

    const float range = params.x, outer_radius = params.y, inner_radius = params.z;
    const bool rings_range = job.ExtrasKind != ExtrasLineKind::LightDirectional && range > 0.0f;
    const uint range_lines = rings_range ? LightRangeSegments : 0u;
    if (line < range_lines) return {CirclePoint(line, end, LightRangeSegments, range, 0.0f), VCLASS_BILLBOARD};

    uint local = line - range_lines;
    if (job.ExtrasKind == ExtrasLineKind::LightCylinder) {
        const uint rings = params.z > 0 ? 2u * SpotConeSegments : 0u;
        if (local < rings) {
            const float2 yz = CirclePoint(local % SpotConeSegments, end, SpotConeSegments, params.z, 0).xy;
            return {float3(local < SpotConeSegments ? -params.y : params.y, yz), VCLASS_NONE};
        }
        local -= rings;
        const uint edges = rings ? 4u : 1u;
        if (local < edges) return {float3(end ? params.y : -params.y, CirclePoint(local, 0, 4, params.z, 0).xy), VCLASS_NONE};
        local -= edges;
    } else if ((job.ExtrasKind == ExtrasLineKind::LightPoint || job.ExtrasKind == ExtrasLineKind::LightSpot) && params.w > 0) {
        if (local < 3u * SpotConeSegments) {
            const float3 p = CirclePoint(local % SpotConeSegments, end, SpotConeSegments, params.w, 0);
            return {local < SpotConeSegments ? p : local < 2u * SpotConeSegments ? p.yzx :
                                                                                   p.zxy,
                    VCLASS_NONE};
        }
        local -= 3u * SpotConeSegments;
    }
    if (job.ExtrasKind == ExtrasLineKind::LightRectangle || job.ExtrasKind == ExtrasLineKind::LightEllipse) {
        const bool rectangle = job.ExtrasKind == ExtrasLineKind::LightRectangle;
        const uint outline = rectangle ? 4u : SpotConeSegments;
        if (local < outline) {
            if (!rectangle) return {CirclePoint(local, end, outline, 1.0f, 0.0f) * float3(params.yz, 1), VCLASS_NONE};
            const float2 corners[4] = {float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, 1)};
            return {float3(corners[(local + end) % 4u] * params.yz, 0), VCLASS_NONE};
        }
        if (local == outline) return {float3(0, 0, -0.5f * float(end)), VCLASS_NONE};
        local -= outline + 1u;
    }
    if (job.ExtrasKind == ExtrasLineKind::LightDirectional) {
        const uint ray_count = 8u;
        if (local < ray_count * 2u) {
            const uint ray = local / 2u;
            const bool outer = (local % 2u) == 1u;
            const float angle = 2.0f * M_PI_F * float(ray) / float(ray_count);
            const float2 dir = float2(cos(angle), sin(angle));
            const float distance = outer ? (end == 0u ? 18.0f : 20.0f) : (end == 0u ? 14.0f : 16.0f);
            return {float3(dir * distance, 0.0f), VCLASS_SCREENSPACE};
        }
        local -= ray_count * 2u;
    } else if (job.ExtrasKind == ExtrasLineKind::LightSpot) {
        if (local < SpotConeSegments) return {CirclePoint(local, end, SpotConeSegments, outer_radius, -SpotConeDepth), VCLASS_NONE};
        local -= SpotConeSegments;
        const uint inner_lines = inner_radius > 0.0f ? SpotConeSegments : 0u;
        if (local < inner_lines) return {CirclePoint(local, end, SpotConeSegments, inner_radius, -SpotConeDepth), VCLASS_NONE};
        local -= inner_lines;
        if (local < SpotConeSegments) {
            if (end == 0u) return {float3(0), VCLASS_NONE};
            const float angle = 2.0f * M_PI_F * float(local) / float(SpotConeSegments);
            return {float3(outer_radius * cos(angle), outer_radius * sin(angle), -SpotConeDepth), VCLASS_SPOT_CONE};
        }
        local -= SpotConeSegments;
    }
    return LightHaloVertex(local, end);
}

inline ExtrasLineVertex ExtrasLineClipVertex(
    const thread Scene &scene, constant OverlayJobDrawPushConstants &pc,
    OverlayJob job, uint line, uint end, thread float4 &clip
) {
    const uint object_id = BindlessBuffer(InstanceRecord, scene.B, pc.InstanceSlot)[job.InstanceIndex].ObjectId;
    auto vertex_at = ExtrasLineVertexAt(job, line, end, scene.View.LookThroughObjectId != 0u && object_id == scene.View.LookThroughObjectId);
    const Affine world = scene.Model(job.InstanceIndex);
    vertex_at.Position = ObjectExtrasWorldPos(scene, world, vertex_at.Position, vertex_at.Class);
    clip = scene.ViewProj() * float4(vertex_at.Position, 1.0f);
    return vertex_at;
}

inline OverlayJob ResolveOverlayJob(
    device const BindlessSet &bindless, constant OverlayJobDrawPushConstants &pc, uint group
) {
    const uint job = BindlessBuffer(uint, bindless, pc.VisibleSlot)[group];
    return BindlessBuffer(OverlayJob, bindless, pc.JobsSlot)[job];
}

inline float4 OverlayJobClipVertex(
    const thread Scene &scene, device const BindlessSet &bindless,
    constant OverlayJobDrawPushConstants &pc, OverlayJob job,
    uint element, uint end, thread uint &vertex_class
) {
    vertex_class = VCLASS_NONE;
    if (job.Kind == OverlayJobKind::Extras) {
        float4 clip;
        vertex_class = ExtrasLineClipVertex(scene, pc, job, element, end, clip).Class;
        return clip;
    }
    const Affine world = scene.Model(job.InstanceIndex);
    float3 local;
    if (job.Kind == OverlayJobKind::Bounds || job.Kind == OverlayJobKind::VolumeBounds) {
        const AABB bounds = BindlessBuffer(AABB, bindless, pc.BoundsSlot)[job.InstanceIndex];
        if (any(float3(bounds.Min) > float3(bounds.Max))) return float4(2, 2, 2, 1);
        const uint corner = BoxEdgeCorners[element * 2u + end];
        local = mix(
            float3(bounds.Min), float3(bounds.Max),
            float3(float(corner & 1u), float((corner >> 1u) & 1u), float((corner >> 2u) & 1u))
        );
    } else {
        const uint point = BindlessBuffer(uint, bindless, pc.TetEdgeIndexSlot)[job.IndexOffset + element * 2u + end];
        local = float3(BindlessBuffer(packed_float3, bindless, pc.TetPositionSlot)[job.SourceOffset + point]);
    }
    return scene.ViewProj() * float4(TransformPoint(world, local), 1.0f);
}

[[mesh]] void OverlayJobLineMesh(
    OverlayJobLineOutput output,
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threadgroup_position [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant OverlayJobDrawPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const OverlayJob job = ResolveOverlayJob(bindless, pc, threadgroup_position.x);
    const uint line_count = job.ElementCount;
    output.set_primitive_count(line_count * 2u);
    if (thread_index >= line_count) return;

    uint vertex_class;
    const float4 clip = OverlayJobClipVertex(
        scene, bindless, pc, job, job.FirstElement + thread_index, 0u, vertex_class
    );

    const uint instance_state = uint(scene.InstanceStates(view.InstanceStateSlot)[job.InstanceIndex]);
    float4 color = job.Kind == OverlayJobKind::TetWire ? WireBaseColor(scene) :
                                                         scene.ObjectSelectionColor(instance_state, WireBaseColor(scene));
    if (job.Kind == OverlayJobKind::Bounds) {
        color = float4(
            (instance_state & STATE_ACTIVE) != 0u ? float3(scene.Theme.Colors.ObjectActive) :
                                                    float3(scene.Theme.Colors.ObjectSelected),
            1.0f
        );
    }
    if (vertex_class == VCLASS_GROUNDPOINT) color = float4(scene.Theme.Colors.Light);

    uint end_class;
    const float4 end = OverlayJobClipVertex(scene, bindless, pc, job, job.FirstElement + thread_index, 1u, end_class);
    EmitStroke(output, thread_index, scene, clip, end, color, true, job.InstanceIndex + 1u);
}
