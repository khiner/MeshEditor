#pragma once
#include "SurfacePoint.metal"
#include "VertexBounds.metal"

// Sample each incident patch at its own UV and material, then move the shared vertex once.
// Retain the undisplaced neighborhood until every invocation has evaluated its tangent frame.
kernel void Displace(
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    SCENE_ARGS,
    constant BoundsReducePushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    OpPrograms programs [[buffer(BufferIndex_Programs)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const uint2 tile = VertexBoundsTile(bindless, pc, group);
    const BoundsEntry entry = scene.BoundsEntries(pc.BoundsEntrySlot)[tile.x];
    if (!BoundsVertexLive(bindless, entry, tile.y, lane)) return;
    auto draw = scene.BoundsDraw(entry);
    if (!draw.SkinGroups && draw.MorphWeightsOffset == InvalidOffset && entry.Surface == InvalidOffset)
        draw.FirstPositionBlock = draw.FirstNormalBlock = InvalidOffset;
    const uint v = BindlessBuffer(MeshElementBlock, bindless, entry.VertexBlocksSlot)[tile.y].Local * MeshElementBlockSize + lane;
    const ConnectivityView conn{bindless, draw.Connectivity};
    const float3 position = scene.GetLocalPosition(draw, v);
    float3 sum = 0.f;
    uint count = 0u;
    for (const uint2 item : conn.Fan(v)) {
        const uint h = item.x, face = item.y;
        if (face == InvalidOffset) continue;
        ++count;
        const uint material = MeshletFaceMaterialIndex(scene, draw, face);
        const device auto &m = scene.Materials(view.MaterialSlot)[material];
        const float scale = m.DisplacementScale;
        float3 d(m.DisplacementUV, m.Displacement);
        const bool computed = pc.BoundsSlot && BindlessBuffer(MaterialPattern, bindless, view.PatternSlot)[pc.BoundsSlot + material].Program.Index != InvalidOffset;
        if (scale == 0.f || (!computed && all(d == 0.f))) continue;
        const float3 normal = CornerNormal(scene, draw, h, v, face, false, 0.f);
        const uint3 corners(h, conn.Next(h), conn.Previous(h));
        const uint3 vertices(v, conn.VertexOf(corners.y), conn.VertexOf(corners.z));
        if (computed) {
            const auto pattern = BindlessBuffer(MaterialPattern, bindless, view.PatternSlot)[pc.BoundsSlot + material];
            SurfaceSample sample;
            thread auto &p = sample.Point;
            OpStart(p, bindless, pattern.Program, view.PatternFrame, view.PatternTime);
            p.Neighbors = sample.Neighbors;
            p.World = BindlessBuffer(Affine, bindless, view.ModelSlot) + entry.FirstInstance;
            const auto attributes = PatternAttributes(scene, pattern, entry.FirstInstance, draw.AttributeRow, p);
            TriangleSurfacePoint<true>(scene, draw, {corners, vertices, 0.f}, false, 0.f, 0.f, pattern.Program.Needs, attributes, p, sample.Neighbors);
            uint result[3];
            OpRun(programs, bindless, pattern.Program, p, result);
            d = pattern.Words == 1u ? float3(0.f, 0.f, as_type<float>(result[0])) : as_type<float3>(uint3(result[0], result[1], result[2]));
        }
        d *= scale;
        sum += normal * d.z;
        const OpAttributeRef uvs = scene.MeshAttribute(draw, FirstUvColumn);
        if (any(d.xy != 0.f) && Held(uvs)) {
            // Displacement follows U and V up.
            const auto tex = [&](uint c) { return float2(0.f, 1.f) + scene.ImageUv(draw, uvs, c) * float2(1.f, -1.f); };
            const float2 du = tex(corners.y) - tex(h), dv = tex(corners.z) - tex(h);
            const float det = du.x * dv.y - du.y * dv.x;
            if (abs(det) > 1e-12f) {
                const float3 a = scene.GetLocalPosition(draw, vertices.y) - position, b = scene.GetLocalPosition(draw, vertices.z) - position;
                sum += ((a * dv.y - b * du.y) * d.x + (b * du.x - a * dv.x) * d.y) / det;
            }
        }
    }
    device auto *points = reinterpret_cast<device packed_float3 *>(BindlessBufferMutable(uint, bindless, pc.TileMapSlot) + pc.Displacement);
    points[group * MeshElementBlockSize + lane] = packed_float3(position + (count && all(isfinite(sum)) ? sum / float(count) : 0.f));
}
