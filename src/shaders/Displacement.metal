#pragma once
#include "SurfacePoint.metal"
#include "VertexBounds.metal"
#include "gpu/SurfacePatch.h"

inline void AccumulateDisplacement(thread float3 &sum, const thread Scene &scene, OpPrograms programs, DrawData draw, uint patterns, float3 position, uint face, uint3 corners, uint3 vertices) {
    const uint h = corners.x;
    const uint material = MeshletFaceMaterialIndex(scene, draw, face);
    const device auto &m = scene.Materials(scene.View.MaterialSlot)[material];
    const float scale = m.DisplacementScale;
    float3 d(m.DisplacementUV, m.Displacement);
    const bool computed = patterns && BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[patterns + material].Program.Index != InvalidOffset;
    if (scale == 0.f || (!computed && all(d == 0.f))) return;
    const float3 normal = CornerNormal(scene, draw, h, vertices.x, face, false, 0.f);
    if (computed) {
        const auto pattern = BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[patterns + material];
        SurfaceSample sample;
        thread auto &p = sample.Point;
        OpStart(p, scene.B, pattern.Program, scene.View.PatternFrame, scene.View.PatternTime);
        p.Neighbors = sample.Neighbors;
        p.World = BindlessBuffer(Affine, scene.B, scene.View.ModelSlot) + draw.FirstInstance;
        const auto attributes = PatternAttributes(scene, pattern, draw.FirstInstance, draw.AttributeRow, p);
        TriangleSurfacePoint<true>(scene, draw, {corners, vertices, 0.f}, false, 0.f, 0.f, pattern.Program.Needs, attributes, p, sample.Neighbors);
        uint result[3];
        OpRun(programs, scene.B, pattern.Program, p, result);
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

// One invocation per shared lattice vertex evaluates its complete ring, including zero contributions.
// Only the lowest numbered site in each circular list writes the offset.
kernel void SurfaceDisplacement(SCENE_JOB_ARGS(SurfaceDisplace), OpPrograms programs [[buffer(BufferIndex_Programs)]]) {
    JOB_THREAD(pc, i);
    if (i >= pc.Count) return;
    const Scene scene{b, view, theme, workspace};
    if (pc.Grids != InvalidSlot) {
        device auto &owner = BindlessBufferMutable(SurfaceGrid, b, pc.Grids)[pc.FirstPatch];
        if (pc.Sites == InvalidSlot) {
            // No geometry or attributes are read by a spatially uniform program.
            device const auto &m = scene.Materials(scene.View.MaterialSlot)[pc.Material];
            float height = m.Displacement;
            if (pc.Patterns) {
                const auto program = BindlessBuffer(MaterialPattern, b, scene.View.PatternSlot)[pc.Patterns + pc.Material].Program;
                if (program.Index != InvalidOffset) {
                    OpPoint p;
                    OpStart(p, scene.B, program, scene.View.PatternFrame, scene.View.PatternTime);
                    uint result[1];
                    OpRun(programs, scene.B, program, p, result);
                    height = as_type<float>(result[0]);
                }
            }
            height *= m.DisplacementScale;
            owner.Height = isfinite(height) ? height : 0.f;
            return;
        }
        const auto grids = BindlessBuffer(SurfaceGrid, b, pc.Grids);
        const auto patch = BindlessBuffer(uint, b, pc.Sites)[pc.FirstSite + i];
        if (OffsetMethod(grids, patch) == SurfaceMethod::Continuous) return;
    }
    const uint head = pc.FirstSite + i;
    const auto draw = scene.InstanceDraw(pc.Instance);
    const auto links = BindlessBuffer(uint, b, pc.Links);
    uint h = links[head];
    while (h > head) h = links[h];
    if (h != head) return;
    float3 sum = 0.f;
    uint count = 0;
    do {
        const uint first = h & ~3u;
        const uint3 corners(h, first + ((h + 1u) & 3u), first + ((h + 3u) & 3u));
        const uint3 vertices(scene.CornerVertex(draw, h), scene.CornerVertex(draw, corners.y), scene.CornerVertex(draw, corners.z));
        AccumulateDisplacement(sum, scene, programs, draw, pc.Patterns, scene.GetLocalPosition(draw, vertices.x), scene.CornerFace(draw, h), corners, vertices);
        ++count;
        h = links[h];
    } while (h != head);
    const float3 offset = all(isfinite(sum)) ? sum / float(count) : float3(0);
    do {
        device auto &old = BindlessBufferMutable(packed_float3, b, pc.Offsets)[h];
        if (pc.Grids == InvalidSlot) old = packed_float3(offset);
        else if (any(float3(old) != offset)) {
            old = packed_float3(offset);
            // Every chart of the root refers to the same first site.
            const auto sites = BindlessBuffer(uint, b, pc.Sites);
            const auto grids = BindlessBufferMutable(SurfaceGrid, b, pc.Grids);
            device auto &changed = grids[sites[grids[sites[h]].First]].Changed;
            atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint *>(&changed), SurfaceChange::Geometry, memory_order_relaxed);
        }
        h = links[h];
    } while (h != head);
}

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
    auto draw = scene.BoundsDraw(entry);
    const uint v = tile.y * MeshElementBlockSize + lane;
    if (!MaskBit(BindlessBuffer(uint, bindless, entry.VertexLiveSlot), scene.VertexAddress(draw, v))) return;
    if (!draw.SkinGroups && draw.MorphWeightsOffset == InvalidOffset && entry.Surface == InvalidOffset)
        draw.FirstPosition = draw.FirstNormal = InvalidOffset;
    const ConnectivityView conn{bindless, draw.Connectivity};
    const float3 position = scene.GetLocalPosition(draw, v);
    float3 sum = 0.f;
    uint count = 0u;
    for (const uint2 item : conn.Fan(v)) {
        const uint h = item.x, face = item.y;
        if (face == InvalidOffset) continue;
        ++count;
        const uint3 corners(h, conn.Next(h), conn.Previous(h));
        const uint3 vertices(v, conn.VertexOf(corners.y), conn.VertexOf(corners.z));
        AccumulateDisplacement(sum, scene, programs, draw, pc.BoundsSlot, position, face, corners, vertices);
    }
    device auto *points = reinterpret_cast<device packed_float3 *>(BindlessBufferMutable(uint, bindless, pc.TileMapSlot) + pc.Displacement);
    points[group * MeshElementBlockSize + lane] = packed_float3(position + (count && all(isfinite(sum)) ? sum / float(count) : 0.f));
}
