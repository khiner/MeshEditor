#pragma once
#include "OpCall.metal"
#include "RayPatternHits.h"
#include "VisibilityDecode.metal"
#include "gpu/MaterialPattern.h"
#include "gpu/OpPoint.h"

// Return the face material index for finest-level triangles and the primitive material index otherwise.
inline uint SurfaceMaterialIndex(const thread Scene &scene, const thread ResolvedVisibility &resolved) {
    if (MeshletCoarse(resolved.Meshlet) || MeshletPrimitiveTopology(resolved.Meshlet) != uint(MeshPrimitiveTopology::Triangle)) return MeshletPrimitiveMaterialIndex(scene, resolved.Primitive, resolved.Draw.InstanceMaterialOffset);
    return MeshletFaceMaterialIndex(scene, resolved.Draw, scene.TriangleFace(resolved.Draw, resolved.Triangle));
}

// Return null for patterns without named reads and an empty table for records missing from the directory.
inline device const OpAttributeRef *PatternAttributes(device const BindlessSet &b, MaterialPattern pattern, uint mesh) {
    const SlotOffset attributes = pattern.Program.Attributes;
    if (attributes.Slot == InvalidSlot) return nullptr;
    device const uint *directory = OpWords(b, attributes);
    const uint table = mesh < directory[0] && directory[2u + mesh] != InvalidOffset ? directory[2u + mesh] : directory[1];
    return reinterpret_cast<device const OpAttributeRef *>(OpWords(b, SlotOffset{attributes.Slot, table}));
}
// Initialize pattern points with the view's timeline frame and time before supplying surface coordinates and neighbors.
inline void PatternPoint(thread OpPoint &p, device const BindlessSet &b, constant SceneViewUBO &view, MaterialPattern pattern, thread OpPoint *neighbors, thread float2 *texcoords) {
    OpStart(p, b, pattern.Program, view.PatternFrame, view.PatternTime);
    p.SurfaceTexcoords = texcoords;
    p.Neighbors = neighbors;
}
inline void CallPattern(OpPrograms programs, device const BindlessSet &b, MaterialPattern pattern, const thread OpPoint &p, device uint *words) {
    uint out[OpMaxOutputWords];
    OpRun(programs, b, pattern.Program, p, out);
    for (uint c = 0u; c < pattern.Words; ++c) words[c] = out[c];
}
// Offset selected texture sets by one derivative along axis for each neighbor.
inline void NeighborTexcoords(thread OpPoint &neighbor, const thread float2 *texcoords, uint axis, uint sets, uint needs) {
    for (uint s = 0u; s < 4u && (needs & OpNeedsTexcoords); ++s) {
        if (!((sets >> s) & 1u)) continue;
        const float2 uv = texcoords[s] + texcoords[(axis + 1u) * 4u + s];
        neighbor.Texcoords[s] = float2(uv.x, 1.0f - uv.y);
    }
}

// Supply weighted corners, vertices and face for named attribute reads.
inline void SurfaceElements(thread OpPoint &p, device const BindlessSet &b, device const OpAttributeRef *attributes, uint3 corners, uint3 vertices, uint face, float3 weights) {
    p.Buffers = &b.Buffer[0];
    p.Attributes = attributes;
    for (uint c = 0u; c < 3u; ++c) {
        p.Elements[c] = corners[c];
        p.Vertices[c] = vertices[c];
        p.Weights[c] = weights[c];
    }
    p.Vertex = vertices[0];
    p.Face = face;
}

// The point fields a program reads at perspective weights over a triangle's corners, in its object's space.
struct SurfaceCorners {
    float3 Position[3], Normal[3];
    float4 Tangent[3], Color[3];
};
inline void SurfaceFields(const thread SurfaceCorners &corners, uint needs, float3 weights, thread OpPoint &p) {
    if (needs & OpNeedsPosition) p.Position = PerspectiveValue(weights, corners.Position[0], corners.Position[1], corners.Position[2]);
    if (needs & OpNeedsNormal) p.Normal = PerspectiveValue(weights, corners.Normal[0], corners.Normal[1], corners.Normal[2]);
    if (needs & OpNeedsTangent) p.Tangent = PerspectiveValue(weights, corners.Tangent[0], corners.Tangent[1], corners.Tangent[2]);
    if (needs & OpNeedsColor) p.Color = PerspectiveValue(weights, corners.Color[0], corners.Color[1], corners.Color[2]);
}

// Interpolate fields selected by needs with perspective correction at this pixel and the next pixel along each axis.
// Index uvs by corner and texture set with one presence bit per set in sets.
// Store V-down coordinates then x and y derivatives, using zero for missing sets.
// The neighbors share the point's elements, frame, time and image table.
inline void WeightedSurfacePoint(const thread SurfaceCorners &corners, const thread float2 (&uvs)[4][3], uint sets, PerspectiveWeights weights, uint needs, bool attributes, thread OpPoint &p, thread OpPoint *neighbors, thread float2 *texcoords) {
    SurfaceFields(corners, needs, weights.Value, p);
    for (uint s = 0u; s < 4u && (needs & OpNeedsTexcoords); ++s) {
        texcoords[s] = texcoords[4u + s] = texcoords[8u + s] = p.Texcoords[s] = float2(0.0f);
        if (!((sets >> s) & 1u)) continue;
        DecodeUv(texcoords[s], texcoords[4u + s], texcoords[8u + s], weights, uvs[s][0], uvs[s][1], uvs[s][2]);
        p.Texcoords[s] = float2(texcoords[s].x, 1.0f - texcoords[s].y);
    }
    if (!(needs & OpNeedsNeighbors)) return;
    for (uint axis = 0u; axis < 2u; ++axis) {
        thread OpPoint &neighbor = neighbors[axis];
        neighbor = p;
        const float3 adjacent = weights.Value + (axis == 0u ? weights.Dx : weights.Dy);
        SurfaceFields(corners, needs, adjacent, neighbor);
        if (attributes) {
            for (uint c = 0u; c < 3u; ++c) neighbor.Weights[c] = adjacent[c];
        }
        NeighborTexcoords(neighbor, texcoords, axis, sets, needs);
    }
}

inline void ParticleFields(const thread Scene &scene, DrawData draw, uint v, float t, float3 position, float3 normal, float4 color, device const OpAttributeRef *attributes, thread OpPoint &p, thread OpPoint *neighbors) {
    const auto world = MeshletWorld(scene, draw);
    p.Position = InverseTransformPoint(world, position);
    p.Normal = normalize(transpose(world.Linear.Unpack()) * normal);
    p.Color = color;
    const auto span = ReadPoint(scene, draw, v);
    const auto h = span.Position;
    const float u = 1.f - t;
    p.Tangent = float4((h.B - h.A) * (u * u) + (h.C - h.B) * (2.f * t * u) + (h.D - h.C) * (t * t), 1);
    if (attributes) {
        const uint a = span.Basis == PointBasis::Bezier ? span.Stencil.D : span.Stencil.C;
        SurfaceElements(p, scene.B, attributes, uint3(InvalidOffset), uint3(v, a, v), InvalidOffset, float3(u, t, 0));
    }
    if (neighbors) neighbors[0] = neighbors[1] = p;
}

// Populate visible fields selected by needs and the next pixel along each axis.
// Use decoded V-down coordinates followed by x and y derivatives.
// Include weighted corners for named attribute reads.
inline void PixelSurfacePoint(const thread Scene &scene, const thread ResolvedVisibility &resolved, float2 pixel, uint needs, device const OpAttributeRef *attributes, thread OpPoint &p, thread OpPoint *neighbors, thread float2 *texcoords) {
    if (!(needs & (OpNeedsPosition | OpNeedsNormal | OpNeedsTangent | OpNeedsColor | OpNeedsTexcoords)) && !attributes) return;
    const DrawData draw = resolved.Draw;
    p.World = BindlessBuffer(Affine, scene.B, scene.View.ModelSlot) + draw.FirstInstance;
    if (draw.PointData.Slot != InvalidSlot) {
        const auto hit = TracePoint(scene, draw, resolved.Triangle, pixel);
        ParticleFields(scene, draw, resolved.Triangle, hit.Parameter, hit.Position, hit.Normal, hit.Color, attributes, p, neighbors);
        return;
    }
    const MeshletRecord meshlet = resolved.Meshlet;
    const bool coarse = MeshletCoarse(meshlet);
    const MeshletTriangleCorners triangle = ResolveMeshletCorners(scene, draw, resolved.Payloads, meshlet, resolved.Triangle, resolved.LocalTriangle);
    const Affine world = MeshletWorld(scene, draw);
    uint sets = 0u;
    for (uint s = 0u; s < 4u; ++s) sets |= uint(draw.CornerUvs[s].Slot != InvalidSlot) << s;
    float4 clip[3];
    float2 uvs[4][3];
    SurfaceCorners corners;
    for (uint c = 0u; c < 3u; ++c) {
        const uint corner = triangle.CornerIds[c], vertex_id = triangle.VertexIds[c];
        clip[c] = MeshletPosition(scene, draw, world, vertex_id);
        for (uint s = 0u; s < 4u && (needs & OpNeedsTexcoords); ++s) uvs[s][c] = (sets >> s) & 1u ? scene.CornerUv(draw.CornerUvs[s], corner) : float2(0);
        if (needs & OpNeedsPosition) corners.Position[c] = scene.GetLocalPosition(draw, vertex_id);
        if (needs & OpNeedsNormal) corners.Normal[c] = CornerNormal(scene, draw, corner, vertex_id, coarse ? InvalidOffset : scene.CornerFace(draw, corner), coarse, triangle.CoarseNormal);
        if (needs & OpNeedsTangent) corners.Tangent[c] = draw.CornerTangent.Slot != InvalidSlot ? scene.CornerTangent(draw.CornerTangent, corner) : float4(0.0f);
        if (needs & OpNeedsColor) corners.Color[c] = draw.CornerColor.Slot != InvalidSlot ? scene.CornerColor(draw.CornerColor, corner) : float4(1.0f);
    }
    const PerspectiveWeights weights = TriangleWeights(pixel, clip[0], clip[1], clip[2], float2(scene.View.ViewportSize));
    if (attributes) SurfaceElements(p, scene.B, attributes, triangle.CornerIds, triangle.VertexIds, scene.CornerFace(draw, triangle.CornerIds[0]), weights.Value);
    WeightedSurfacePoint(corners, uvs, sets, weights, needs, attributes != nullptr, p, neighbors, texcoords);
}

// Evaluate fields selected by needs in object space at the hit instance, primitive and barycentric coordinates.
// Offset texture neighbors by one ray footprint along the surface derivatives for filtering.
// `texcoords` takes each set's coordinates with V down, then their derivatives toward each neighbor.
// Include weighted corners for named attribute reads.
inline void HitSurfacePoint(const thread Scene &scene, const thread RayGeometry &geometry, uint4 hit, float ray_footprint, uint needs, device const OpAttributeRef *attributes, thread OpPoint &p, thread OpPoint *neighbors, thread float2 *texcoords) {
    if (!(needs & (OpNeedsPosition | OpNeedsNormal | OpNeedsTangent | OpNeedsColor | OpNeedsTexcoords)) && !attributes) return;
    const RayTriangle triangle = ResolveRayTriangle(scene, geometry, hit.x, hit.y);
    const DrawData draw = triangle.Draw;
    p.World = BindlessBuffer(Affine, scene.B, scene.View.ModelSlot) + draw.FirstInstance;
    const float2 barycentric = as_type<float2>(hit.zw);
    if (draw.PointData.Slot != InvalidSlot) {
        const auto surface = RayPointSurface(scene, triangle, barycentric);
        ParticleFields(scene, draw, triangle.Triangle, barycentric.x, surface.V.WorldPosition, surface.V.WorldNormal, surface.V.VertexColor, attributes, p, neighbors);
        return;
    }
    SurfaceCorners corners;
    uint3 corner_ids, vertex_ids;
    for (uint c = 0u; c < 3u; ++c) {
        const uint corner = TriangleCornerHandle(scene.B, draw.TriangleSlot, draw.Connectivity, triangle.Triangle, c), vertex_id = scene.CornerVertex(draw, corner);
        corner_ids[c] = corner;
        vertex_ids[c] = vertex_id;
        if (needs & OpNeedsPosition) corners.Position[c] = scene.GetLocalPosition(draw, vertex_id);
        if (needs & OpNeedsNormal) corners.Normal[c] = CornerNormal(scene, draw, corner, vertex_id, scene.CornerFace(draw, corner), false, float3(0.0f));
        if (needs & OpNeedsTangent) corners.Tangent[c] = draw.CornerTangent.Slot != InvalidSlot ? scene.CornerTangent(draw.CornerTangent, corner) : float4(0.0f);
        if (needs & OpNeedsColor) corners.Color[c] = draw.CornerColor.Slot != InvalidSlot ? scene.CornerColor(draw.CornerColor, corner) : float4(1.0f);
    }
    SurfaceFields(corners, needs, float3(1.0f - barycentric.x - barycentric.y, barycentric), p);
    if (attributes) SurfaceElements(p, scene.B, attributes, corner_ids, vertex_ids, scene.CornerFace(draw, corner_ids[0]), float3(1.0f - barycentric.x - barycentric.y, barycentric));
    if (!(needs & (OpNeedsTexcoords | OpNeedsNeighbors))) return;
    // Sample material textures with the decoded surface coordinates and derivatives.
    const DecodedSurface surface = DecodeRaySurface(scene, geometry, hit.x, hit.y, barycentric);
    const float footprint = HitFootprint(surface, ray_footprint);
    const float2 sets[4]{surface.V.TexCoord0, surface.V.TexCoord1, surface.V.TexCoord2, surface.V.TexCoord3};
    for (uint s = 0u; s < 4u && (needs & OpNeedsTexcoords); ++s) {
        texcoords[s] = sets[s];
        texcoords[4u + s] = surface.UvDx[s] * footprint;
        texcoords[8u + s] = surface.UvDy[s] * footprint;
        p.Texcoords[s] = float2(sets[s].x, 1.0f - sets[s].y);
    }
    if (!(needs & OpNeedsNeighbors)) return;
    for (uint axis = 0u; axis < 2u; ++axis) {
        thread OpPoint &neighbor = neighbors[axis];
        neighbor = p;
        if (needs & OpNeedsPosition) neighbor.Position = p.Position + (corners.Position[axis + 1u] - corners.Position[0]) * footprint;
        if (attributes) {
            neighbor.Weights[0] -= footprint;
            neighbor.Weights[axis + 1u] += footprint;
        }
        NeighborTexcoords(neighbor, texcoords, axis, 0xFu, needs);
    }
}
