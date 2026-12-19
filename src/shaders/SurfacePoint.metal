#pragma once
#include "OpCall.metal"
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

inline float HitFootprint(float3 dx, float3 dy, float footprint) { return footprint / max(min(length(dx), length(dy)), 1e-6f); }

// Raster samples use pixel derivatives. Ray samples use barycentric coordinates and a world-space footprint.
// Fetch each requested field once and use the same interpolation for the center and its neighbors.
template<bool Ray>
inline void TriangleSurfacePoint(const thread Scene &scene, DrawData draw, MeshletTriangleCorners triangle, bool coarse, float2 coordinate, float footprint, uint needs, device const OpAttributeRef *attributes, thread OpPoint &p, thread OpPoint *neighbors, thread float2 *texcoords) {
    const auto world = *p.World;
    if (Ray && !(needs & (OpNeedsTexcoords | OpNeedsNeighbors))) footprint = 0.f;
    float4 positions[3];
    SurfaceCorners corners;
    for (uint c = 0u; c < 3u; ++c) {
        const uint corner = triangle.CornerIds[c], vertex_id = triangle.VertexIds[c];
        if (!Ray || footprint > 0 || (needs & OpNeedsPosition)) {
            corners.Position[c] = scene.GetLocalPosition(draw, vertex_id);
            positions[c] = float4(TransformPoint(world, corners.Position[c]), 1.f);
            if constexpr (!Ray) positions[c] = scene.ViewProj() * positions[c];
        }
        if (needs & OpNeedsNormal) corners.Normal[c] = CornerNormal(scene, draw, corner, vertex_id, coarse ? InvalidOffset : scene.CornerFace(draw, corner), coarse, triangle.CoarseNormal);
        if (needs & OpNeedsTangent) corners.Tangent[c] = draw.CornerTangent.Slot != InvalidSlot ? scene.CornerTangent(draw.CornerTangent, corner) : float4(0.0f);
        if (needs & OpNeedsColor) corners.Color[c] = draw.CornerColor.Slot != InvalidSlot ? scene.CornerColor(draw.CornerColor, corner) : float4(1.0f);
    }
    PerspectiveWeights weights;
    if constexpr (Ray) {
        weights = {float3(1.f - coordinate.x - coordinate.y, coordinate), float3(-1, 1, 0), float3(-1, 0, 1)};
        if (footprint > 0) footprint = HitFootprint(positions[1].xyz - positions[0].xyz, positions[2].xyz - positions[0].xyz, footprint);
    } else {
        weights = TriangleWeights(coordinate, positions[0], positions[1], positions[2], float2(scene.View.ViewportSize));
    }
    if (attributes) SurfaceElements(p, scene.B, attributes, triangle.CornerIds, triangle.VertexIds, scene.CornerFace(draw, triangle.CornerIds[0]), weights.Value);
    SurfaceFields(corners, needs, weights.Value, p);
    for (uint s = 0u; s < 4u && (needs & OpNeedsTexcoords); ++s) {
        texcoords[s] = texcoords[4u + s] = texcoords[8u + s] = p.Texcoords[s] = float2(0.0f);
        if (draw.CornerUvs[s].Slot == InvalidSlot) continue;
        const auto uv = [&](uint i) { return scene.CornerUv(draw.CornerUvs[s], triangle.CornerIds[i]); };
        DecodeUv(texcoords[s], texcoords[4u + s], texcoords[8u + s], weights, uv(0), uv(1), uv(2));
        if constexpr (Ray) {
            texcoords[4u + s] *= footprint;
            texcoords[8u + s] *= footprint;
        }
        p.Texcoords[s] = float2(texcoords[s].x, 1.0f - texcoords[s].y);
    }
    if (!(needs & OpNeedsNeighbors)) return;
    for (uint axis = 0u; axis < 2u; ++axis) {
        thread OpPoint &neighbor = neighbors[axis];
        neighbor = p;
        const float3 adjacent = weights.Value + (axis == 0u ? weights.Dx : weights.Dy) * footprint;
        SurfaceFields(corners, needs, adjacent, neighbor);
        if (attributes) {
            for (uint c = 0u; c < 3u; ++c) neighbor.Weights[c] = adjacent[c];
        }
        for (uint s = 0u; s < 4u && (needs & OpNeedsTexcoords); ++s) {
            if (draw.CornerUvs[s].Slot == InvalidSlot) continue;
            const float2 uv = texcoords[s] + texcoords[(axis + 1u) * 4u + s];
            neighbor.Texcoords[s] = float2(uv.x, 1.0f - uv.y);
        }
    }
}

inline void ParticleFields(const thread Scene &scene, DrawData draw, uint v, float t, float3 position, float3 normal, float4 color, device const OpAttributeRef *attributes, thread OpPoint &p, thread OpPoint *neighbors, uint needs, thread float2 *texcoords) {
    const auto world = MeshletWorld(scene, draw);
    p.Position = InverseTransformPoint(world, position);
    p.Normal = normalize(transpose(world.Linear.Unpack()) * normal);
    p.Color = color;
    // Points have no corner UVs. Use the same missing-set values as triangle patterns.
    if (needs & OpNeedsTexcoords)
        for (uint s = 0; s < 4; ++s) texcoords[s] = texcoords[4 + s] = texcoords[8 + s] = p.Texcoords[s] = 0.f;
    const auto span = ReadPoint(scene, draw, v);
    const auto h = span.Position;
    const float u = 1.f - t;
    p.Tangent = float4((h.B - h.A) * (u * u) + (h.C - h.B) * (2.f * t * u) + (h.D - h.C) * (t * t), 1);
    if (attributes) {
        const uint a = span.Basis == PointBasis::Bezier ? span.Stencil.D : span.Stencil.C;
        SurfaceElements(p, scene.B, attributes, uint3(InvalidOffset), uint3(v, a, v), InvalidOffset, float3(u, t, 0));
    }
    if (needs & OpNeedsNeighbors) neighbors[0] = neighbors[1] = p;
}

// Keep the neighbors and coordinate derivatives alive through the indirect call.
struct SurfaceSample {
    OpPoint Point, Neighbors[2];
    float2 Texcoords[12];
};
template<bool Ray, typename Hit>
inline void PrepareSurface(thread SurfaceSample &sample, const thread Scene &scene, MaterialPattern pattern, const thread Hit &hit, float2 coordinate, float footprint) {
    thread auto &p = sample.Point;
    OpStart(p, scene.B, pattern.Program, scene.View.PatternFrame, scene.View.PatternTime);
    p.SurfaceTexcoords = sample.Texcoords;
    p.Neighbors = sample.Neighbors;
    const uint needs = pattern.Program.Needs;
    uint mesh;
    if constexpr (Ray) mesh = hit.Mesh;
    else mesh = hit.Instance.Mesh;
    const auto attributes = PatternAttributes(scene.B, pattern, mesh);
    if (!(needs & (OpNeedsPosition | OpNeedsNormal | OpNeedsTangent | OpNeedsColor | OpNeedsTexcoords)) && !attributes) return;
    const thread auto &draw = hit.Draw;
    p.World = BindlessBuffer(Affine, scene.B, scene.View.ModelSlot) + draw.FirstInstance;
    if (draw.PointData.Slot != InvalidSlot) {
        if constexpr (Ray) {
            const auto surface = RayPointSurface(scene, hit, coordinate);
            ParticleFields(scene, draw, hit.Triangle, coordinate.x, surface.V.WorldPosition, surface.V.WorldNormal, surface.V.VertexColor, attributes, p, sample.Neighbors, needs, sample.Texcoords);
        } else {
            const auto point = TracePoint(scene, draw, hit.Triangle, coordinate);
            ParticleFields(scene, draw, hit.Triangle, point.Parameter, point.Position, point.Normal, point.Color, attributes, p, sample.Neighbors, needs, sample.Texcoords);
        }
        return;
    }
    MeshletTriangleCorners corners{};
    bool coarse = false;
    if constexpr (Ray) {
        for (uint i = 0; i < 3; ++i) {
            const uint corner = hit.Corner(scene, i);
            corners.CornerIds[i] = corner;
            corners.VertexIds[i] = scene.CornerVertex(draw, corner);
        }
    } else {
        coarse = MeshletCoarse(hit.Meshlet);
        corners = ResolveMeshletCorners(scene, draw, hit.Payloads, hit.Meshlet, hit.Triangle, hit.LocalTriangle);
    }
    TriangleSurfacePoint<Ray>(scene, draw, corners, coarse, coordinate, footprint, needs, attributes, p, sample.Neighbors, sample.Texcoords);
}
