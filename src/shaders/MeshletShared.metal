#pragma once
#include "CompactPresent.metal"

#include "Bindless.metal"
#include "gpu/MeshPrimitiveTopology.h"
#include "gpu/MeshletGeometryEncoding.h"
#include "gpu/MeshletRecord.h"
#include "gpu/PrimitiveRecord.h"

inline uint MeshletBuffer(device const BindlessSet &b, RenderBases bases, uint slot) {
    return !UseSurfaceOverrides || bases.SurfaceSlot == InvalidSlot ? slot : BindlessBuffer(SurfaceStreams, b, bases.SurfaceSlot)->Meshlets;
}
inline uint SpatialBuffer(device const BindlessSet &b, RenderBases bases, uint slot) {
    return !UseSurfaceOverrides || bases.SurfaceSlot == InvalidSlot ? slot : BindlessBuffer(SurfaceStreams, b, bases.SurfaceSlot)->Nodes;
}

// Dense surfaces already use the meshlet's corner and element indices as their handles.
struct MeshletHandles {
    device const uint *Ids;
    uint operator[](uint i) const { return Ids ? Ids[i] : i; }
};
struct MeshletPayloads {
    MeshletHandles TriangleIds, VertexCorners;
    device const MeshletTriangle *LocalTriangles;
};
inline MeshletPayloads ReadMeshletPayloads(device const BindlessSet &b, MeshletPayloadSlots slots, MeshDisplay display, uint topology) {
    if (UseSurfaceOverrides && display.Bases.SurfaceSlot != InvalidSlot) {
        const auto stream = BindlessBuffer(SurfaceStreams, b, display.Bases.SurfaceSlot);
        const auto ids = topology ? BindlessBuffer(uint, b, stream->Corners) : nullptr;
        return {{ids}, {ids}, BindlessBuffer(MeshletTriangle, b, stream->LocalTriangles)};
    }
    const auto bases = display.Payloads;
    return {{BindlessBuffer(uint, b, slots.TriangleIds) + bases.TriangleIds}, {BindlessBuffer(uint, b, slots.VertexCorners) + bases.VertexCorners}, BindlessBuffer(MeshletTriangle, b, slots.LocalTriangles) + bases.LocalTriangles};
}

inline uint MeshletSourceVertex(MeshletPayloads payloads, MeshletRecord meshlet, uint i) {
    return payloads.VertexCorners[meshlet.VertexOffset + i];
}

inline uint MeshletPrimitiveTopology(MeshletRecord meshlet) {
    return meshlet.Topology;
}

inline uint MeshletPrimitiveMaterialIndex(const thread Scene &scene, PrimitiveRecord primitive, uint instance_offset) {
    return scene.SlotMaterial(primitive.PrimitiveMaterialOffset, instance_offset, primitive.PrimitiveIndex);
}

// Use corner handles for triangle vertices and vertex handles elsewhere.
inline uint MeshletVertexId(
    const thread Scene &scene, DrawData draw, uint topology, uint source_vertex
) {
    if (topology != uint(MeshPrimitiveTopology::Triangle)) return source_vertex;
    return scene.CornerVertex(draw, source_vertex);
}

inline Affine MeshletWorld(const thread Scene &scene, DrawData draw) {
    return scene.Model(draw.FirstInstance);
}
