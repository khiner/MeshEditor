#pragma once
#include "EditSelection.metal"
#include "MeshletShared.metal"
#include "gpu/CornerClassMode.h"
#include "gpu/MeshletDrawPushConstants.h"
#include "gpu/MeshletRouteState.h"
#include "gpu/VisibleMeshlet.h"

struct MeshletWork {
    InstanceRecord Instance;
    MeshletRecord Meshlet;
    PrimitiveRecord Primitive;
    DrawData Draw;
    SlotOffset AuxIndices; // The mesh's bone adjacency and ring index run
    MeshletPayloads Payloads;
    uint VisibleIndex, MeshletAddress;
    bool Valid;
};

inline MeshletWork ResolveMeshletWork(
    const thread Scene &scene, constant MeshletDrawPushConstants &pc, uint group_index, bool canonical_opaque = false
) {
    device const BindlessSet &bindless = scene.B;
    const MeshletRouteState routes = BindlessBuffer(MeshletRouteState, bindless, pc.RouteStateSlot)[0];
    const uint visible_index = routes.Offsets[pc.Route] + pc.VisibleOffset + group_index;
    const VisibleMeshlet work = BindlessBuffer(VisibleMeshlet, bindless, pc.VisibleMeshletSlot)[visible_index];
    const uint instance_slot = BindlessBuffer(uint, bindless, pc.InstanceMapSlot)[work.Instance];
    const InstanceRecord instance = scene.Instance(instance_slot);
    const MeshRecord mesh = scene.Mesh(work.Mesh);
    // The opaque scene pass has no instance filter. Its meshlet address is
    // independent of the mesh record, so both reads can start together.
    auto display = mesh.Display;
    if (canonical_opaque) display.Bases.SurfaceSlot = InvalidSlot;
    else {
        const uint flags = InstanceFlags(display.Flags, display.PrimaryEditInstanceIndex, instance_slot, uint(scene.InstanceStates(scene.View.InstanceStateSlot)[instance_slot]));
        if ((flags & pc.RequiredInstanceFlags) != pc.RequiredInstanceFlags)
            return {.Instance = instance, .VisibleIndex = visible_index, .MeshletAddress = work.MeshletAddress};
    }
    const MeshletRecord meshlet = BindlessBuffer(MeshletRecord, bindless, MeshletBuffer(bindless, display.Bases, pc.MeshletSlot))[work.MeshletAddress];
    const PrimitiveRecord primitive = BindlessBuffer(PrimitiveRecord, bindless, pc.PrimitiveSlot)[work.PrimitiveAddress];
    return {
        .Instance = instance,
        .Meshlet = meshlet,
        .Primitive = primitive,
        .Draw = ComposeDraw(mesh, instance, instance_slot, meshlet.Topology),
        .AuxIndices = mesh.AuxIndices,
        .Payloads = ReadMeshletPayloads(bindless, pc.Payloads, display, meshlet.Topology),
        .VisibleIndex = visible_index,
        .MeshletAddress = work.MeshletAddress,
        .Valid = true,
    };
}

struct MeshletFaceValues {
    float3 FlatWorldNormal;
    uint FaceOverlayFlags, MaterialIndex;
    float WorldScale;
    uint ElementId;
};

// Coarse triangles omit source triangle and face identities.
inline bool MeshletCoarse(MeshletRecord meshlet) { return meshlet.RefinedGroup != InvalidOffset; }

// Apply edit visibility masks only to finest elements.
inline bool MeshletElementHidden(const thread Scene &scene, const thread MeshletWork &work, constant MeshletDrawPushConstants &pc, uint element) {
    if (scene.View.InteractionMode != InteractionMode::Edit || MeshletCoarse(work.Meshlet)) return false;
    const uint handle = work.Payloads.TriangleIds[work.Meshlet.TriangleOffset + element];
    const uint topology = MeshletPrimitiveTopology(work.Meshlet);
    if (topology == uint(MeshPrimitiveTopology::Triangle)) return EditElementHidden(scene, work.Draw, Element::Face, scene.TriangleFace(work.Draw, handle));
    return EditElementHidden(scene, work.Draw, topology == uint(MeshPrimitiveTopology::Line) ? Element::Edge : Element::Vertex, handle);
}

inline uint3 MeshletCornerIds(
    device const BindlessSet &bindless, MeshletPayloads payloads,
    MeshletRecord meshlet, DrawData draw, uint triangle, uint local_triangle
) {
    if (!MeshletCoarse(meshlet)) return uint3(BindlessBuffer(packed_uint3, bindless, draw.TriangleSlot)[draw.Connectivity.Bases.Triangles + triangle]);
    const MeshletTriangle local = payloads.LocalTriangles[meshlet.LocalTriangleOffset + local_triangle];
    uint3 corners;
    for (uint c = 0u; c < 3u; ++c) corners[c] = MeshletSourceVertex(payloads, meshlet, uint(local[c] & uint(MeshletGeometryEncoding::LocalIndexMask)));
    return corners;
}

// Returns a coarse triangle's mesh-local face normal under source-geometry winding.
inline float3 MeshletCoarseNormal(const thread Scene &scene, DrawData draw, uint3 vertex_ids) {
    const float3 p0 = scene.GetLocalPosition(draw, vertex_ids.x);
    return NormalizeOrZero(cross(
        scene.GetLocalPosition(draw, vertex_ids.y) - p0, scene.GetLocalPosition(draw, vertex_ids.z) - p0
    ));
}

struct MeshletTriangleCorners {
    uint3 CornerIds;
    uint3 VertexIds;
    float3 CoarseNormal;
};

inline MeshletTriangleCorners ResolveMeshletCorners(
    const thread Scene &scene, DrawData draw, MeshletPayloads payloads,
    MeshletRecord meshlet, uint triangle, uint local_triangle
) {
    const uint3 corner_ids = MeshletCornerIds(scene.B, payloads, meshlet, draw, triangle, local_triangle);
    const uint3 vertex_ids{
        scene.CornerVertex(draw, corner_ids.x),
        scene.CornerVertex(draw, corner_ids.y),
        scene.CornerVertex(draw, corner_ids.z),
    };
    return {.CornerIds = corner_ids, .VertexIds = vertex_ids, .CoarseNormal = MeshletCoarse(meshlet) ? MeshletCoarseNormal(scene, draw, vertex_ids) : float3(0.0f)};
}

inline MeshletFaceValues MeshletCoarseFace(
    const thread Scene &scene, PrimitiveRecord primitive, InstanceRecord instance, DrawData draw, Affine world
) {
    const float3 scale = AxisScale(world);
    return {
        float3(0.0f),
        0u,
        MeshletPrimitiveMaterialIndex(scene, primitive, draw.InstanceMaterialOffset),
        (abs(scale.x) + abs(scale.y) + abs(scale.z)) / 3.0f,
        0u,
    };
}

inline uint MeshletFaceMaterialIndex(
    const thread Scene &scene, DrawData draw, uint face_id
) {
    if (face_id == InvalidOffset) return 0u;
    const uint primitive_index = scene.ElementPrimitive(draw.ElementPrimitives, face_id);
    return scene.SlotMaterial(draw.PrimitiveMaterialOffset, draw.InstanceMaterialOffset, primitive_index);
}

inline MeshletFaceValues MeshletFace(
    const thread Scene &scene, DrawData draw, PrimitiveRecord primitive,
    Affine world, uint triangle, bool flat_face
) {
    const uint face_id = scene.TriangleFace(draw, triangle);
    const uint element_state = scene.View.InteractionMode == InteractionMode::Edit && face_id != InvalidOffset ?
        EditFaceState(scene, draw, face_id) :
        0u;
    const uint material_index = draw.CornerClassMode == uint(CornerClassMode::Sampled) ?
        MeshletPrimitiveMaterialIndex(scene, primitive, draw.InstanceMaterialOffset) : MeshletFaceMaterialIndex(scene, draw, face_id);
    float3 flat_world_normal = float3(0.0f);
    if (flat_face) flat_world_normal = TransformNormal(world, scene.GetFaceNormal(draw, face_id));
    const float3 scale = AxisScale(world);
    return {
        flat_world_normal,
        ((element_state & STATE_SELECTED) != 0u ? 1u : 0u) |
            ((element_state & STATE_ACTIVE) != 0u ? 2u : 0u) | (flat_face ? 4u : 0u),
        material_index,
        (abs(scale.x) + abs(scale.y) + abs(scale.z)) / 3.0f,
        scene.FacePickId(draw, face_id),
    };
}
