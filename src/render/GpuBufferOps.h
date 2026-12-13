#pragma once
#include "mesh/MeshStore.h"
#include "render/GpuBuffers.h"

#include "gpu/PBRMaterial.h"

inline std::span<const uint32_t> InstancePrimitiveMaterials(const MeshStore &meshes, const GpuBuffers &buffers, Range assignments, uint32_t override_offset) {
    if (override_offset != InvalidOffset) return buffers.InstanceMaterials.Get({override_offset, assignments.Count});
    return meshes.Arenas().PrimitiveMaterials.Get(assignments);
}

template<class Visit>
void ForEachTriangleMaterial(const MeshStore &meshes, const GpuBuffers &buffers, const MeshStore::Record &mesh, uint32_t override_offset, Visit visit) {
    const auto assignments = InstancePrimitiveMaterials(meshes, buffers, mesh.PrimitiveMaterials, override_offset);
    meshes.ForEachPrimitive(mesh, [&](ElementHandle, const PrimitiveRecord &primitive) {
        if (primitive.Topology == 0u && primitive.TriangleCount) {
            visit(primitive.PrimitiveIndex < assignments.size() ? assignments[primitive.PrimitiveIndex] : 0u);
        }
    });
}

std::span<const PBRMaterial> GetMaterials(const state::Registry &);
// Updates the posed bounds of the meshlet blocks holding the ascending meshlet addresses, at the owner's meshlet revision.
void UpdatePosedMeshletBlocks(state::Registry &, const MeshStore::Record &owner, std::span<const uint32_t> addresses);

// Instance slots in the arena, in the slot owners and in each shown scene's states, where a slot without an instance holds a zero state and a null owner.
Range AllocateInstances(state::Registry &, uint32_t count);
void FreeInstances(state::Registry &, Range);
void FreeInstances(state::Registry &, std::vector<Range>);
void CopyInstances(state::Registry &, uint32_t src_offset, uint32_t dst_offset, uint32_t count);
// Zeroes the slots' states in each shown scene and clears their owners.
void ClearInstances(state::Registry &, Range);

// The material records the view draws: those of its motion blur pose, or the live ones.
std::span<const PBRMaterial> MaterialsFor(const state::Registry &, const SceneViewUBO &);
// Copies the poses, materials and each shown scene's lights of the scene evaluated at the capture time.
void CaptureRenderPose(const state::Registry &, GpuBuffers::RenderPose &dst, const GpuBuffers::RenderPose *previous = nullptr);
