#pragma once
#include "mesh/MeshStore.h"
#include "render/GpuBuffers.h"

#include "gpu/PBRMaterial.h"

// Mesh defaults are shared. Each override belongs to one instance.
template<class T>
struct MeshMaterialCache {
    explicit MeshMaterialCache(const MeshStore &meshes) : Defaults(meshes.Render().MeshRecords.Buffer.Count<MeshRecord>()) {}
    T Get(const InstanceRecord &instance, auto &&evaluate) {
        if (instance.MaterialOffset != InvalidOffset) return evaluate();
        auto &entry = Defaults[instance.Mesh];
        if (!entry) entry = evaluate();
        return *entry;
    }
    std::vector<std::optional<T>> Defaults;
};

inline bool Traceable(const MeshStore &meshes, const MeshStore::Record &mesh) {
    if (!mesh.TriangleCount && !(mesh.PointData.Count && meshes.Arenas().Vertices.Count(mesh.Vertices))) return false;
    const auto flags = meshes.Arenas().Render.MeshRecords.Get({mesh.StoreId, 1u})[0].Display.Flags;
    constexpr auto cage = uint32_t(MeshletInstanceFlag::OverlayOnly) | uint32_t(MeshletInstanceFlag::Surface);
    return (flags & cage) != cage;
}

inline std::span<const uint32_t> InstancePrimitiveMaterials(const MeshStore &meshes, const GpuBuffers &buffers, Range assignments, uint32_t override_offset) {
    if (override_offset != InvalidOffset) return buffers.InstanceMaterials.Get({override_offset, assignments.Count});
    return meshes.Arenas().PrimitiveMaterials.Get(assignments);
}

template<class Visit>
void ForEachTriangleMaterial(const MeshStore &meshes, const GpuBuffers &buffers, const MeshStore::Record &mesh, uint32_t override_offset, Visit visit) {
    const auto assignments = InstancePrimitiveMaterials(meshes, buffers, mesh.PrimitiveMaterials, override_offset);
    meshes.ForEachPrimitive(mesh, [&](ElementHandle, const PrimitiveRecord &primitive) {
        if ((primitive.Topology == 0u || mesh.PointData.Count) && primitive.TriangleCount) {
            visit(primitive.PrimitiveIndex < assignments.size() ? assignments[primitive.PrimitiveIndex] : 0u);
        }
    });
}

std::span<const PBRMaterial> GetMaterials(const state::Registry &);
// Update posed bounds by block at the owner's meshlet revision from ascending meshlet addresses.
void UpdatePosedMeshletBlocks(state::Registry &, const MeshStore::Record &owner, std::span<const uint32_t> addresses);

// Keep arena slots, owners and shown scene states in sync.
Range AllocateInstances(state::Registry &, uint32_t count);
void FreeInstances(state::Registry &, Range);
void FreeInstances(state::Registry &, std::vector<Range>);
void CopyInstances(state::Registry &, uint32_t src_offset, uint32_t dst_offset, uint32_t count);
// Zeroes the slots' states in each shown scene and clears their owners.
void ClearInstances(state::Registry &, Range);

// The material records the view draws: those of its motion blur pose, or the live ones.
std::span<const PBRMaterial> MaterialsFor(const state::Registry &, const SceneViewUBO &);
// Share unchanged buffers between shutter samples. Geometry evaluation needs its own writable transforms.
void CaptureRenderPose(const state::Registry &, GpuBuffers::RenderPose &dst, const GpuBuffers::RenderPose *previous, bool edit_transforms);
