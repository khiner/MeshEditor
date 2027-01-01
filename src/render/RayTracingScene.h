#pragma once
#include "metal/PassChain.h"

namespace state {
struct Registry;
}
struct GpuBuffers;
struct MeshStore;
struct PBRMaterial;
struct MainPipeline;
struct SceneViewUBO;
struct SurfaceFrame;

// Share mesh acceleration structures, indices and triangle handles across viewport ray scenes.
struct RayGeometryCache;
std::shared_ptr<RayGeometryCache> MakeRayGeometryCache(mtl::BufferContext &);
// Mark changed position data once per mesh, across viewports and instances.
uint64_t PositionRevision(const RayGeometryCache &);
void InvalidateRayPositions(RayGeometryCache &, uint32_t mesh, bool canonical_geometry = false);

// Reference canonical position arenas and derive only indices and hit mappings.
class RayTracingScene {
public:
    RayTracingScene(const mtl::Context &, std::shared_ptr<RayGeometryCache>);
    ~RayTracingScene();
    RayTracingScene(const RayTracingScene &) = delete;
    // Returns the hit instance buffer address for this sample, or zero for an empty scene.
    // Use the link cell bit or the plain bit outside all cells and include the volume bit for volumes.
    uint64_t Build(mtl::PassChain &, const MeshStore &, const GpuBuffers &, const SceneViewUBO &, std::span<const PBRMaterial> materials, std::span<const uint8_t> instance_states, const state::Registry &, const MainPipeline &, const std::shared_ptr<SurfaceFrame> & = {});
    void Bind(mtl::Command &, uint64_t hit_instances) const;
    bool HasDeformationHistory() const;
    void BindPreviousPositions(mtl::Command &) const;
    void CapturePositions(mtl::PassChain &, const GpuBuffers &);
    void TransformChanged(uint32_t slot);
    // Zero skips the pass. Otherwise reserve a visited bit per volume.
    uint32_t UpdateCameraMedia(const SceneViewUBO &, bool shading_changed);
    bool PreviousCameraInsideMedium() const;
    uint32_t InstanceCount() const;
    // The acceleration structure of an instance's mesh in its pose, in object space, or none for an instance outside the scene.
    MTL::ResourceID StructureOf(uint32_t instance_slot) const;
    uint64_t Revision() const;
    uint64_t GeometryRevision() const;

private:
    struct Storage;
    std::unique_ptr<Storage> Data;
};
