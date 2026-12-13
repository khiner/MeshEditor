#pragma once
#include "metal/Buffer.h"
#include "metal/PassChain.h"
#include <memory>
#include <vector>

namespace state {
struct Registry;
}
struct GpuBuffers;
struct MeshStore;
struct PBRMaterial;
struct MainPipeline;
struct SceneViewUBO;

struct RayTracingMaterials {
    bool Coverage{}, BlendedTransmission{}, Opaque{};
    bool Traceable{};
    // All casters outside these instances obey the same opaque triangle culling policy.
    std::vector<uint32_t> ComplexCasterSlots;
    bool CullOpaqueBackfaces{};
    bool OpaqueSingleSided{true}, OpaqueDoubleSided{true};
};
RayTracingMaterials RayTracingMaterialUsage(const MeshStore &, const GpuBuffers &, std::span<const PBRMaterial> materials, std::span<const uint8_t> instance_states, bool classify_casters);

// Share mesh acceleration structures, indices and triangle handles across viewport ray scenes.
struct RayGeometryCache;
std::shared_ptr<RayGeometryCache> MakeRayGeometryCache();
// Mark posed positions and, with canonical_geometry, canonical positions on every mesh.
void InvalidateRayPositions(RayGeometryCache &, bool canonical_geometry = false);

// Reference canonical position arenas and derive only indices and hit mappings.
class RayTracingScene {
public:
    RayTracingScene(const mtl::Context &, std::shared_ptr<RayGeometryCache>);
    ~RayTracingScene();
    RayTracingScene(const RayTracingScene &) = delete;
    // Returns the hit instance buffer address for this sample, or zero for an empty scene.
    // Use the link cell bit or the plain bit outside all cells and include the volume bit for volumes.
    uint64_t Build(mtl::PassChain &, const MeshStore &, const GpuBuffers &, const SceneViewUBO &, std::span<const PBRMaterial> materials, std::span<const uint8_t> instance_states, std::span<const uint32_t> link_cells, const state::Registry &, const MainPipeline &);
    void Bind(mtl::Command &, uint64_t hit_instances) const;
    bool HasDeformationHistory() const;
    void BindPreviousPositions(mtl::Command &) const;
    void CapturePositions(mtl::PassChain &, const GpuBuffers &);
    bool PreviousCameraInsideMedium() const;
    uint32_t InstanceCount() const;
    uint64_t Revision() const;
    uint64_t GeometryRevision() const;

private:
    struct Storage;
    std::unique_ptr<Storage> Data;
};
