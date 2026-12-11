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
    bool Traceable{}; // An instance draws triangles, which the scene's acceleration structure holds.
    // All casters outside these instances obey the same opaque triangle culling policy.
    std::vector<uint32_t> ComplexCasterSlots;
    bool CullOpaqueBackfaces{};
    bool OpaqueSingleSided{true}, OpaqueDoubleSided{true};
};
RayTracingMaterials RayTracingMaterialUsage(const MeshStore &, const GpuBuffers &, std::span<const PBRMaterial> materials, std::span<const uint8_t> instance_states, bool classify_casters);

// The bottom-level acceleration structures of a registry's meshes, with their index buffers and triangle handles, which the ray scenes of its viewports share.
struct RayGeometryCache;
std::shared_ptr<RayGeometryCache> MakeRayGeometryCache();
// Marks the posed positions changed, and with `canonical_geometry` the canonical positions of every mesh.
void InvalidateRayPositions(RayGeometryCache &, bool canonical_geometry = false);

// Acceleration structures reference canonical position arenas; only indices and hit mappings are derived.
class RayTracingScene {
public:
    RayTracingScene(const mtl::Context &, std::shared_ptr<RayGeometryCache>);
    ~RayTracingScene();
    RayTracingScene(const RayTracingScene &) = delete;
    // Returns the hit instance buffer address for this sample, or zero for an empty scene.
    // Each instance's mask is its link cell bit, or the plain bit outside every cell, with the volume bit for a volume.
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
