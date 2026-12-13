#pragma once

#include "gpu/BoundsEntry.h"
#include "gpu/InstanceRecord.h"
#include "gpu/LightRecord.h"
#include "gpu/LodFrontierBlockState.h"
#include "gpu/LodFrontierEntry.h"
#include "gpu/LodFrontierState.h"
#include "gpu/MeshDispatchArgs.h"
#include "gpu/MeshletCullBlockState.h"
#include "gpu/MeshletInstanceFlag.h"
#include "gpu/MeshletRouteState.h"
#include "gpu/MeshletWorkRange.h"
#include "gpu/MeshletWorkState.h"
#include "gpu/NormalDeriveEntry.h"
#include "gpu/OverlayJob.h"
#include "gpu/PBRMaterial.h"
#include "gpu/PbrFeature.h"
#include "gpu/SceneViewUBO.h"
#include "gpu/Transform.h"
#include "gpu/ViewportTheme.h"
#include "gpu/VisibleMeshlet.h"
#include "metal/Image.h"
#include "render/PoseAttributeStore.h"
#include "render/RenderSchema.h"
#include "render/VertexBoundsStore.h"

struct RayGeometryCache;

// An mtl::Gpu resource: the EEVEE lookup tables of res/eevee/utility.bin.
struct EeveeLut {
    explicit EeveeLut(const mtl::Context &);
    mtl::Texture Texture;
};

// The material records, one PBRMaterial per record index.
// A registry owns its records, or borrows those of the registry whose materials it draws.
struct MaterialRecords : mtl::Buffer {
    using mtl::Buffer::Buffer;
};
void Reset(MaterialRecords &, state::Registry &);

// Derived: the per-scene bytes of a scene some viewport shows, on the scene entity.
struct SceneBuffers {
    // One state byte per instance slot: the instance's base state, with the hidden bit also set when the instance is outside the scene.
    // A slot without an instance holds zero, so a pass over every slot skips it.
    mtl::Buffer States;
    // The scene's lights that draw.
    mtl::Buffer Lights;
    // The link cell bit of each instance slot, empty when no light of the scene has a link.
    mtl::Buffer Links;
    uint32_t EnvironmentShadowCells{}; // The link cells the environment's shadow link excludes
    std::vector<std::string> UnlinkedCollections; // The links past the cell capacity, which act as if unlinked
    // The PbrFeature bits of the lobes that the materials of the scene's shown instances make live, by their records and their computed inputs.
    // Patterns is among them when a drawn material computes inputs.
    PbrFeatureMask MaterialFeatures{};
};

// Per-instance GPU data behind one RangeAllocator, so every buffer shares the same instance offsets.
// The instance operations in GpuBufferOps.h allocate, free and move slots here, in the slot owners and in each shown scene's states together.
struct InstanceArena {
    InstanceArena(mtl::BufferContext &ctx);

    const AABB &GetBounds(uint32_t index) const { return reinterpret_cast<const AABB *>(BoundsBuffer.Contents().data())[index]; }
    std::span<AABB> GetMutableBounds(Range range) const { return BoundsBuffer.GetMutableSpan<AABB>(range); }
    std::span<Transform> GetMutableTransforms() const {
        const auto mapped = TransformBuffer.GetMutableRange(0, TransformBuffer.UsedSize);
        return {reinterpret_cast<Transform *>(mapped.data()), mapped.size() / sizeof(Transform)};
    }

    // Zeroes the used sizes and the allocator and keeps the GPU allocations for reuse.
    void Reset();

    mtl::Buffer TransformBuffer, BoundsBuffer, RecordBuffer;
    // The entity whose render instance holds each slot, or null for a slot without an instance.
    std::vector<state::Entity> Owners;
    RangeAllocator Allocator;
};

// A cull owns only the list and indirect arguments consumed by later draws.
struct MeshletCullOutput {
    explicit MeshletCullOutput(mtl::BufferContext &ctx)
        : Visible{ctx, 0},
          Routes{ctx, sizeof(MeshletRouteState)},
          DispatchArgs{ctx, 0} {}

    mtl::Buffer Visible, Routes, DispatchArgs;
    uint32_t ChunkCount{};
};

struct RenderArenas;

struct GpuBuffers {
    static constexpr uint32_t MaxSelectableObjects{1u << 20};
    // Motion-blur steps use separate dynamic view-UBO offsets in one submission.
    static constexpr uint32_t MaxBlurSteps{64};

    // Metal requires aligned dynamic buffer offsets.
    static constexpr uint64_t ViewUboAlignment{256};
    static constexpr uint64_t ViewUboStride() {
        return (sizeof(::SceneViewUBO) + ViewUboAlignment - 1) / ViewUboAlignment * ViewUboAlignment;
    }

    GpuBuffers(mtl::BufferContext &ctx, const mtl::Texture &eevee_lut);
    const RenderArenas *Render{};

    mtl::BufferContext &Ctx; // The buffer context of the registry's bindless set.
    const mtl::Texture &EeveeLut;

    // Every instance slot in drawing order, by descending object ID, so coplanar ties resolve the same way across loads.
    mtl::Buffer GpuInstanceSlots;
    BufferArena<mat4> ArmatureDeformBuffer{Ctx};
    BufferArena<float> MorphWeightBuffer{Ctx};
    InstanceArena Instances;
    BufferArena<uint32_t> InstanceMaterials{Ctx};
    // The scenes holding SceneBuffers at the last sync of the shown scenes.
    uint32_t ShownSceneCount{};

    mtl::Buffer MeshletWorkRanges, MeshletWorkBlocks, MeshletWorkState, MeshletWorkDispatchArgs;
    std::array<mtl::Buffer, 2> LodFrontiers;
    mtl::Buffer LodFrontierStates, LodFrontierBlockStates, LodExpandArgs;
    MeshletCullOutput SceneCull{Ctx}, EditCull{Ctx};
    mtl::Buffer MeshletClassifications, MeshletCullBlocks;
    MeshletCullOutput SilhouetteCull{Ctx};
    mtl::Buffer OverlayJobs, OverlayJobBlocks, VisibleOverlayJobs, OverlayJobDispatchArgs;
    uint64_t LodNodeCount{0};
    uint64_t MeshletInstanceCount{0};
    uint32_t MeshletLodDepth{0};
    // The tallied meshes drawing meshlets of each render topology, by topology bit: triangles, lines, points.
    std::array<uint32_t, 3> TopologyMeshes{};
    uint32_t SharpEditMeshes{0};
    bool DrawsNonTriangles() const { return TopologyMeshes[1] != 0u || TopologyMeshes[2] != 0u; }

    struct MeshletFlagWork {
        uint64_t Nodes{0}, Meshlets{0};
    };
    // One entry per MeshletInstanceFlag bit, indexed by that bit's position.
    static constexpr size_t MeshletInstanceFlagCount = std::bit_width(uint32_t(MeshletInstanceFlag::VertexNormal));
    std::array<MeshletFlagWork, MeshletInstanceFlagCount> MeshletFlagWorkByBit{};

    MeshletFlagWork &FlagWork(uint32_t flag) { return MeshletFlagWorkByBit[std::countr_zero(flag)]; }
    const MeshletFlagWork &FlagWork(uint32_t flag) const { return MeshletFlagWorkByBit[std::countr_zero(flag)]; }
    // A tally counts Silhouette over its outlined instances and every other counted flag over its drawn instances.
    static constexpr uint32_t CountedMeshletFlags = ((1u << MeshletInstanceFlagCount) - 1u) &
        ~(uint32_t(MeshletInstanceFlag::Silhouette) | uint32_t(MeshletInstanceFlag::LodPinFinest) | uint32_t(MeshletInstanceFlag::VertexNormal) |
          uint32_t(MeshletInstanceFlag::OverlayOnly) | uint32_t(MeshletInstanceFlag::SilhouetteEligible));
    // Outlined counts the mesh's instances that take the Silhouette flag.
    struct MeshFlagTally {
        uint32_t Flags{0}, Instances{0}, Outlined{0}, Nodes{0}, Meshlets{0}, Depth{0}, Topologies{0};
        bool SharpEdges{};
    };
    // Each mesh record's tally, by store id.
    std::vector<MeshFlagTally> FlagTallies;
    void Retally(uint32_t store_id, MeshFlagTally tally);

    static constexpr uint32_t MeshletDispatchChunkSize{65'535};
    static constexpr uint32_t MeshletCullBlockSize{1024};
    static constexpr uint32_t MeshletRouteCount{uint32_t(MeshletRoute::Count)};
    static constexpr uint32_t OverlayJobBlockSize{256};

    std::span<OverlayJob> ResizeOverlayJobs(uint32_t count);

    void EnsureMeshletVisibilityCapacity(
        MeshletCullOutput &, uint64_t visible_count, uint64_t work_node_count, uint64_t work_meshlet_count
    );

    struct RenderPose {
        RenderPose(mtl::BufferContext &ctx)
            : Transforms(ctx, 0),
              ArmatureDeform(ctx, 0),
              MorphWeights(ctx, 0) {}

        mtl::Buffer Transforms, ArmatureDeform, MorphWeights;
        std::shared_ptr<mtl::Buffer> Materials;
        // Each shown scene's lights.
        std::vector<std::pair<state::Entity, mtl::Buffer>> Lights;

        // The lights of a scene shown at the capture.
        const mtl::Buffer &LightsOf(state::Entity scene) const { return std::ranges::find(Lights, scene, &std::pair<state::Entity, mtl::Buffer>::first)->second; }
        void ApplyTo(::SceneViewUBO &view, state::Entity scene) const {
            view.ModelSlotOverride = Transforms.Slot;
            view.ArmatureDeformSlot = ArmatureDeform.Slot;
            view.MorphWeightsSlot = MorphWeights.Slot;
            view.LightSlot = LightsOf(scene).Slot;
            view.MaterialSlot = Materials->Slot;
        }
    };

    std::vector<RenderPose> BlurPoses;
    static constexpr uint32_t SceneViewUboOffset(uint32_t instance) { return uint32_t(ViewUboStride() * instance); }
    // Each canonical view has separate jittered and opaque-layer uniforms.
    static constexpr uint32_t RayViewUboOffset(uint32_t instance) { return SceneViewUboOffset(MaxBlurSteps + 1u + 2u * instance); }
    static constexpr uint32_t RayViewUboBytes() { return SceneViewUboOffset(3u * (MaxBlurSteps + 1u)); }

    const RenderPose *RenderPoseFor(const ::SceneViewUBO &) const;
    // Each geometry graph's op values, in the block its OpValueBlock holds.
    BufferArena<uint32_t> OpValues{Ctx};

    mtl::Buffer ViewportThemeUBO;

    // One entry per run of mesh instance slots sharing a deform state, in each laid-out mesh's range.
    BufferArena<BoundsEntry> BoundsReduceEntries{Ctx};
    VertexBoundsStore VertexBounds{Ctx};
    PoseAttributeStore<vec3> PosedPositions{Ctx};
    // Local-space posed meshlet AABBs.
    PoseAttributeStore<AABB> PosedMeshletBounds{Ctx};
    // One entry per posed bounds entry whose normals derive, in each laid-out mesh's range.
    BufferArena<NormalDeriveEntry> NormalDeriveEntries{Ctx};
    BufferArena<uint32_t> PreludeTiles{Ctx};
    // Derived normals keyed by canonical vertex, sector record, and face, respectively.
    PoseAttributeStore<vec3> PosedVertexNormals{Ctx};
    PoseAttributeStore<vec3> PosedSectors{Ctx};
    PoseAttributeStore<vec3> PosedFaceNormals{Ctx};
    PoseAttributeStore<vec3> PosedMorphNormalDeltas{Ctx};
    // Bounds tiles hold entry and node keys, and derive tiles hold entry and block keys with face blocks first.
    mtl::Buffer SparseBoundsTiles{Ctx, 0}, SparseDeriveTiles{Ctx, 0}, SparsePosedMeshletBoundsJobs{Ctx, 0};

    // Visibility IDs index the visible list and require matching cull and raster generations for decoding.
    uint32_t MeshletVisibleGeneration{0};
    uint32_t VisibilityGeneration{InvalidOffset};

    mtl::Buffer ObjectPickKeys, ObjectPickSeenBitset, ObjectBoxBitset;
    uint32_t ObjectPickEpochTag{}; // Zero clears the persistent keys before the first pick and after wraparound.
    mtl::Buffer ElementPickKey, ElementPickId;
    BufferArena<uint32_t> GeometryWork{Ctx};
    mtl::Buffer WireCoverageBuffer{Ctx, 0};
    // The bottom-level ray tracing structures of the registry's meshes, with their index buffers and triangle handles, which the ray scenes of its viewports share.
    std::shared_ptr<RayGeometryCache> RayGeometry;
};

// Resets every per-scene arena, table, and tally to the scene-load baseline, keeping the GPU allocations.
void Reset(GpuBuffers &, state::Registry &);
