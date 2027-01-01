#pragma once

#include "gpu/AABB.h"
#include "gpu/BoundsEntry.h"
#include "gpu/InstanceRecord.h"
#include "gpu/LightRecord.h"
#include "gpu/LodFrontierBlockState.h"
#include "gpu/LodFrontierEntry.h"
#include "gpu/LodFrontierState.h"
#include "gpu/MeshDispatchArgs.h"
#include "gpu/MeshElementBlock.h"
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
#include "metal/BufferArena.h"
#include "metal/Image.h"
#include "project/store/Hash.h"
#include "render/RenderSchema.h"
#include "scene/Collections.h"
#include "state/Table.h"

#include <map>
#include <unordered_map>
struct SurfaceArena;
struct RayGeometryCache;

// EEVEE lookup tables from res/eevee/utility.bin
struct EeveeLut {
    explicit EeveeLut(const mtl::Context &);
    mtl::Texture Texture;
};

// A registry owns its records, or borrows those of the registry whose materials it draws.
struct MaterialRecords : mtl::Buffer {
    using mtl::Buffer::Buffer;
};
void Reset(MaterialRecords &, state::Registry &);

// Shared by all viewports of a scene, independent of their lighting and shadow settings.
struct MaterialUsage {
    PbrFeatureMask Features{};
    uint32_t PatternWords{}, CommonNeeds{InvalidOffset};
    // Only changes in intersection behavior require updating the instance descriptors.
    std::vector<uint8_t> Intersection;
    bool Coverage{}, BlendedTransmission{}, Opaque{}, Traceable{};
    bool Splats{}; // Rays meet splats, but none start at them.
    bool OpaqueShadows{}, GlassDirect{}, ComputedGlow{};
    // The other casters share one opaque triangle culling policy.
    std::vector<uint32_t> ComplexCasterSlots;
    bool CullOpaqueBackfaces{};
};

// Store SceneBuffers only on scenes visible in a viewport.
struct SceneBuffers {
    // Store one state byte per instance slot with the hidden bit set outside the scene.
    // Use zero for unused slots.
    mtl::Buffer States;
    state::IndexSet FilterMatches, HiddenObjects;
    uint64_t FilterRevision{};
    bool Isolated{};
    bool Filtered(const state::Registry &, state::Entity) const;
    // This scene's range in the shared binding buffer, with dome lights last.
    Range Lights;
    uint32_t DomeStart{}, MeshCount{};
    bool HasDome{}, HasMeshLight{}, MeshLinks{};

    Range VisibleLights(bool lights, bool world) const {
        const auto start = lights ? 0u : DomeStart;
        return {Lights.Offset + start, (world ? Lights.Count : DomeStart) - start};
    }

    MaterialUsage Materials{};

    // Additional policies exist only while an authored output is displayed.
    std::map<state::Entity, SceneBuffers> Outputs;
    std::unique_ptr<std::array<CollectionQuery, 4>> Queries;
    uint8_t PassState(const state::Registry &, state::Entity) const;
    void Each(this auto &self, auto &&visit) {
        visit(self);
        for (auto &[_, entry] : self.Outputs) visit(entry);
    }
};

// Use one RangeAllocator for common offsets across instance buffers.
// Update owners and shown scene states together with slots in GpuBufferOps.h.
struct InstanceArena {
    InstanceArena(mtl::BufferContext &ctx);

    const AABB &GetBounds(uint32_t index) const { return reinterpret_cast<const AABB *>(BoundsBuffer.Contents().data())[index]; }
    std::span<AABB> GetMutableBounds(Range range) const { return BoundsBuffer.GetMutableSpan<AABB>(range); }
    std::span<Affine> GetMutableTransforms() const {
        const auto mapped = TransformBuffer.GetMutableRange(0, TransformBuffer.UsedSize);
        return {reinterpret_cast<Affine *>(mapped.data()), mapped.size() / sizeof(Affine)};
    }

    // Zeroes the used sizes and the allocator and keeps the GPU allocations for reuse.
    void Reset();

    mtl::Buffer TransformBuffer, BoundsBuffer, RecordBuffer;
    // Null for an unused slot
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

struct FramePixels;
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

    mtl::BufferContext &Ctx;
    const mtl::Texture &EeveeLut;

    // Draw by descending object ID for stable coplanar ties across loads.
    mtl::Buffer GpuInstanceSlots;
    BufferArena<mat4> ArmatureDeformBuffer{Ctx};
    BufferArena<float> MorphWeightBuffer{Ctx};
    mtl::Buffer ActiveShapes{Ctx, 0};
    InstanceArena Instances;
    mtl::Buffer LightSources{Ctx, sizeof(LightSource)}, LightBindings{Ctx, sizeof(LightBinding)}, LightGroups{Ctx, 0};
    std::map<state::Entity, uint32_t> LightIndices;
    BufferArena<uint32_t> InstanceMaterials{Ctx};
    store::Hash128 InstanceMaterialHash{};
    // Scenes with SceneBuffers at the previous sync
    uint32_t ShownSceneCount{};

    mtl::Buffer MeshletWorkRanges, MeshletWorkBlocks, MeshletWorkState, MeshletWorkDispatchArgs;
    std::array<mtl::Buffer, 2> LodFrontiers;
    mtl::Buffer LodFrontierStates, LodFrontierBlockStates, LodExpandArgs;
    MeshletCullOutput SceneCull{Ctx}, EditCull{Ctx};
    mtl::Buffer MeshletClassifications, MeshletCullBlocks;
    MeshletCullOutput SilhouetteCull{Ctx};
    // The splats of one view from near to far, for views that show any.
    struct SplatList {
        mtl::Buffer State, Splats, Values, Order, Temporary, Histogram;
        uint32_t Flags{}; // The SplatFlags that all of its clouds have
    };
    std::optional<SplatList> Splats;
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
    static constexpr size_t MeshletInstanceFlagCount = std::bit_width(uint32_t(MeshletInstanceFlag::Splats));
    std::array<MeshletFlagWork, MeshletInstanceFlagCount> MeshletFlagWorkByBit{};

    MeshletFlagWork &FlagWork(uint32_t flag) { return MeshletFlagWorkByBit[std::countr_zero(flag)]; }
    const MeshletFlagWork &FlagWork(uint32_t flag) const { return MeshletFlagWorkByBit[std::countr_zero(flag)]; }
    // Count Silhouette over outlined instances and other flags over drawn instances.
    static constexpr uint32_t CountedMeshletFlags = ((1u << MeshletInstanceFlagCount) - 1u) &
        ~(uint32_t(MeshletInstanceFlag::Silhouette) | uint32_t(MeshletInstanceFlag::LodPinFinest) | uint32_t(MeshletInstanceFlag::VertexNormal) |
          uint32_t(MeshletInstanceFlag::OverlayOnly) | uint32_t(MeshletInstanceFlag::SilhouetteEligible));
    struct MeshFlagTally {
        uint32_t Flags{0}, Instances{0}, Outlined{0}, Nodes{0}, Meshlets{0}, Depth{0}, Topologies{0};
        bool SharpEdges{};
    };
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
        std::shared_ptr<mtl::Buffer> Transforms, ArmatureDeform, MorphWeights, Materials, Sources, Lights, Links, Patterns, AttributeRows;
        uint32_t AttributeColumns{};
        std::vector<std::shared_ptr<const FramePixels>> Frames;
        uint64_t AttributeRevision{};
        bool operator==(const RenderPose &) const = default;

        void ApplyTo(::SceneViewUBO &view) const {
            view.ModelSlot = Transforms->Slot;
            view.ArmatureDeformSlot = ArmatureDeform->Slot;
            view.MorphWeightsSlot = MorphWeights->Slot;
            view.LightSlot = Lights->Slot;
            view.InstanceLinkSlot = Links->Slot;
            view.LightSourceSlot = Sources->Slot;
            view.MaterialSlot = Materials->Slot;
            if (Patterns) view.PatternSlot = Patterns->Slot;
            if (AttributeRows) {
                view.AttributeRowSlot = AttributeRows->Slot;
                view.AttributeColumns = AttributeColumns;
            }
        }
    };

    std::vector<RenderPose> BlurPoses;
    std::optional<mtl::Buffer> ShutterPositions[2];
    static constexpr uint32_t SceneViewUboOffset(uint32_t instance) { return uint32_t(ViewUboStride() * instance); }
    // Each canonical view has separate jittered and opaque-layer uniforms.
    static constexpr uint32_t RayViewUboOffset(uint32_t instance) { return SceneViewUboOffset(MaxBlurSteps + 1u + 2u * instance); }
    static constexpr uint32_t RayViewUboBytes() { return SceneViewUboOffset(3u * (MaxBlurSteps + 1u)); }

    const RenderPose *RenderPoseFor(const ::SceneViewUBO &) const;
    // Index op values through the graph's OpValueBlock.
    BufferArena<uint32_t> OpValues{Ctx};

    mtl::Buffer ViewportThemeUBO;

    // One entry per run of mesh instance slots sharing a deform state, in each laid-out mesh's range.
    BufferArena<BoundsEntry> BoundsReduceEntries{Ctx};
    // Current-pose values by vertex handle, in one run of blocks per pose.
    BufferArena<std::array<vec3, MeshElementBlockSize>> PosedPositions{Ctx};
    // Derived normals of vertices, then faces, then corners, or authored morph normal deltas of vertices.
    BufferArena<std::array<vec3, MeshElementBlockSize>> PosedNormals{Ctx};
    // One box per vertex block, padded to a whole block, then the boxes of the finest clusters by handle.
    BufferArena<std::array<AABB, RenderBlockSize>> PosedBounds{Ctx};
    // One entry per posed bounds entry whose normals derive, in each laid-out mesh's range.
    BufferArena<NormalDeriveEntry> NormalDeriveEntries{Ctx};
    BufferArena<uint32_t> PreludeTiles{Ctx};
    // Pairs of entry and block for poses and derivation, with face blocks first, and one entry per bounds group.
    mtl::Buffer SparseBoundsTiles{Ctx, 0}, SparseDeriveTiles{Ctx, 0}, SparsePosedMeshletBoundsJobs{Ctx, 0};

    // Visibility IDs index the visible list and require matching cull and raster generations for decoding.
    uint32_t MeshletVisibleGeneration{0};
    uint32_t VisibilityGeneration{InvalidOffset};

    mtl::Buffer ObjectPickKeys, ObjectPickSeenBitset, ObjectBoxBitset;
    uint32_t ObjectPickEpochTag{}; // Zero clears the persistent keys before the first pick and after wraparound.
    mtl::Buffer ElementPickKey, ElementPickId;
    BufferArena<uint32_t> GeometryWork{Ctx};
    mtl::Buffer WireCoverageBuffer{Ctx, 0};
    // Share bottom-level structures, indices and triangle handles across viewport ray scenes.
    std::shared_ptr<RayGeometryCache> RayGeometry;
    std::weak_ptr<SurfaceArena> SurfaceTables;
    uint64_t RayLayoutRevision{};
};

// Resets every per-scene arena, table, and tally to the scene-load baseline, keeping the GPU allocations.
void Reset(GpuBuffers &, state::Registry &);
