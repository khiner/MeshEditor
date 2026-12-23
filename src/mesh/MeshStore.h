#pragma once

#include "ArmatureDeformData.h"
#include "MeshAttributes.h"
#include "MeshData.h"
#include "MorphTargetData.h"
#include "PointGeometry.h"
#include "TetBuffers.h"
#include "gpu/BoneDeformVertex.h"
#include "gpu/ClusterGroup.h"
#include "gpu/ClusterGroupLinks.h"
#include "gpu/EditSelectionSummary.h"
#include "gpu/LodNode.h"
#include "gpu/MeshRecord.h"
#include "gpu/MeshletRecord.h"
#include "gpu/PosedIndex.h"
#include "gpu/PrimitiveRecord.h"
#include "gpu/SelectionUpdatePushConstants.h"
#include "mesh/CornerNormalView.h"
#include "mesh/ElementArena.h"
#include "mesh/ElementAttribute.h"
#include "mesh/SelectionQuery.h"
#include "mesh/SelectionView.h"
#include "mesh/VertexFanStore.h"
#include "project/store/LiveTrie.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl
namespace state {
struct Registry;
} // namespace state
struct CloneCopies;
struct CornerClassBatch;

// Supply either one transform per copy or none.
struct ConcatPart {
    uint32_t StoreId;
    uint32_t Copies{1u};
    SlotOffset Transforms{};
};

// Borrows canonical normal arrays, or the normals of one pose when FirstNormalBlock is set.
struct CornerNormalSources {
    std::span<const vec3> VertexNormals, FaceNormals;
    std::span<const vec3> PosedNormals{};
    uint32_t FirstNormalBlock{InvalidOffset};
    std::span<const uint32_t> VertexPlaces{}, FacePlaces{}, CornerPlaces{};
};

// Index material and attribute flags by source primitive.
struct MeshPrimitives {
    std::vector<uint32_t> ElementPrimitiveIndices{}; // Per face, or per vertex for a point or line mesh
    std::vector<uint32_t> MaterialIndices{};
    std::vector<uint32_t> AttributeFlags{}; // bitmask of MeshAttributeBit_*
};

enum class RenderSet : uint8_t { Meshlets,
                                 Primitives,
                                 Groups };
constexpr std::array RenderSets{RenderSet::Meshlets, RenderSet::Primitives, RenderSet::Groups};
enum class RenderPayload : uint8_t { TriangleIds,
                                     VertexCorners,
                                     LocalTriangles,
                                     GroupClusters };
constexpr std::array RenderPayloads{RenderPayload::TriangleIds, RenderPayload::VertexCorners, RenderPayload::LocalTriangles, RenderPayload::GroupClusters};
// Payload offsets are relative to Values.Offset, so the run relocates without rewriting them.
struct PayloadRange {
    Range Values{};
    uint32_t Capacity{};
};

struct RenderRun {
    ElementHandle Handle{};
    ElementAddress Address{};
    uint32_t Count{};
};

// Use one block set per collection with record-relative render handles.
struct RenderArenas {
    explicit RenderArenas(mtl::BufferContext &);

    BufferArena<uint32_t> ExtrasFaces, ExtrasEdges; // Bone and joint indices as vertex handles
    ElementArena<MeshletRecord, RenderBlockSize> Meshlets;
    // One bit per meshlet slot marks positions changed since coarse repair.
    BufferArena<uint32_t> PositionDirty;
    // Store source elements, vertex corners and local triangle indices per cluster.
    BufferArena<uint32_t> MeshletTriangleIds, MeshletVertexCorners;
    BufferArena<MeshletTriangle> MeshletLocalTriangles;
    // One cluster group per simplification step.
    ElementArena<ClusterGroup, RenderBlockSize> ClusterGroups;
    // Group inputs and proxies reference runs of GroupClusterIds.
    BufferArena<ClusterGroupLinks> GroupLinks;
    // One bit per group slot marks coarse clusters for rebuild on leaving Edit mode.
    BufferArena<uint32_t> DirtyGroups;
    BufferArena<uint32_t> GroupClusterIds; // Meshlet handles
    BufferArena<LodNode> LodNodes; // One tree per record over its meshlet handles
    ElementArena<PrimitiveRecord, RenderBlockSize> Primitives;
    // Use InvalidOffset for missing render handles.
    BufferArena<uint32_t> PrimitiveRoutes;
    BufferArena<MeshRecord> MeshRecords;
    // The drawing meshlet of each triangle, loose edge and isolated vertex.
    std::array<ElementAttribute<uint32_t>, 3> ElementMeshlets;

    // Place meshlets in the tree node of the meshlet `near` when it has room.
    RenderRun Insert(RenderSet, ElementSetRef &, uint32_t count, uint32_t near = InvalidOffset);
    void SyncMirrors();
    MeshletPayloadSlots PayloadSlots() const;
};
// Masks use one word per block and one bit per slot.
bool MaskHas(const BufferArena<uint32_t> &, ElementAddress);
void MaskSet(BufferArena<uint32_t> &, ElementAddress);
void MaskClear(BufferArena<uint32_t> &, ElementAddress);
decltype(auto) WithRenderSet(auto &render, RenderSet set, auto &&fn) {
    switch (set) {
        case RenderSet::Meshlets: return fn(render.Meshlets);
        case RenderSet::Primitives: return fn(render.Primitives);
        case RenderSet::Groups: return fn(render.ClusterGroups);
    }
    std::unreachable();
}

// Index each named attribute's value range by domain block.
struct AttributeArenas {
    explicit AttributeArenas(mtl::BufferContext &);
    BufferArena<AttributeBlock<float>> Floats;
    BufferArena<AttributeBlock<vec2>> Vec2s;
    BufferArena<AttributeBlock<vec3>> Vec3s;
    BufferArena<AttributeBlock<vec4>> Vec4s;
    BufferArena<AttributeBlock<int32_t>> Ints;
    BufferArena<AttributeBlock<bool>> Bools;
};
template<AttributeScalar T> auto &ValuesOf(auto &arenas) {
    if constexpr (std::same_as<T, float>) return arenas.Floats;
    else if constexpr (std::same_as<T, vec2>) return arenas.Vec2s;
    else if constexpr (std::same_as<T, vec3>) return arenas.Vec3s;
    else if constexpr (std::same_as<T, vec4>) return arenas.Vec4s;
    else if constexpr (std::same_as<T, int32_t>) return arenas.Ints;
    else return arenas.Bools;
}
decltype(auto) WithAttributeValues(auto &arenas, AttributeType type, auto &&fn) {
    return WithAttributeScalar(type, [&]<AttributeScalar T>() -> decltype(auto) { return fn(ValuesOf<T>(arenas)); });
}

// Index mirrors by the original domain's canonical element or block indices.
struct MeshArenas {
    explicit MeshArenas(mtl::BufferContext &);

    ElementArena<Vertex> Vertices;
    ElementArena<uint32_t> FaceTriangles; // First triangle address, with loop length minus two triangles
    ElementArena<uint32_t> FaceCorners;
    ElementArena<uvec3> Triangles; // Polygon corner handles per derived triangle
    BufferArena<uint32_t> OutgoingHalfedges; // Mirrors Vertices
    BufferArena<uvec2> VertexCorners; // First packed fan item and count by vertex
    VertexFanStore VertexFans;
    BufferArena<uint32_t> OppositeHalfedges, HalfedgeEdges, HalfedgeFaces; // Mirror FaceCorners
    BufferArena<uvec2> FaceRanges; // Mirrors FaceTriangles
    ElementArena<uint32_t> EdgeHalfedges;
    BufferArena<SelectionBlock> VertexSelection, EdgeSelection, FaceSelection;
    BufferArena<SelectionBlock> VertexHidden, EdgeHidden, FaceHidden; // Persistent edit-mode visibility masks
    // Aggregate selection, visibility and positions per domain block.
    BufferArena<SelectionAggregate> VertexAggregates, EdgeAggregates, FaceAggregates;
    SelectionIndex SelectionTrees;
    SelectionQuery Query;
    BufferArena<EditSelectionSummary> SelectionSummary;
    BufferArena<uint32_t> PointData;
    BufferArena<uint32_t> PrimitiveMaterials;
    ElementAttribute<BoneDeformVertex> Skin; // One entry per group of four influences
    ElementAttribute<MorphTargetVertex> Morph; // Target-major within each vertex block
    // Store one tetrahedral wireframe range per mesh with a modal solve.
    BufferArena<vec3> TetPositions;
    BufferArena<uint32_t> TetEdgeIndices;
    BufferArena<uint32_t> SoundVertices;
    ElementAttribute<uint32_t> CornerSectors; // Sector root or InvalidOffset for the vertex normal
    ElementAttribute<NormalSector> NormalSectors;
    BufferArena<vec3> BaseVertexNormals; // Derived smooth normals by vertex or authored normals for meshes without faces
    BufferArena<vec3> BaseFaceNormals; // Indexed by FaceTriangles
    AttributeArenas Named;
    RenderArenas Render;
};

// Bindless slots remain fixed for the store lifetime.
struct MeshSlots {
    uint32_t Vertices, FaceTriangleStart;
    uint32_t PrimitiveMaterial;
    uint32_t TetPosition, TetEdgeIndex, SoundVertex;
    uint32_t BaseVertexNormal, BaseFaceNormal;
};

vec3 ComposeCornerNormal(const MeshStore &, uint32_t id, CornerAttributeView<uint32_t> sectors, ElementAttributeView<NormalSector> normal_sectors, NamedAttributeView<bool> sharp_faces, uint32_t mode, uint32_t ci, TriangleVertexView vertices, TriangleFaceView face_ids, const CornerNormalSources &);

// Mutators capture history pages before writing.
struct MeshStore {
    explicit MeshStore(mtl::BufferContext &);
    ~MeshStore();
    mtl::BufferContext &BufferContext() const { return Buffers.Vertices.Buffer.Ctx; }

    enum class ElementDomain { None,
                               Vertex,
                               Halfedge,
                               Edge,
                               Face,
                               Triangle };
    static constexpr std::array ElementDomains{ElementDomain::Vertex, ElementDomain::Halfedge, ElementDomain::Edge, ElementDomain::Face, ElementDomain::Triangle};

    enum ChangeBits : uint32_t {
        GeometryChanged = 1u << 0,
        TopologyChanged = 1u << 1,
        SelectionChanged = 1u << 2,
        AttributesChanged = 1u << 3,
        DeformChanged = 1u << 4,
        EntryChanged = 1u << 5,
    };
    struct Change {
        uint32_t StoreId, Bits;
        std::vector<Range> VertexRanges{}; // Vertex handles with changed positions after restore
        // List changed vertex, edge, face and halfedge blocks in ascending order.
        std::array<std::vector<uint32_t>, 4> Blocks{};
        // Refresh VertexRanges to update retained tessellation and render data after restore.
        bool LiveRender{};
    };

    // Index selection masks by block and attributes by record-relative handle.
    struct Record {
        uint32_t StoreId{InvalidOffset}; // InvalidOffset for fragments outside the store
        ElementSetRef Vertices{};
        ElementSetRef FaceData{}; // Shared by FaceRanges, FaceTriangles and BaseFaceNormals
        uint32_t SubdivisionLevel{};
        ElementSetRef EdgeData{};
        ElementSetRef TriangleData{};
        Range PrimitiveMaterials{};
        ElementSetRef FaceCorners{};
        uint32_t UnpairedCorners{0}; // Unpaired face corners at last build or repair
        Range SelectionSummary{};
        bool ConnectivityFaceStarts{false}; // Explicit polygon ranges instead of implicit triangles
        Range PointData{};
        uint32_t PointNormalCount{};
        uint32_t SkinGroups{0}; // Groups of four joint influences per vertex, zero without skin
        bool CageDeform{}; // Terminal surface deformation reads control blocks through its refinement stencils.
        uint32_t StoredSkinGroups() const { return CageDeform ? 0 : SkinGroups; }
        uint32_t StoredTargets() const { return CageDeform ? 0 : MorphTargetCount; }
        uint32_t MorphTargetCount{0};
        uint32_t TriangleCount{0};
        bool HasAuthoredNormals{false};
        std::vector<float> DefaultMorphWeights{};
        std::vector<BlendShape> Shapes{};
        uint32_t NextShape{1};
        // Cover domain handle bounds and leave absent layer ranges empty.
        Range Skin{}, Morph{};
        Range CornerSectors{}, NormalSectors{}; // Present when corners can reference sector roots
        uint32_t Classification{uint32_t(CornerClassMode::UniformVertex)};
        bool MorphShadingAuthored{};
        Range ExtrasFaces{}, ExtrasEdges{}; // Bone and joint indices for extras records only
        ElementSetRef MeshletData{}, PrimitiveData{}, GroupData{};
        // Cluster and group payload offsets are relative to these per-record ranges.
        PayloadRange MeshletTriangles{}, MeshletVertices{}, MeshletLocalTriangles{}, GroupClusters{};
        // Meshlet handles from the last build, relative to the render owner.
        Range Meshlets{};
        Range PrimitiveRoutes{}; // Three render primitive handles per source material, indexed by topology.
        Range LodNodes{};
        uint64_t MeshletRevision{};
        uint32_t Level0Count{};
        uint32_t RenderTopologies{}; // Published triangle, line and point bits, zero before first build
        // Owner ranges and occupied-block counts for triangles, loose edges, and isolated vertices.
        std::array<Range, 3> ElementMeshlets{};
        std::array<uint32_t, 3> ElementMeshletBlockCounts{};
        bool Alive{false};
    };

    struct DerivedRecord {
        // Save source masks and the active handle at the start of additive gestures.
        std::vector<std::pair<uint32_t, SelectionBlock>> SelectionBaseline{};
        uint32_t SelectionBaselineActive{InvalidOffset};
        Element SelectionBaselineElement{Element::None};
        uint64_t NormalRevision{};
        uint64_t CreatedStep{};
    };

    struct TopologyCounts {
        uint32_t Vertices, Halfedges, Faces;
    };
    // Bound arena words assuming one edge and triangle per halfedge.
    uint64_t RecordWords(TopologyCounts) const;
    uint32_t BeginTopologyOutput(uint32_t source, std::span<const uint32_t> materials);

    // Insert unselected elements with default attributes and capture their pages.
    // Return consecutive handles unless a bindless `list` is provided and refresh selection aggregates before publishing.
    ElementHandleRange InsertElements(uint32_t id, ElementDomain, uint32_t count, BufferArena<uint32_t> *list);
    // Erase selection with elements and return changed membership blocks for the caller to refresh.
    std::vector<uint32_t> EraseElements(uint32_t id, ElementDomain, const BufferArena<uint32_t> &storage, ElementWork);
    // Retains the first `used` inserted handles and releases the rest, which must be unselected.
    void TrimInsertedElements(uint32_t id, ElementDomain, ElementHandleRange &inserted, const BufferArena<uint32_t> &list, uint32_t used);

    void Track(store::History &);
    // Use replay history for all state reads and writes during this scope.
    struct HistoryScope {
        MeshStore &Meshes;
        store::History *Previous;
        HistoryScope(MeshStore &, store::History &);
        ~HistoryScope();
    };
    void FinishRestore();
    void IndexHistory();
    // Returns the restored changes and invalidates their cached block lists.
    std::vector<Change> TakeChanges();
    void ReconcileSelection(state::Registry &, mtl::ComputeChain &, std::span<const Change>);

    // Hash tracked storage after applying pending changes.
    store::Hash128 StateHash();
    struct Version {
        std::vector<store::Version> Tracks;
    };
    // Pin the current version after applying changes and release it when done.
    Version Pin();
    // Finish CPU and GPU accesses first and reconcile TakeChanges after restoring every track.
    void Restore(const Version &);
    void Release(Version &);
    // Cache the latest version and return its hash.
    // Retain new states until RecordKeptStates and evict recorded states by least recent use beyond MaxKeptStates.
    store::Hash128 KeepState();
    struct StoredState;
    // Share readers only while changes are limited to cloning or restoring records they read.
    struct StateReaders {
        StateReaders();
        StateReaders(StateReaders &&) noexcept;
        StateReaders &operator=(StateReaders &&) noexcept;
        ~StateReaders();
        std::unordered_map<store::Hash128, std::unique_ptr<StoredState>, store::Hash128Hasher> Held;
    };
    // Restore `source` into a new record without render data or selection from the cache or history content logs.
    // Return none if the state is unavailable.
    std::optional<uint32_t> CloneStored(store::Hash128 state, uint32_t source, StateReaders &readers);
    // Finish CPU and GPU accesses first and return changes for reconciliation or none for missing states or dead records.
    // Reuse allocations that fit and limit work to record blocks and stored pages once `readers` has the state.
    // With `refreshed`, refresh positions in the caller and retain live render data for unchanged topology, shading keys and primitives.
    std::optional<Change> RestoreRecord(store::Hash128 state, uint32_t id, StateReaders &readers, bool refreshed);
    // Return false for an uncached state.
    // Finish CPU and GPU accesses before restore and reconcile TakeChanges afterward.
    bool RestoreKeptState(store::Hash128 state);
    // Record listed states in hash word order and release unrecorded states outside the list.
    // Return false without changes if history is closed.
    bool RecordKeptStates(std::span<const store::Hash128> states);

    // Each capture saves the destination pages before a GPU write to Persistent mesh data.
    void CaptureSelectionSummary(uint32_t id);
    void CaptureConnectivityWrite(uint32_t id);
    void CaptureWeldWrite(uint32_t id);

    // Call CommitReserves after all PlanCreate and PlanClone calls and before creation or cloning.
    void PlanCreate(const MeshData &, const MeshPrimitives & = {}, uint32_t skin_groups = 0, uint32_t morph_target_count = 0, const MeshAttributes & = {});
    struct GeneratedMesh {
        uint32_t Vertices{}, Faces{}, Materials{};
        PointLayout Points{.Words = 0};
    };
    void PlanGenerated(uint32_t source, const GeneratedMesh &, std::span<const AttributeType> added);
    uint32_t CreateGenerated(uint32_t source, const GeneratedMesh &, std::vector<TopologyAttribute> &);
    Range AllocatePointData(uint32_t id, const PointLayout &);
    void ReleasePointData(std::vector<Range> ranges) { Buffers.PointData.Release(std::move(ranges)); }
    void PlanClone(const Mesh &);
    void CommitReserves();

    uint32_t CreateMeshSource(const MeshData &);
    bool DefineShape(uint32_t id, uint32_t target, uint32_t parent, std::string_view name, float weight, bool remove);
    // The topology read view has captured these layers for the first subdivision stencil.
    void UseCageDeform(uint32_t id) {
        auto &record = WriteRecord(id);
        Buffers.Skin.Release(record.Skin);
        Buffers.Morph.Release(record.Morph);
        record.CageDeform = true;
        record.MorphShadingAuthored = false;
    }
    void CreateDeformSource(uint32_t id, const std::optional<ArmatureDeformData> &, const std::optional<MorphTargetData> &);
    void ShrinkMeshSource(uint32_t id, uint32_t welded_vertices);
    // One group of four jointless influences per vertex, by vertex handle
    std::span<BoneDeformVertex> CreateSkin(uint32_t id);
    // Reserve up to one edge per halfedge in source order and omit `face_offsets` for GPU-written starts.
    void AllocateConnectivity(uint32_t id, uint32_t halfedge_count, uint32_t face_count, bool face_starts, std::span<const uint32_t> face_offsets = {}, std::span<const std::array<uint32_t, 2>> wire_edges = {});
    void FinishConnectivity(uint32_t id, uint32_t edge_count, uint32_t open_edges);
    MeshConnectivity GetConnectivity(uint32_t id) const;
    ConnectivityRef GetConnectivityRef(uint32_t id) const;
    ElementTables GetElementTables(uint32_t id) const;
    // Use local block order and inclusive live counts and rebuild on first read after membership changes.
    struct BlockList {
        std::span<const uint32_t> Blocks, LivePrefix;
        SlotOffset Gpu; // Blocks followed by prefix counts
    };
    BlockList GetBlockList(uint32_t id, ElementDomain) const;
    // Retains replaced block-list storage until the submitted frame completes.
    void FrameSubmitted();
    void FrameCompleted();
    // The live handle at an arena address, or none outside the record.
    std::optional<ElementHandle> LiveHandleAt(uint32_t id, Element, ElementAddress) const;
    ElementAddress HandleAddress(uint32_t id, ElementDomain, ElementHandle) const;
    std::vector<uint32_t> ArenaBlocks(uint32_t id, ElementDomain, const BufferArena<uint32_t> &storage, ElementWork) const;
    // Packed ordinals count live elements in ascending handle order.
    ElementHandle LiveElementAt(uint32_t id, ElementDomain, uint32_t ordinal) const;
    uint32_t LiveElementOrdinal(uint32_t id, ElementDomain, ElementHandle) const;
    VertexFanStore &VertexFans() { return Buffers.VertexFans; }
    TriangleCorners GetTriangleCorners(uint32_t id) const;
    ElementView<uvec3> TriangleView(uint32_t id) const;
    // TakeUnshaded lists completed records awaiting shading.
    struct LayerChanges {
        bool Shade, Render;
    };
    LayerChanges SetMeshLayers(uint32_t id, const MeshData &, const MeshAttributes &, const MeshPrimitives &, bool has_authored_normals);
    // Return clone IDs in source order with original handles in new blocks and optional render sets.
    // Submit queued copies before reading cloned ranges.
    std::vector<uint32_t> CloneMeshes(CloneCopies &, std::span<const uint32_t> source_ids, bool render);
    // Return concatenated records in part and copy order using current GPU inputs.
    // Shift handles and references by preceding live bounds and adjust primitive indices.
    // Use the first part's deformation channels and defaults for missing layers and attributes.
    SlotOffset PointBinding(const Record &record) const { return record.PointData.Count ? SlotOffset{Buffers.PointData.Buffer.Slot, record.PointData.Offset} : SlotOffset{}; }
    PointView Points(uint32_t id) const { return {Buffers.PointData.Get(Get(id).PointData)}; }
    void ReplacePointData(uint32_t id, std::span<const uint32_t> data) { Buffers.PointData.Update(WriteRecord(id).PointData, data); }
    // An incompatible set of parts returns InvalidOffset in the corresponding result slot.
    // Appending keeps each first part's record and render data and requires single copies. Point data always joins into a new record.
    std::vector<uint32_t> Concatenate(state::Registry &, mtl::ComputeChain &, std::span<const std::vector<ConcatPart>>, bool append = false);
    // Copy the positions of the parts last appended to the first and return their vertex addresses in it.
    std::vector<Range> CopyAppendedPositions(const MeshPipelines &, mtl::ComputeChain &, std::span<const ConcatPart>);
    // Supply one normal per position or none and free the vertex-only record with Release.
    uint32_t AllocateVertexBuffer(std::span<const vec3> positions, std::span<const vec3> normals);
    void SetExtrasIndices(uint32_t id, std::span<const uint32_t> faces, std::span<const uint32_t> edges);
    // Zero storage for records created and released in the same step.
    void Release(uint32_t id);
    void Release(std::span<const uint32_t> ids);
    void ReleaseRender(std::span<Record *const>);
    using PayloadRuns = std::array<std::vector<Range>, RenderPayloads.size()>;
    // Erase the meshlets and release their payload runs as ReleasePayloadRuns does.
    PayloadRuns ReleaseMeshletStorage(Record &owner, std::span<const uint32_t> handles);
    // Appends payload values and returns their record-relative offset.
    uint32_t AppendPayload(Record &, RenderPayload, uint32_t count);
    // Place consecutive runs of `counts` values in the freed runs, then past the used values, and return their record-relative offsets.
    std::vector<uint32_t> PlacePayload(Record &, RenderPayload, std::vector<Range> &freed, std::span<const uint32_t> counts);
    // Trim the run that ends the used values and return the others in ascending order for PlacePayload.
    std::vector<Range> ReleasePayloadRuns(Record &, RenderPayload, std::vector<Range> runs);
    // Report the first ownership, attribute bounds or live reference violation in `why`.
    bool Audit(std::string &why) const;
    // Hash in table order to give clones the same hash as their sources.
    store::Hash128 CanonicalHash(uint32_t id) const;
    // Return IDs retired since the last call.
    std::vector<uint32_t> TakeReleased() { return std::exchange(Released, {}); }
    // Return records whose named attributes changed name, type, domain or storage.
    std::vector<uint32_t> TakeRestructured() { return std::exchange(Restructured, {}); }
    uint32_t RecordCount() const { return uint32_t(Records.size()); }
    // Include records awaiting corner classification, base normals and selection state.
    std::vector<uint32_t> TakeUnshaded() { return std::exchange(Unshaded, {}); }
    // Clear the scene and all live StoreId references first.
    // Retain GPU allocations.
    friend void Reset(MeshStore &, state::Registry &);

    const Record &Get(uint32_t id) const { return Records.at(id); }
    const Record *TryGet(uint32_t id) const { return id < Records.size() && Records[id].Alive ? &Records[id] : nullptr; }
    Record &WriteRecord(uint32_t id);
    const DerivedRecord &GetDerived(uint32_t id) const { return DerivedRecords.at(id); }
    // Release zeroes the storage of these records, since no version before the step contains them.
    bool CreatedInStep(uint32_t id) const { return DerivedRecords.at(id).CreatedStep >= Step; }
    // Treat a temporary record as created in the current step until its release, even after a capture.
    void SetTemporary(uint32_t id, bool temporary) { DerivedRecords.at(id).CreatedStep = temporary ? UINT64_MAX : Step; }
    const MeshArenas &Arenas() const { return Buffers; }
    RenderArenas &Render() { return Buffers.Render; }
    const RenderArenas &Render() const { return Buffers.Render; }
    const MeshSlots &Slots() const { return SlotTable; }

    uint32_t MeshletCount(const Record &r) const { return Buffers.Render.Meshlets.Count(r.MeshletData); }
    uint32_t PrimitiveCount(const Record &r) const { return Buffers.Render.Primitives.Count(r.PrimitiveData); }
    uint32_t ClusterGroupCount(const Record &r) const { return Buffers.Render.ClusterGroups.Count(r.GroupData); }
    // Visit primitives in ascending handle order.
    void ForEachPrimitive(const Record &r, auto &&fn) const {
        const auto &primitives = Buffers.Render.Primitives;
        primitives.ForEach(r.PrimitiveData, [&](ElementHandle handle, ElementAddress address) { fn(handle, primitives.Get({address.Value(), 1u})[0]); });
    }
    bool HasDirtyPositions(const Record &) const;
    bool HasDirtyGroups(const Record &) const;
    uint32_t PrimitiveRoute(const Record &r, uint32_t source_primitive, uint32_t topology) const {
        const uint64_t route = 3ull * source_primitive + topology;
        return topology < 3u && route < r.PrimitiveRoutes.Count ? Buffers.Render.PrimitiveRoutes.Get({r.PrimitiveRoutes.Offset + uint32_t(route), 1u})[0] : InvalidOffset;
    }
    void ReservePrimitiveRoutes(Record &, uint32_t count);
    static ElementDomain RenderDomain(uint32_t topology) { return topology == 0u ? ElementDomain::Triangle : topology == 1u ? ElementDomain::Edge :
                                                                                                                              ElementDomain::Vertex; }
    decltype(auto) WithRenderDomain(const Record &, uint32_t topology, auto &&fn) const;

    // Capture Persistent pages exposed through mutable views.
    std::span<uint32_t> EditPrimitiveMaterials(uint32_t id);
    // Set SharpFaceName or SharpEdgeName on the listed elements, or on all of them.
    // Derive corner normals again after these writes.
    void SetSharp(uint32_t id, std::string_view name, std::span<const uint32_t> handles, bool sharp);
    void SetAllSharp(uint32_t id, std::string_view name, bool sharp);
    // Supply offsets in corner handle order and omit the layer for all-empty offsets.
    void SetCustomCornerNormals(uint32_t id, std::span<const vec2> offsets);
    ElementLayers Layers(uint32_t id) const;
    void SetMorphShadingAuthored(uint32_t id, bool);

    enum class AttributeError { InvalidName,
                                Duplicate };
    // Use `fallback` for existing elements and future elements without a source.
    // Require a unique name fitting AttributeName including its terminator.
    std::expected<uint32_t, AttributeError> AddAttribute(uint32_t id, AttributeDomain, AttributeType, std::string_view name, AttributeValue fallback = {}, SurfaceInterpolation interpolation = {});
    // Return the named attribute, or add it to a mesh without one.
    uint32_t EnsureAttribute(uint32_t id, AttributeDomain, AttributeType, std::string_view name, AttributeValue fallback = {});
    // Return InvalidOffset unless the name holds corner values of the type.
    uint32_t FindCornerAttribute(uint32_t id, std::string_view name, AttributeType) const;
    uint32_t FindTexcoords(uint32_t id, std::string_view name) const { return FindCornerAttribute(id, name, AttributeType::Vec2); }
    uint32_t FindTangents(uint32_t id) const { return FindCornerAttribute(id, TangentName, AttributeType::Vec4); }
    uint32_t FindAttribute(uint32_t id, std::string_view name) const;
    bool HasCustomNormals(uint32_t id) const { return FindAttribute(id, CustomNormalName) != InvalidOffset; }
    bool HasSharpEdges(uint32_t id) const { return FindAttribute(id, SharpEdgeName) != InvalidOffset; }
    // View an attribute by handle, or nothing if the mesh has none of the name.
    template<AttributeScalar T> NamedAttributeView<T> HeldView(uint32_t id, std::string_view name) const {
        const auto attribute = FindAttribute(id, name);
        return attribute == InvalidOffset ? NamedAttributeView<T>{} : AttributeView<T>(attribute);
    }
    NamedAttributeView<bool> SharpFaces(uint32_t id) const { return HeldView<bool>(id, SharpFaceName); }
    NamedAttributeView<bool> SharpEdges(uint32_t id) const { return HeldView<bool>(id, SharpEdgeName); }
    NamedAttributeView<vec2> CustomNormals(uint32_t id) const { return HeldView<vec2>(id, CustomNormalName); }
    NamedAttributeView<int32_t> FacePrimitives(uint32_t id) const { return HeldView<int32_t>(id, FacePrimitiveName); }
    NamedAttributeView<int32_t> VertexPrimitives(uint32_t id) const { return HeldView<int32_t>(id, VertexPrimitiveName); }
    // List the visible vertex and corner attributes in name order.
    std::vector<uint32_t> SurfaceAttributesOf(uint32_t id) const;
    void ReleaseAttribute(uint32_t attribute);
    // Release the named attribute and return whether the mesh had it.
    bool RemoveAttribute(uint32_t id, std::string_view name);
    // Apply AddAttribute naming constraints.
    std::expected<void, AttributeError> RenameAttribute(uint32_t attribute, std::string_view name);
    std::expected<uint32_t, AttributeError> CopyAttribute(uint32_t attribute, std::string_view name);
    const NamedAttribute &GetAttribute(uint32_t attribute) const { return NamedAttributes.at(attribute); }
    // Visit attributes in ascending order or free entries for InvalidOffset.
    void ForEachNamedAttribute(uint32_t id, auto &&visit) const {
        if (id == InvalidOffset) {
            for (const auto a : FreeAttributes) visit(a, NamedAttributes[a]);
        } else if (id < RecordAttributes.size()) {
            for (const auto a : RecordAttributes[id]) visit(a, NamedAttributes[a]);
        }
    }
    template<AttributeScalar T> NamedAttributeView<T> AttributeView(uint32_t attribute) const {
        return {ValuesOf<T>(Buffers.Named).Get(TypedAttribute<T>(attribute).Values)};
    }
    template<AttributeScalar T> NamedAttributeView<T> VertexAttribute(uint32_t id, std::string_view name) const {
        const auto i = FindAttribute(id, name);
        if (i == InvalidOffset || GetAttribute(i).Domain != AttributeDomain::Vertex || GetAttribute(i).Type != AttributeTypeOf<T>) return {};
        return AttributeView<T>(i);
    }
    template<AttributeScalar T> void SetAttribute(uint32_t attribute, uint32_t first, std::span<const T> values) {
        if (values.empty()) return;
        const auto range = TypedAttribute<T>(attribute).Values;
        const auto local = first / MeshElementBlockSize, end = (first + uint32_t(values.size()) - 1u) / MeshElementBlockSize + 1u;
        const auto blocks = ValuesOf<T>(Buffers.Named).GetMutable({range.Offset + local, end - local});
        for (uint32_t i = 0u; i < values.size(); ++i) {
            const auto handle = first + i - local * MeshElementBlockSize;
            auto &block = blocks[handle / MeshElementBlockSize];
            const auto slot = handle % MeshElementBlockSize;
            if constexpr (std::same_as<T, bool>) {
                const auto bit = 1u << (slot % 32u);
                auto &mask = block[slot / 32u];
                mask = values[i] ? mask | bit : mask & ~bit;
            } else {
                block[slot] = values[i];
            }
        }
    }
    NamedAttributeRef AttributeRef(uint32_t attribute) const;
    // Capture attribute blocks before GPU writes to the domain.
    void CaptureAttributeWrites(uint32_t id, AttributeDomain, std::span<const uint32_t> blocks) const;
    void CaptureAttributeWrite(uint32_t attribute, Range handles) const; // Numeric types only

    TetBuffers AllocateTets(std::span<const vec3> positions, std::span<const uint32_t> edge_indices);
    void ReleaseTets(TetBuffers);
    Range AllocateSoundVertices(std::span<const uint32_t>);
    void ReleaseSoundVertices(std::vector<Range>);

    // Initialize once per record and read published summaries after submission.
    void EnsureSelectionState(state::Registry &, mtl::ComputeChain &, std::span<const uint32_t> ids);
    SelectionView GetSelectedElements(uint32_t id, Element) const;
    SelectionView GetHiddenElements(uint32_t id, Element) const;
    uint32_t GetHiddenSlot(Element) const;
    void EditHiddenBlocks(Element element, std::span<const uint32_t> blocks, auto &&write) {
        auto &bits = element == Element::Vertex ? Buffers.VertexHidden : element == Element::Edge ? Buffers.EdgeHidden :
                                                                                                    Buffers.FaceHidden;
        bits.Buffer.CaptureWriteElements(blocks, sizeof(SelectionBlock));
        ForEachIndexRun(blocks, [&](size_t first, size_t count) {
            const auto words = bits.GetMutable({blocks[first], uint32_t(count)});
            for (size_t j = 0u; j < count; ++j) write(blocks[first + j], words[j]);
        });
    }
    const SelectionAggregate &GetSelectionRoot(uint32_t id, Element) const;
    // The vertex root, followed by the edge and face roots.
    SlotOffset GetVertexSelectionRoot(uint32_t id) const;
    // Capture ascending mask blocks before calling `write(block, words)`.
    void EditSelectionBlocks(Element element, std::span<const uint32_t> blocks, auto &&write) {
        auto &bits = element == Element::Vertex ? Buffers.VertexSelection : element == Element::Edge ? Buffers.EdgeSelection :
                                                                                                       Buffers.FaceSelection;
        bits.Buffer.CaptureWriteElements(blocks, sizeof(SelectionBlock));
        ForEachIndexRun(blocks, [&](size_t first, size_t count) {
            const auto words = bits.GetMutable({blocks[first], uint32_t(count)});
            for (size_t j = 0u; j < count; ++j) write(blocks[first + j], words[j]);
        });
    }
    // Refresh Blocks and blocks incident to Seeds, deriving other masks from a valid Source.
    // Read masks and updated roots after submission.
    struct SelectionUpdate {
        uint32_t StoreId;
        Element Source{Element::None};
        std::array<std::vector<uint32_t>, 3> Blocks{};
        std::vector<SelectionSeed> Seeds{};
    };
    void UpdateSelection(state::Registry &, mtl::ComputeChain &, std::span<const SelectionUpdate>);
    // Derive both other domains into the supplied masks including hidden elements without changing stored selection or aggregates.
    void DeriveSelectionMasks(state::Registry &, mtl::ComputeChain &, uint32_t id, const GeometryMasks &, Element source) const;
    // Clears selection, copies hidden masks from the source's corresponding blocks, and refreshes changed aggregates.
    void ResetEditState(state::Registry &, mtl::ComputeChain &, uint32_t id, uint32_t source);
    void SelectMasks(state::Registry &, mtl::ComputeChain &, uint32_t id, const GeometryMasks &);
    void PublishSelectionSummary(uint32_t id);
    EditSelectionSummary &WriteSelectionSummary(uint32_t id);
    void SetSelectionBaseline(uint32_t id, Element, std::vector<std::pair<uint32_t, SelectionBlock>>, uint32_t active);
    // Wait for clone block copies before rebuilding the index.
    void RebuildSelectionIndex(std::span<const uint32_t> ids);
    // Gathers selected handles in ascending order into a new output range and returns it.
    Range GatherSelectedElements(state::Registry &, mtl::ComputeChain &, uint32_t id, Element, BufferArena<uint32_t> &output) const;
    bool IsLiveElement(uint32_t id, Element, ElementHandle) const;
    // The runs of live vertex handles within ascending disjoint handle ranges.
    std::vector<Range> LiveVertexRanges(uint32_t id, std::span<const Range>) const;
    uint32_t GetSelectionSlot(Element) const;
    EditSelectionStorage GetEditSelectionStorage(uint32_t id) const;
    const EditSelectionSummary &GetSelectionSummary(uint32_t id) const;

    // Returns the class-buffer offset or a uniform-class sentinel.
    uint32_t GetCornerClassMode(uint32_t id) const;
    CornerNormalView GetCornerNormalView(uint32_t id) const;
    // Return normals in triangle corner order until the next call.
    // Require base normals updated after all position and sharpness writes.
    std::span<const vec3> GetCornerNormals(const Mesh &) const;
    // Classify incoming corners after sharpness writes and before deriving base normals.
    // Incoming bounds the work and absent Vertices includes all vertices.
    struct CornerClassRequest {
        uint32_t StoreId;
        ElementWork Vertices{};
        uint32_t VertexCount{}, Incoming{};
        bool Complete{};
    };
    // Submit Encode counts and root block requirements before Plan allocates sectors and records root writes.
    CornerClassBatch EncodeCornerClassification(state::Registry &, mtl::ComputeChain &, std::span<const CornerClassRequest>);
    void PlanCornerClassification(state::Registry &, mtl::ComputeChain &, CornerClassBatch &);

private:
    void PlanGeometry(uint32_t vertices, uint32_t faces, uint32_t corners, uint32_t triangles, uint32_t words, uint32_t materials);
    void RecordSelectionUpdate(state::Registry &, mtl::ComputeChain &, std::span<const SelectionUpdate>);
    void UpdateSelectionTrees(uint32_t id, const std::array<std::vector<uint32_t>, 3> &changed);
    MeshArenas Buffers;
    MeshSlots SlotTable;
    std::vector<Record> Records{};
    std::vector<DerivedRecord> DerivedRecords{};
    // Serialize stale list updates for concurrent const reads.
    struct BlockListEntry {
        ElementSetRef Set{};
        uint32_t Revision{};
        Range Words{};
    };
    mutable std::mutex BlockListLock;
    mutable BufferArena<uint32_t> BlockLists;
    mutable std::vector<std::array<BlockListEntry, 5>> BlockListEntries{};
    bool FrameReadsBlockLists{};
    mutable std::vector<Range> RetiredBlockLists{}; // Retain replaced words through frame completion
    uint64_t NextNormalRevision{};
    // Advance on capture, pin, restore or step end so current-step records remain outside saved states.
    // Hash-only checks preserve the counter to keep later release writes unchanged.
    uint64_t Step{1};
    std::vector<uint32_t> FreeIds{};
    std::vector<uint32_t> Released{};
    std::vector<uint32_t> Restructured{};
    std::vector<uint32_t> Unshaded{};
    std::vector<NamedAttribute> NamedAttributes{};
    // Index sorted NamedAttributes entries by record and use InvalidOffset for free entries.
    std::vector<std::vector<uint32_t>> RecordAttributes{};
    std::set<uint32_t> FreeAttributes{};
    std::vector<uint32_t> IndexedAttributes{};

    struct HistoryState;
    std::unique_ptr<HistoryState> Tracked;
    struct TrackOwner {
        store::Pages *Pages{};
        store::Records *Records{};
    };
    store::History *Hist{};
    // Use history registration order for track indices and owners.
    std::vector<size_t> TrackIndices;
    std::vector<TrackOwner> Owners;
    std::unordered_map<const void *, size_t> OwnerOf;
    static constexpr size_t MaxKeptStates = 8;
    struct KeptState {
        store::Hash128 State;
        Version Pinned;
        // Retain each cached state until recorded or unreferenced to preserve the document's only copy.
        bool Recorded;
    };
    // Order states by least recent use first.
    std::vector<KeptState> Kept;
    KeptState *UseKept(store::Hash128);
    void TrimKept();

    // Pairs of source and destination arena blocks, indexed by ElementDomain.
    // RefreshMeshBinding updates cloned GPU records afterward.
    void CloneRenderRecords(CloneCopies &, std::span<const uint32_t> source_ids, std::span<const uint32_t> clone_ids);
    void ReleaseBlockLists(uint32_t id);
    void ReleaseBlockLists(std::span<const uint32_t> ids);
    void RetireBlockListWords(Range) const;
    void FinishEraseElements(uint32_t id, ElementDomain, std::span<const uint32_t> blocks);
    uint32_t AcquireId(Record &&);
    // Point a record's render primitives at its current material table.
    void RebindPrimitiveMaterials(const Record &);
    enum class RestoreMode {
        Clone, // Fill an empty record without render data or selection
        Replace,
        ReplacePositions, // Replace, but retain live render data if only positions changed among its inputs
    };
    // Return none, leaving a partial record, if the state lost pages.
    std::optional<Change> RestoreStored(StoredState &, const Record &stored, uint32_t id, RestoreMode);
    bool SetElementPrimitives(uint32_t id, std::span<const uint32_t> primitives);
    void SyncMirrors();
    // Copy point normals and clear triangle mesh normals before derivation.
    void InitializeVertexNormals(ElementSetRef, std::span<const vec3>);

    template<AttributeScalar T> const NamedAttribute &TypedAttribute(uint32_t attribute) const {
        const auto &entry = NamedAttributes.at(attribute);
        if (entry.Record == InvalidOffset || entry.Type != AttributeTypeOf<T>) throw std::invalid_argument("Attribute type differs from its access.");
        return entry;
    }
    NamedAttribute &WriteAttribute(uint32_t attribute);
    uint32_t AcquireAttribute(NamedAttribute &&);
    void IndexAttribute(uint32_t attribute);
};

decltype(auto) WithDomain(auto &arenas, MeshStore::ElementDomain domain, auto &&fn) {
    switch (domain) {
        case MeshStore::ElementDomain::Vertex: return fn(arenas.Vertices);
        case MeshStore::ElementDomain::Halfedge: return fn(arenas.FaceCorners);
        case MeshStore::ElementDomain::Edge: return fn(arenas.EdgeHalfedges);
        case MeshStore::ElementDomain::Face: return fn(arenas.FaceTriangles);
        case MeshStore::ElementDomain::Triangle: return fn(arenas.Triangles);
        case MeshStore::ElementDomain::None: std::unreachable();
    }
}
DomainBlocks BlocksOf(const MeshStore &, uint32_t id, MeshStore::ElementDomain);
constexpr MeshStore::ElementDomain ElementDomainOf(AttributeDomain domain) {
    switch (domain) {
        case AttributeDomain::Vertex: return MeshStore::ElementDomain::Vertex;
        case AttributeDomain::Edge: return MeshStore::ElementDomain::Edge;
        case AttributeDomain::Face: return MeshStore::ElementDomain::Face;
        case AttributeDomain::Corner: return MeshStore::ElementDomain::Halfedge;
    }
    std::unreachable();
}
// Map corners to their vertices for selection.
constexpr Element ElementOf(AttributeDomain domain) { return domain == AttributeDomain::Face ? Element::Face : domain == AttributeDomain::Edge ? Element::Edge :
                                                                                                                                                 Element::Vertex; }
constexpr AttributeDomain AttributeDomainOf(Element element) { return element == Element::Face ? AttributeDomain::Face : element == Element::Edge ? AttributeDomain::Edge :
                                                                                                                                                    AttributeDomain::Vertex; }
// The selectable elements and their domains, in selection mask order.
constexpr std::array SelectionElements{Element::Vertex, Element::Edge, Element::Face};
constexpr std::array SelectionDomains{MeshStore::ElementDomain::Vertex, MeshStore::ElementDomain::Edge, MeshStore::ElementDomain::Face};
constexpr uint32_t SelectionIndexOf(Element element) { return uint32_t(std::countr_zero(uint32_t(element))); }
auto &DomainSet(auto &record, MeshStore::ElementDomain domain) {
    switch (domain) {
        case MeshStore::ElementDomain::Vertex: return record.Vertices;
        case MeshStore::ElementDomain::Halfedge: return record.FaceCorners;
        case MeshStore::ElementDomain::Edge: return record.EdgeData;
        case MeshStore::ElementDomain::Face: return record.FaceData;
        case MeshStore::ElementDomain::Triangle: return record.TriangleData;
        case MeshStore::ElementDomain::None: std::unreachable();
    }
}
decltype(auto) MeshStore::WithRenderDomain(const Record &r, uint32_t topology, auto &&fn) const {
    const auto domain = RenderDomain(topology);
    return WithDomain(Buffers, domain, [&](const auto &arena) { return fn(arena, DomainSet(r, domain)); });
}

auto &RenderSetOf(auto &record, RenderSet set) {
    switch (set) {
        case RenderSet::Meshlets: return record.MeshletData;
        case RenderSet::Primitives: return record.PrimitiveData;
        case RenderSet::Groups: return record.GroupData;
    }
    std::unreachable();
}
decltype(auto) WithPayload(auto &render, auto &record, RenderPayload payload, auto &&fn) {
    switch (payload) {
        case RenderPayload::TriangleIds: return fn(render.MeshletTriangleIds, record.MeshletTriangles);
        case RenderPayload::VertexCorners: return fn(render.MeshletVertexCorners, record.MeshletVertices);
        case RenderPayload::LocalTriangles: return fn(render.MeshletLocalTriangles, record.MeshletLocalTriangles);
        case RenderPayload::GroupClusters: return fn(render.GroupClusterIds, record.GroupClusters);
    }
    std::unreachable();
}
inline MeshletPayloadBases PayloadBasesOf(const MeshStore::Record &record) { return {record.MeshletTriangles.Values.Offset, record.MeshletVertices.Values.Offset, record.MeshletLocalTriangles.Values.Offset}; }

const MeshStore::Record *TryRecordOf(const state::Registry &, state::Entity);
const MeshStore::Record &RecordOf(const state::Registry &, state::Entity);
// Capture the drawn record before editing.
MeshStore::Record &EditRecordOf(state::Registry &, state::Entity);
