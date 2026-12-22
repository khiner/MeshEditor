#include "graph/Cook.h"
#include "animation/AnimationChanges.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "graph/GeometryCache.h"
#include "graph/OccurrenceImages.h"
#include "graph/OpNodes.h"
#include "graph/PointOperations.h"
#include "render/MeshletBoundsRefit.h"
#include "render/Textures.h"
#include "scene/Instance.h"
#include "timeline/Timeline.h"
#include "viewport/InteractionComponents.h"

#include "File.h"
#include "TransformMath.h"
#include "Variant.h"
#include "assets/MeshImport.h"
#include "gltf/GltfScene.h"
#include "gpu/ElementRepairJob.h"
#include "gpu/InstanceJob.h"
#include "graph/ModelResults.h"
#include "image/ImageDecode.h"
#include "image/ImageEncode.h"
#include "mesh/AttributeFields.h"
#include "mesh/BeautifyFaces.h"
#include "mesh/ElementWorkSort.h"
#include "mesh/GeometryRefresh.h"
#include "mesh/LevelSet.h"
#include "mesh/MeshChanges.h"
#include "mesh/MeshClone.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshTopologyEdit.h"
#include "mesh/Neighborhood.h"
#include "mesh/NormalDeriveGpu.h"
#include "mesh/Primitives.h"
#include "mesh/RecalculateNormals.h"
#include "mesh/Region.h"
#include "mesh/ScratchPasses.h"
#include "mesh/SharpnessOperations.h"
#include "mesh/Simplify.h"
#include "mesh/Unsubdivide.h"
#include "mesh/Unwrap.h"
#include "metal/Upscale.h"
#include "ml/Models.h"
#include "ml/Scene.h"
#include "object/PendingSync.h"
#include "ops/Evaluate.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/MaterialComponents.h"
#include "render/MeshTopologyRepair.h"
#include "render/MeshletBuildGpu.h"
#include "render/ObjectGeometry.h"
#include "render/Pipelines.h"
#include "render/RenderChanges.h"
#include "render/SceneUpdates.h"
#include "scene/SceneChanges.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "viewport/FrameState.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportEvents.h"

using state::On;

namespace graph {
// Replaced identifies the live record to release at publication, if any.
// Rendered indicates whether the cached state includes the mesh's current render records.
struct ExactState {
    store::Hash128 State;
    uint32_t Replaced;
    bool Rendered;
};
struct SurfaceMotion {
    bool Limit{}, Preview{};
    state::Entity Source;
    uint32_t CageSize;
    Range Control{};
    std::vector<SubdivisionStencil> Stages;
};
struct CookPass {
    // Exact restore requires a single mesh to have made all writes since the cached state.
    state::Entity Mesh{state::Null};
    std::optional<store::Hash128> End;
    std::vector<ExactState> Exact;
    bool DependsOnEarlierCooks{};
    bool Capture{};
    uint32_t SurfaceShare{1};
    std::set<state::Entity> Cages;
    ShapeTarget ShapeCage{};
    std::map<state::Entity, uint32_t> Previews;
    std::unique_ptr<BufferArena<uint32_t>> Weights;
    std::map<state::Entity, SurfaceMotion> Motion;
    void Forget(state::Entity mesh) {
        if (auto old = Motion.extract(mesh)) {
            for (const auto &stage : old.mapped().Stages) Weights->Release(stage.Data);
            Weights->Release(old.mapped().Control);
        }
    }
};
void Reset(CookPass &pass, state::Registry &) { pass = {}; }
void ListExact(state::Registry &r, state::Entity mesh, const ExactState &kept) {
    if (auto &pass = r.Resources.get<CookPass>(); kept.State != store::Hash128{} && pass.Mesh == mesh && !std::ranges::contains(pass.Exact, kept.State, &ExactState::State)) pass.Exact.push_back(kept);
}
// Replay starts from the topology at the base of the step.
// Replacing or dropping cached topology can change later restore decisions.
void ReplaceKeptTopology(state::Registry &r) { r.Resources.get<CookPass>().DependsOnEarlierCooks = true; }
struct CookTime {
    double Frame{};
    double Fps{};
};
void Reset(CookTime &time, state::Registry &) { time = {}; }
// Index only changed Source nodes at each finish to avoid scanning every source.
struct PendingSources {
    state::DirtySet Changed;
    std::map<uint32_t, std::vector<state::Entity>> ByRecord;
};
void Reset(PendingSources &pending, state::Registry &) { pending.ByRecord.clear(); }
void Reset(OccurrenceImages &images, state::Registry &) { images.Images.clear(); }
OccurrenceImages &CurrentImages(state::Registry &r) {
    auto &images = r.Resources.get<OccurrenceImages>();
    if (images.Epoch != r.Epoch) {
        Reset(images, r);
        images.Epoch = r.Epoch;
    }
    return images;
}

using namespace action::mesh;
namespace {
// Capture current mesh storage for pending sources of `record` or all pending sources for InvalidOffset.
void FinishPendingSourceStates(state::Registry &r, uint32_t record) {
    auto &pending = r.Resources.get<PendingSources>();
    const auto pending_record = [&](state::Entity entity) {
        const auto *source = r.valid(entity) ? r.try_get<const SourceState>(entity) : nullptr;
        return source && source->State == store::Hash128{} ? source->StoreId : InvalidOffset;
    };
    for (const auto entity : pending.Changed) {
        if (const auto id = pending_record(entity); id != InvalidOffset) pending.ByRecord[id].push_back(entity);
    }
    std::optional<store::Hash128> state;
    const auto finish = [&](uint32_t id, std::span<const state::Entity> entities) {
        for (const auto entity : entities) {
            // A source may have changed records or finished since indexing.
            if (pending_record(entity) != id) continue;
            if (!state) state = r.Resources.get<MeshStore>().KeepState();
            r.replace<SourceState>(entity, *state, id);
        }
    };
    if (record == InvalidOffset) {
        for (const auto &[id, entities] : std::exchange(pending.ByRecord, {})) finish(id, entities);
    } else if (const auto found = pending.ByRecord.find(record); found != pending.ByRecord.end()) {
        const auto entities = std::move(found->second);
        pending.ByRecord.erase(found);
        finish(record, entities);
    }
    pending.Changed.clear();
}

struct DrawnEdits;
// Refresh only Unrefreshed vertices when render records are stale.
struct DrawnRecord {
    uint32_t Record;
    DrawnEdits *Edits;
    bool NormalsStale{};
    std::optional<PositionOperationChange> Unrefreshed{};
};
struct CookRound;
// Return the input record for unchanged operations.
using Outcome = std::expected<uint32_t, NodeFault>;
// For kept edits, repair drawn records before saving state.
// Extruded and Created are optional outputs for extrusion vertices and new records.
struct StagedTask {
    MeshTopologyTask Task;
    DrawnEdits *Drawn{};
    std::vector<ExtrusionSource> *Extruded{};
    bool Kept{};
    std::optional<Outcome> *Created{};
};
// Later plans read this round's results.
// Set Keeps to save mesh storage in the next round's Kept field.
struct StageRound {
    std::vector<std::vector<StagedTask>> Stages;
    std::vector<std::function<void(StageRound &)>> Later;
    bool Keeps{};
    store::Hash128 Kept{};
};
// Pass the planned outcome, or Ran by default, to Take after the step completes.
struct StepNode {
    Outcome Ran{};
    std::optional<Outcome> Planned{};
    std::function<void(const Outcome &)> Take{};
};
// Submit the read chain before running dependent plans.
// Release temporary attributes after the round submits.
struct Step {
    mtl::BufferContext &Buffers;
    std::optional<mtl::ComputeChain> Reads{};
    bool Waits{};
    std::vector<uint32_t> Temporaries{};
    // Batch changed triangles into one repair after all edits.
    std::vector<std::pair<state::Entity, FaceTriangles>> Repairs{};
    StageRound First{};
    std::deque<StepNode> Nodes{};
    std::vector<uint32_t> ToPoints{};
    PointBatch Points{};
};

mtl::ComputeChain &ReadsOf(Step &step) {
    if (!step.Reads) step.Reads.emplace(step.Buffers);
    return *step.Reads;
}

// Absent masks select every element.
struct Masks {
    std::optional<GeometryMasks> In;
    Element Domain{Element::Vertex};
    // Publish copies the emitted selection to the output record.
    bool Publish{};
    // Null for inputs without current render records.
    DrawnEdits *Drawn{};
    CookRound &Round;
    Step &Step;
    // Batch each stage across all meshes in the step.
    StageRound &Topology;
    // Only the first round can supply a deferred outcome.
    std::optional<Outcome> *Planned{};
    // Topology tasks write linked outputs to hidden attributes.
    TopologyOutputs Outputs{};
};
Masks Later(const Masks &m, StageRound &later) { return {.In = m.In, .Domain = m.Domain, .Publish = m.Publish, .Drawn = m.Drawn, .Round = m.Round, .Step = m.Step, .Topology = later, .Outputs = m.Outputs}; }

struct Operand {
    uint32_t Attribute{InvalidOffset};
    std::optional<NumericValue> Constant;
};
struct NodeSelection {
    // A linked field or constant overrides the literal.
    std::optional<Operand> Field;
    // Null selects every element.
    const InlineSelection *Literal{};
    // Use the attribute domain, Vertex for scalar values and constants, or the literal's original domain.
    Element Domain{Element::Vertex};
};

// InvalidOffset denotes an absent attribute.
struct SocketValue {
    DataType Type{DataType::Geometry};
    // The cook owns records with a null MeshEntity and borrows all others read-only.
    state::Entity MeshEntity{state::Null};
    state::Entity Subgraph{state::Null};
    state::Entity Object{state::Null}; // Local coordinate space, or null for the graph's mesh space
    uint32_t Instance{InvalidOffset}; // Record placed at each point, or InvalidOffset for empty points
    union {
        uint32_t Record{InvalidOffset};
        uint32_t Attribute;
        ImageValue Image;
        AttributeValue Value;
        uint32_t Text; // Index into the cook's Texts
    };
    bool Borrowed() const { return Type == DataType::Geometry && MeshEntity != state::Null; }
};
// Edited arena blocks, gathered before erasure releases empty blocks.
struct EditedBlocks {
    std::vector<uint32_t> Vertices, Faces, Corners;
};

// Include surviving vertices and edges with changed incidence.
void AppendEditedBlocks(EditedBlocks &edited, const MeshStore &meshes, const MeshTopologyEdit &edit) {
    using Domain = MeshStore::ElementDomain;
    const auto &storage = edit.Chain.Scratch;
    edited.Corners.append_range(edit.OldCornerBlocks);
    if (edit.Repair) {
        edited.Vertices.append_range(meshes.ArenaBlocks(edit.StoreId, Domain::Vertex, storage, edit.Repair->Elements[0]));
        edited.Faces.append_range(meshes.ArenaBlocks(edit.StoreId, Domain::Face, storage, edit.Repair->Elements[2]));
        if (meshes.Get(edit.StoreId).NormalSectors.Count) edited.Corners.append_range(meshes.ArenaBlocks(edit.StoreId, Domain::Halfedge, storage, edit.Repair->Elements[1]));
    }
    edited.Vertices.append_range(meshes.ArenaBlocks(edit.StoreId, Domain::Vertex, storage, edit.Output->Retired[0]));
    edited.Faces.append_range(meshes.ArenaBlocks(edit.StoreId, Domain::Face, storage, edit.Output->Retired[1]));
}

void UpdatePoseMembership(state::Registry &r, uint32_t store_id, EditedBlocks edited) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(store_id);
    auto &[vertices, faces, corners] = edited;
    SortUnique(vertices);
    SortUnique(faces);
    SortUnique(corners);
    const auto update = [&](const auto &arena, ElementSetRef set, const auto &blocks, auto &...stores) {
        const auto members = arena.Blocks.Buffer.template GetSpan<MeshElementBlock>();
        const auto present = [&](uint32_t block) {
            return block < members.size() && members[block].Owner == set.Index && members[block].Count;
        };
        const auto revision = set ? arena.Set(set).Revision : 0u;
        (stores.UpdateBlocks(store_id, revision, blocks, present), ...);
    };
    update(a.Vertices, record.Vertices, vertices, buffers.VertexBounds, buffers.PosedPositions, buffers.PosedMorphNormalDeltas, buffers.PosedVertexNormals);
    update(a.FaceTriangles, record.FaceData, faces, buffers.PosedFaceNormals);
    const auto corner_members = a.FaceCorners.Blocks.Buffer.GetSpan<MeshElementBlock>();
    const auto has_sectors = [&](uint32_t block) {
        return record.NormalSectors.Count && block < corner_members.size() && corner_members[block].Owner == record.FaceCorners.Index && corner_members[block].Count;
    };
    buffers.PosedSectors.UpdateBlocks(store_id, meshes.GetDerived(store_id).NormalRevision, corners, has_sectors);
}

// Allocate ElementRepairMark work from the repair chain's scratch space.
struct ElementMarks {
    ElementWork Work;
    uint32_t Domain;
};
// Requires an edit with a repair.
std::array<ElementMarks, 4> RepairMarks(const MeshTopologyEdit &edit) {
    return {{{edit.Repair->Elements[0], 0u}, {edit.Output->Retired[0], 0u}, {edit.RetiredEdges, 1u}, {edit.Repair->Elements[1], 2u}}};
}

// Track changes to point and line ownership for each drawn record.
struct DrawnRepair {
    state::Entity Entity;
    uint32_t StoreId;
    EditedBlocks Edited;
    std::vector<ElementMarks> Marked;
};
// Refresh pose membership, mesh bindings, point and line owners, and selection summaries after edits.
void RepairDrawnElements(state::Registry &r, mtl::ComputeChain &chain, std::span<DrawnRepair> repairs) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto &a = meshes.Arenas();
    const auto &pipelines = GetMeshPipelines(r);
    // Clear all bit ranges for changes in vertex and edge visibility in one fill.
    std::vector<ElementRepairJob> marks(repairs.size());
    std::vector<std::array<uint32_t, 2>> counts(repairs.size());
    uint32_t words = 0u;
    for (size_t i = 0u; i < repairs.size(); ++i) {
        auto &repair = repairs[i];
        UpdatePoseMembership(r, repair.StoreId, std::move(repair.Edited));
        RefreshMeshBinding(r, repair.StoreId);
        if (repair.Marked.empty()) continue;
        const auto &owner = meshes.Get(repair.StoreId);
        auto &mark = marks[i];
        mark = {
            .Connectivity = meshes.GetConnectivityRef(repair.StoreId),
            .MembershipSlot = {a.Vertices.Blocks.Buffer.Slot, a.EdgeHalfedges.Blocks.Buffer.Slot},
            .Bound = {a.Vertices.HandleBound(owner.Vertices), a.EdgeHalfedges.HandleBound(owner.EdgeData)},
            .Owners = {meshes.Render().ElementMeshlets[2].Ref(owner.ElementMeshlets[2]), meshes.Render().ElementMeshlets[1].Ref(owner.ElementMeshlets[1])},
            .OwnerBound = {owner.ElementMeshlets[2].Count * MeshElementBlockSize, owner.ElementMeshlets[1].Count * MeshElementBlockSize},
        };
        for (uint32_t d = 0u; d < 2u; ++d) {
            counts[i][d] = (std::max(mark.Bound[d], mark.OwnerBound[d]) + 31u) / 32u;
            mark.Added[d] = words;
            mark.Removed[d] = words + std::max(counts[i][d], 1u);
            words += 2u * std::max(counts[i][d], 1u);
        }
    }
    if (words) {
        const auto first = chain.Scratch.Allocate(words).Offset;
        FillScratch(chain, pipelines, std::array{ScratchFillRun{first, words, 0u}});
        // Every marked work is one job, with one tile per occupied block.
        std::vector<ElementRepairJob> jobs;
        std::vector<uint32_t> tiles;
        for (size_t i = 0u; i < repairs.size(); ++i) {
            if (repairs[i].Marked.empty()) continue;
            auto &mark = marks[i];
            for (uint32_t d = 0u; d < 2u; ++d) {
                mark.Added[d] += first;
                mark.Removed[d] += first;
            }
            for (const auto [work, domain] : repairs[i].Marked) {
                const auto blocks = WorkBlockCount(chain.Scratch, work);
                if (!blocks) continue;
                mark.Work = work;
                mark.WorkDomain = domain;
                jobs.push_back(mark);
                tiles.push_back(blocks);
            }
        }
        mtl::GatherPass(chain, pipelines[MeshPass::ElementRepairMark], std::span{jobs}, tiles, MeshElementBlockSize);
    }
    r.Resources.get<GpuSceneState>().EditSelectionDirty = true;
    std::vector<ElementMeshletRepair> element_repairs;
    if (words) {
        chain.Submit();
        const auto handles = [&](uint32_t offset, uint32_t count) { return SetBitHandles(chain.Scratch.Get({offset, count})); };
        for (size_t i = 0u; i < repairs.size(); ++i) {
            if (repairs[i].Marked.empty()) continue;
            for (const uint32_t d : {0u, 1u}) element_repairs.push_back({.StoreId = repairs[i].StoreId, .Topology = 2u - d, .Added = handles(marks[i].Added[d], counts[i][d]), .Removed = handles(marks[i].Removed[d], counts[i][d])});
        }
    }
    RepairElementMeshlets(r, chain, element_repairs);
    chain.Submit();
    std::vector<state::Entity> entities;
    for (const auto &repair : repairs) {
        auto &repaired = meshes.WriteRecord(repair.StoreId);
        uint32_t mask = 0u;
        for (uint32_t t = 0u; t < 3u; ++t) {
            if (repaired.ElementMeshletBlockCounts[t]) mask |= 1u << t;
        }
        repaired.RenderTopologies = mask ? mask : 4u;
        entities.push_back(repair.Entity);
    }
    RefreshElementSelectionSummaries(r, entities);
}

// Repair the final topology once per drawn record.
struct AccumulatedTopologyEdits {
    AccumulatedTriangleEdits Triangles;
    EditedBlocks Blocks;
    // Mark potential changes to point and line visibility by vertex, edge and representative halfedge handle.
    std::array<std::vector<uint32_t>, 3> Marked;
    bool Edited{};
};

// Allocate one compute chain on first use, with one lane per record across all meshes.
struct CookRound {
    explicit CookRound(mtl::BufferContext &buffers) : Buffers(buffers) {}
    mtl::BufferContext &Buffers;
    std::optional<mtl::ComputeChain> Pending;
    // Keep clone and restore readers alive through submission.
    MeshStore::StateReaders Readers;
    // Deferred meshes refresh their restored positions separately.
    std::vector<MeshStore::Change> Restored;
    std::vector<state::Entity> Deferred;
    std::vector<uint32_t> Unselected;
    // Sorted records pending normal, tessellation and bounds updates.
    std::vector<uint32_t> Moved;
    // Restrict refresh to the vertices moved by mesh or mask edits.
    std::vector<std::pair<uint32_t, PositionOperationChange>> Partial;
    std::vector<DrawnRecord> Drawn;
    // Release temporary attributes after submission.
    std::vector<uint32_t> Temporaries;
    // Bind fixed-size pages directly for image copies and start at offset zero in each page.
    std::vector<mtl::Buffer> TexelPages;
    uint64_t Texels{};
    // Scratch bytes at the last budget check since submission.
    uint64_t Scratch{};
    // Rebuild clone selection indexes after submission.
    std::vector<uint32_t> Cloned;
    // Derive shading for new records before other work.
    bool Unshaded{};
    // Reset each clone's edit state from its pending Source after submission.
    std::vector<std::pair<uint32_t, uint32_t>> Reset;
    // Batch render repairs after submission.
    std::vector<std::pair<state::Entity, FaceTriangles>> Repairs;
};

// Accumulate in-place edits since the last render update.
struct DrawnEdits {
    state::Entity Entity{state::Null};
    AccumulatedTopologyEdits Topology;
    std::vector<Range> Moved;
    // Refresh restored positions together with moved vertices.
    MeshStore::Change Restored;
    // Last node before render repair.
    bool Last{};
    bool Recorded{};
};
bool RepairsOwnEdit(const DrawnEdits &drawn) { return drawn.Last && !drawn.Topology.Edited; }

bool RetiresAll(const MeshStore &meshes, uint32_t store_id, const AccumulatedTopologyEdits &accumulated) {
    return accumulated.Triangles.ClusterCount == meshes.Get(store_id).Level0Count;
}

// After retiring all finest clusters, rebuild from scratch because later triangles lack render owners.
void AccumulateChanged(state::Registry &r, DrawnEdits &drawn, uint32_t id, const BufferArena<uint32_t> &storage, ElementWork triangles) {
    if (!RetiresAll(r.Resources.get<const MeshStore>(), id, drawn.Topology)) AccumulateChangedTriangles(r, drawn.Topology.Triangles, id, storage, triangles);
    drawn.Topology.Edited = true;
}

void AccumulateEdit(state::Registry &r, AccumulatedTopologyEdits &accumulated, const MeshTopologyEdit &edit) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    accumulated.Edited |= bool(edit.Output);
    if (!edit.Output || RetiresAll(meshes, edit.StoreId, accumulated)) return;
    AccumulateTriangleEdits(r, accumulated.Triangles, edit);
    AppendEditedBlocks(accumulated.Blocks, meshes, edit);
    if (!edit.Repair) return;
    for (const auto [work, domain] : RepairMarks(edit)) {
        auto &words = accumulated.Marked[domain];
        ForEachWorkBlock(edit.Chain.Scratch, work, [&](uint32_t block, auto masks) {
            if (words.size() < (block + 1u) * MeshElementBlockWords) words.resize((block + 1u) * MeshElementBlockWords);
            for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) words[block * MeshElementBlockWords + w] |= masks[w];
        });
    }
}

std::optional<MeshStore::SelectionUpdate> RestoredSelection(const MeshStore &meshes, uint32_t id, const MeshStore::Change &restored) {
    if (!meshes.Get(id).SelectionSummary.Count || std::ranges::all_of(std::span{restored.Blocks}.first(3u), [](const auto &blocks) { return blocks.empty(); })) return {};
    MeshStore::SelectionUpdate update{.StoreId = id};
    for (uint32_t d = 0u; d < 3u; ++d) {
        update.Blocks[d] = restored.Blocks[d];
        SortUnique(update.Blocks[d]);
    }
    return update;
}

// Return the repair to run after submission.
// Set `retessellate` for faces moved without a refresh.
std::function<void()> RecordDrawnRefresh(state::Registry &r, mtl::ComputeChain &chain, std::span<const DrawnRecord> drawn, bool retessellate) {
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<std::vector<Range>> ranges(drawn.size());
    std::vector<MeshVertexChanges> changes;
    std::vector<state::Entity> moved;
    std::vector<MeshStore::SelectionUpdate> restored;
    for (size_t i = 0u; i < drawn.size(); ++i) {
        const auto record = drawn[i].Record;
        auto *edits = drawn[i].Edits;
        auto &own = ranges[i];
        own = std::exchange(edits->Moved, {});
        const bool any_moved = !own.empty();
        own.append_range(edits->Restored.VertexRanges);
        const bool ranged = !own.empty();
        CoalesceRanges(own);
        own = meshes.LiveVertexRanges(record, own);
        // A restore's blocks refresh without ranges.
        if (!ranged || !own.empty()) changes.push_back({edits->Entity, own, {}, retessellate});
        if (any_moved && !own.empty()) moved.push_back(edits->Entity);
        if (auto update = RestoredSelection(meshes, record, edits->Restored)) restored.push_back(std::move(*update));
        edits->Restored = {};
    }
    auto repair = RefreshEditedPositions(r, chain, changes);
    // Refit meshlets before replacing any during triangle repair.
    if (!moved.empty()) PublishEditedPositions(r, chain, moved);
    if (!restored.empty()) meshes.UpdateSelection(r, chain, restored);
    return repair;
}

bool RefreshPending(const DrawnEdits &drawn) {
    return !drawn.Moved.empty() || !drawn.Restored.VertexRanges.empty() || std::ranges::any_of(drawn.Restored.Blocks, [](const auto &blocks) { return !blocks.empty(); });
}

// Retessellate around restored positions when retaining live render records.
// Repair changed triangles when `current` is set.
void RefreshDrawn(state::Registry &r, std::span<const DrawnRecord> drawn, bool current) {
    const auto pending = drawn | std::views::filter([](const DrawnRecord &record) { return RefreshPending(*record.Edits); }) | std::ranges::to<std::vector>();
    if (pending.empty()) return;
    mtl::ComputeChain chain{r.Resources.get<MeshStore>().BufferContext()};
    const bool retessellate = std::ranges::any_of(pending, [](const DrawnRecord &record) { return record.Edits->Restored.LiveRender; });
    if (auto repair = RecordDrawnRefresh(r, chain, pending, retessellate); repair && current) chain.AfterSubmit(std::move(repair));
    chain.Submit();
}

bool ReadsNormals(PositionEditOp op, const PositionOperationOptions &options) {
    const auto *program = std::get_if<PositionProgram>(&options.Input);
    return op == PositionEditOp::ShrinkFatten || (options.Randomize && options.Randomize->Normal > 0.f) || (program && (program->Call.Program.Needs & OpNeedsNormal));
}

mtl::ComputeChain &ChainOf(CookRound &round) {
    if (!round.Pending) round.Pending.emplace(round.Buffers);
    return *round.Pending;
}
// Defer reconciliation and return the position changes for the mesh refresh.
MeshStore::Change JoinRestore(state::Registry &r, CookRound &round, const MeshStore::Change &change, state::Entity mesh_entity) {
    round.Restored.push_back(change);
    round.Deferred.push_back(mesh_entity);
    return DeferredRestore(r, change, mesh_entity);
}

// A full refresh subsumes partial moves.
void MergeMoves(PositionOperationChange &into, const PositionOperationChange &change) {
    if (into.Every) return;
    if (change.Every) {
        into = change;
        return;
    }
    into.Vertices.append_range(change.Vertices);
    SortUnique(into.Vertices);
    into.Ranges.append_range(change.Ranges);
}

// Reconcile restores, derive shading and selection, and refresh each moved record once per submission.
// For stale render data, refresh as for undrawn records and accumulate retessellated triangles.
void SubmitRound(state::Registry &r, CookRound &round) {
    auto &meshes = r.Resources.get<MeshStore>();
    if (std::exchange(round.Unshaded, false)) ShadeNewMeshes(r);
    round.Readers = {};
    if (!round.Restored.empty()) {
        SortUnique(round.Deferred);
        ReconcileRestoredRecords(r, ChainOf(round), round.Restored, round.Deferred);
        round.Restored.clear();
        round.Deferred.clear();
    }
    if (!round.Unselected.empty()) meshes.EnsureSelectionState(r, ChainOf(round), round.Unselected);
    std::vector<DrawnRecord> current, stale;
    for (auto &drawn : std::exchange(round.Drawn, {})) (drawn.Unrefreshed ? stale : current).push_back(std::move(drawn));
    // Match retessellation order, with partial refreshes first.
    std::vector<std::pair<DrawnEdits *, uint32_t>> accumulated;
    std::vector<PositionRefresh> partial;
    std::vector<uint32_t> every;
    std::ranges::stable_partition(stale, [](const DrawnRecord &drawn) { return !drawn.Unrefreshed->Every; });
    for (const auto &drawn : stale) {
        if (drawn.Unrefreshed->Every) every.push_back(drawn.Record);
        else partial.push_back({drawn.Record, &*drawn.Unrefreshed});
        accumulated.emplace_back(drawn.Edits, drawn.Record);
    }
    const auto stale_partial = partial.size();
    for (const auto &[id, change] : round.Partial) partial.push_back({id, &change});
    std::vector<ElementWork> retessellated;
    if (!partial.empty()) retessellated = EncodePositionRefresh(r, ChainOf(round), partial);
    retessellated.resize(stale_partial);
    round.Partial.clear();
    if (!round.Moved.empty() || !every.empty()) {
        // Refresh planning reads faces on the host after the clone copy completes.
        if (std::ranges::any_of(round.Moved, [&](uint32_t id) { return std::ranges::contains(round.Cloned, id); })) round.Pending->Submit();
        auto ids = std::exchange(round.Moved, {});
        ids.append_range(every);
        const auto refreshed = EncodeRecordRefresh(r, ChainOf(round), ids);
        retessellated.append_range(std::span{refreshed}.last(every.size()));
    }
    if (!accumulated.empty()) {
        ChainOf(round).AfterSubmit([&r, &chain = ChainOf(round), accumulated = std::move(accumulated), retessellated = std::move(retessellated)] {
            for (size_t i = 0u; i < accumulated.size(); ++i) {
                const auto [edits, record] = accumulated[i];
                if (retessellated[i].Storage.Slot != InvalidSlot && ElementWorkCount(chain.Scratch, retessellated[i])) AccumulateChanged(r, *edits, record, chain.Scratch, retessellated[i]);
            }
        });
    }
    if (!current.empty()) {
        if (auto repair = RecordDrawnRefresh(r, ChainOf(round), current, true)) ChainOf(round).AfterSubmit(std::move(repair));
    }
    if (round.Pending) {
        // Keep pages alive through the last read.
        for (auto &page : std::exchange(round.TexelPages, {})) round.Pending->Retain(std::move(page));
        round.Pending->AfterSubmit([&r, &round] {
            if (auto repairs = std::exchange(round.Repairs, {}); !repairs.empty()) {
                RepairFaceRender(r, *round.Pending, repairs);
                round.Pending->Submit();
            }
        });
        round.Pending->Submit();
        round.Pending->ReleaseScratch();
    }
    round.Texels = round.Scratch = 0u;
    if (!round.Cloned.empty()) meshes.RebuildSelectionIndex(std::exchange(round.Cloned, {}));
    if (!round.Reset.empty()) {
        mtl::ComputeChain chain{meshes.BufferContext()};
        for (const auto [id, source] : round.Reset) meshes.ResetEditState(r, chain, id, source);
        chain.Submit();
        for (const auto [id, source] : std::exchange(round.Reset, {})) RefreshMeshBinding(r, id);
    }
    for (const auto attribute : std::exchange(round.Temporaries, {})) meshes.ReleaseAttribute(attribute);
    for (const auto id : std::exchange(round.Unselected, {})) RefreshMeshBinding(r, id);
}

// Reserve room for another mesh of the same size to limit the excess to one workspace.
// Include allocations for values gathered when recording pending lanes.
void SubmitPastBudget(state::Registry &r, CookRound &round) {
    if (!round.Pending) return;
    const uint64_t used = round.Pending->Scratch.Buffer.UsedSize + round.Pending->GatheredWords() * sizeof(uint32_t), last = used - std::exchange(round.Scratch, used);
    if (used + last > uint64_t(ScratchWordBudget) * sizeof(uint32_t)) SubmitRound(r, round);
}

// Refresh in the record's lane before reading normals or triangulation.
// Submit clones and partial refreshes first because planning requires host data.
void RefreshMoved(state::Registry &r, CookRound &round, uint32_t id) {
    if (std::ranges::contains(round.Partial, id, &std::pair<uint32_t, PositionOperationChange>::first)) return SubmitRound(r, round);
    const auto moved = std::ranges::lower_bound(round.Moved, id);
    if (moved == round.Moved.end() || *moved != id) return;
    if (std::ranges::contains(round.Cloned, id)) return SubmitRound(r, round);
    round.Moved.erase(moved);
    auto &chain = ChainOf(round);
    chain.Lane(id, [&] { EncodeRecordRefresh(r, chain, std::span{&id, 1u}); });
}

// Copy after refreshing normals and triangulation and continue in the same lane.
uint32_t CloneOnRound(state::Registry &r, CookRound &round, uint32_t record) {
    RefreshMoved(r, round, record);
    auto &chain = ChainOf(round);
    uint32_t clone;
    chain.Lane(record, [&] { clone = RecordClones(r, chain, std::array{record}).front(); });
    chain.JoinLane(clone, record);
    round.Cloned.push_back(clone);
    return clone;
}

void AfterRound(const Masks &m, std::function<void()> then) {
    m.Step.Waits = true;
    ReadsOf(m.Step).AfterSubmit(std::move(then));
}
// Return the input until `plan` supplies the outcome after the preceding passes.
Outcome PlanAfterRound(const Masks &m, uint32_t id, std::function<Outcome()> plan) {
    AfterRound(m, [planned = m.Planned, plan = std::move(plan)] {
        const auto outcome = plan();
        if (planned) *planned = outcome;
    });
    return id;
}

// Before normal reads, derive normals for drawn records and refresh undrawn records.
// Refresh stale drawn records separately and restrict deferred undrawn edits to moved vertices.
void RecordPositions(state::Registry &r, const Masks &masks, const PositionOperationTarget &target, PositionEditOp op, float factor, uint32_t repeat, const PositionOperationOptions &options, bool planned, const PositionPlan *plan = nullptr) {
    auto &meshes = r.Resources.get<MeshStore>();
    auto &round = masks.Round;
    const auto id = target.StoreId;
    auto *drawn = masks.Drawn;
    if (drawn) drawn->Recorded = true;
    auto listed = drawn ? std::ranges::find(round.Drawn, drawn, &DrawnRecord::Edits) : round.Drawn.end();
    if (ReadsNormals(op, options)) {
        if (listed != round.Drawn.end() && listed->NormalsStale) {
            ChainOf(round).Lane(id, [&] { EncodeDeriveRecordNormals(r, ChainOf(round), std::span{&id, 1u}); });
            listed->NormalsStale = false;
        } else if (!drawn) {
            RefreshMoved(r, round, id);
        }
    }
    auto &chain = ChainOf(round);
    std::optional<PositionOperationChange> edited;
    chain.Lane(id, [&] { edited = EncodePositionOperations(meshes, GetMeshPipelines(r), chain, target, op, factor, repeat, options, plan); });
    if (!edited) return;
    if (!drawn) {
        if (planned && !edited->Every) {
            round.Partial.emplace_back(id, std::move(*edited));
        } else if (const auto at = std::ranges::lower_bound(round.Moved, id); at == round.Moved.end() || *at != id) {
            round.Moved.insert(at, id);
        }
        return;
    }
    drawn->Moved.append_range(edited->Ranges);
    if (listed == round.Drawn.end()) listed = round.Drawn.insert(round.Drawn.end(), DrawnRecord{id, drawn});
    listed->NormalsStale = true;
    if (!drawn->Topology.Edited) return;
    if (listed->Unrefreshed) MergeMoves(*listed->Unrefreshed, *edited);
    else listed->Unrefreshed = std::move(*edited);
}

// Record immediately for CPU-only plans.
// For GPU inputs, wait for the preceding passes and any mesh reads on the step's chain.
void EditPositions(state::Registry &r, const Masks &masks, const PositionOperationTarget &target, PositionEditOp op, float factor, uint32_t repeat, const PositionOperationOptions &options) {
    const bool plans = PlansFromMesh(op, options);
    if (!std::holds_alternative<GeometryMasks>(target.Selection) && !plans) return RecordPositions(r, masks, target, op, factor, repeat, options, false);
    AfterRound(masks, [&r, masks, target, op, factor, repeat, options, plans] {
        if (!plans) return RecordPositions(r, masks, target, op, factor, repeat, options, true);
        RecordPositionPlan(r.Resources.get<const MeshStore>(), GetMeshPipelines(r), ReadsOf(masks.Step), target, op, options, [&r, masks, target, op, factor, repeat, options](std::shared_ptr<const PositionPlan> plan) { RecordPositions(r, masks, target, op, factor, repeat, options, true, plan.get()); });
    });
}

GeometrySelection Handles(const MeshStore &meshes, uint32_t id, const Masks &masks) { return masks.In ? ReadMasks(meshes, id, *masks.In) : AllHandles(Mesh{meshes, id}); }
SelectionSource SourceOf(const MeshStore &meshes, uint32_t id, const Masks &masks) { return masks.In ? SelectionSource{*masks.In} : SelectionSource{AllHandles(Mesh{meshes, id})}; }
TopologyInput InputOf(const Masks &masks) { return {masks.In ? std::optional<SelectionSource>{*masks.In} : std::nullopt, masks.Domain}; }
GeometrySelection Handles(const MeshStore &meshes, uint32_t id, const TopologyInput &input) {
    if (!input.In) return AllHandles(Mesh{meshes, id});
    if (const auto *listed = std::get_if<GeometrySelection>(&*input.In)) return *listed;
    return ReadMasks(meshes, id, std::get<GeometryMasks>(*input.In));
}

MeshTopologyTask Task(uint32_t id, MeshTopologyOp op, const TopologyInput &input, float param0 = 0.f, float param1 = 0.f, uint32_t flags = 0u) {
    MeshTopologyTask task{.SourceId = id, .Op = op, .Param0 = param0, .Param1 = param1, .Flags = flags};
    if (input.In) task.Selection = *input.In;
    else task.Flags |= TopologyFlagSelectAll;
    return task;
}
// Defer changed triangles to the next repair unless the edit repairs its own record.
void TakeShaded(state::Registry &r, const mtl::ComputeChain &chain, std::vector<std::pair<state::Entity, FaceTriangles>> &repairs, DrawnEdits &drawn, uint32_t id, const FaceTriangles &triangles) {
    if (RepairsOwnEdit(drawn)) repairs.emplace_back(drawn.Entity, triangles);
    else if (triangles.Count) AccumulateChanged(r, drawn, id, chain.Scratch, triangles.Triangles);
}
// Execute the stage across meshes and publish extrusion data and new record outcomes.
// Batch kept and self-repairing edits into one render repair and one element repair.
void ExecuteStage(state::Registry &r, std::vector<StagedTask> &stage) {
    const auto tasks = stage | std::views::transform([](StagedTask &staged) { return std::move(staged.Task); }) | std::ranges::to<std::vector>();
    const auto &meshes = r.Resources.get<const MeshStore>();
    // Read extrusion vertices before publication and assign their handles afterward.
    const auto extruded = [&](std::span<const MeshTopologyEdit> edits, uint32_t first) {
        for (uint32_t i = 0u; i < edits.size(); ++i) {
            if (auto *vertices = stage[first + i].Extruded) *vertices = edits[i].ExtrusionSources(r);
        }
    };
    const auto results = ExecuteGeometryTopology(r, tasks, [&](mtl::ComputeChain &chain, std::span<MeshTopologyEdit> edits, uint32_t first) {
        std::vector<std::pair<state::Entity, const MeshTopologyEdit *>> renders;
        std::vector<std::pair<DrawnEdits *, const MeshTopologyEdit *>> accumulated;
        std::vector<DrawnRepair> repairs;
        std::vector<const MeshTopologyEdit *> repaired;
        std::vector<state::Entity> built;
        for (uint32_t i = 0u; i < edits.size(); ++i) {
            const auto &edit = edits[i];
            const auto &staged = stage[first + i];
            if (staged.Extruded && edit.Output) {
                const auto handles = chain.Scratch.Get(edit.Output->Vertices);
                for (auto &vertex : *staged.Extruded) vertex.Output = handles[vertex.Output];
            }
            auto *drawn = staged.Drawn;
            if (!drawn || !edit.Output) continue;
            if (!staged.Kept && !RepairsOwnEdit(*drawn)) {
                accumulated.emplace_back(drawn, &edit);
                continue;
            }
            // Rebuild kept edits after completion if they retired every finest cluster.
            if (RetiresEveryCluster(r, edit)) {
                if (staged.Kept) built.push_back(drawn->Entity);
                else {
                    drawn->Topology.Edited = true;
                    drawn->Topology.Triangles.ClusterCount = meshes.Get(edit.StoreId).Level0Count;
                }
                continue;
            }
            if ((meshes.Get(edit.StoreId).RenderTopologies & 1u) != 0u || edit.AddedTriangleCount) renders.emplace_back(drawn->Entity, &edit);
            repairs.push_back({drawn->Entity, edit.StoreId});
            repaired.push_back(&edit);
        }
        if (!renders.empty()) RepairTopologyRender(r, chain, renders);
        for (const auto &[drawn, edit] : accumulated) AccumulateEdit(r, drawn->Topology, *edit);
        for (size_t i = 0u; i < repairs.size(); ++i) AppendEditedBlocks(repairs[i].Edited, meshes, *repaired[i]);
        MeshTopologyEdit::FinishAll(r, edits | std::views::transform([](MeshTopologyEdit &edit) { return &edit; }) | std::ranges::to<std::vector>());
        for (size_t i = 0u; i < repairs.size(); ++i) {
            if (repaired[i]->Repair) repairs[i].Marked = RepairMarks(*repaired[i]) | std::ranges::to<std::vector>();
        }
        if (!repairs.empty()) RepairDrawnElements(r, chain, repairs);
        BuildMeshlets(r, chain, built, {}); }, extruded);
    for (size_t i = 0u; i < stage.size(); ++i) {
        if (auto *created = stage[i].Created) *created = results[i].Changed ? Outcome{results[i].GeometryId} : std::unexpected(NodeFault::Empty);
    }
}
void PublishInput(state::Registry &r, uint32_t id, const Masks &masks) {
    if (!masks.Publish || !masks.In) return;
    AfterRound(masks, [&r, id, masks] {
        auto &chain = ChainOf(masks.Round);
        chain.Lane(id, [&] { r.Resources.get<MeshStore>().SelectMasks(r, chain, id, *masks.In); });
    });
}
// Return the input record and execute dependent tasks in order across meshes.
// Each linked output accumulates the union of elements created by the tasks.
// Use `extruded` for extrusion vertices and `kept` to save the final state.
Outcome ExecuteStages(state::Registry &r, std::span<MeshTopologyTask> tasks, const Masks &masks, std::vector<ExtrusionSource> *extruded = nullptr, bool kept = false) {
    if (masks.Publish) {
        for (auto &task : tasks) PublishStoreSelection(r.Resources.get<const MeshStore>(), task);
    }
    for (auto &task : tasks) task.NodeOutputs = masks.Outputs;
    auto &stages = masks.Topology.Stages;
    if (stages.size() < tasks.size()) stages.resize(tasks.size());
    for (size_t stage = 0u; stage < tasks.size(); ++stage) stages[stage].push_back({tasks[stage], masks.Drawn, extruded, kept});
    // Position edits reference the original topology.
    if (masks.Drawn) {
        masks.Drawn->Recorded = true;
        ReleaseMeshEditWork(r, masks.Drawn->Entity);
    }
    return tasks.front().SourceId;
}
Outcome Stage(state::Registry &r, std::optional<MeshTopologyTask> task, const Masks &masks) {
    if (!task) return std::unexpected(NodeFault::Selection);
    return ExecuteStages(r, std::span{&*task, 1u}, masks);
}
Outcome Execute(state::Registry &r, uint32_t id, const Masks &masks, std::function<std::optional<MeshTopologyTask>()> plan) {
    return PlanAfterRound(masks, id, [&r, masks, plan = std::move(plan)] { return Stage(r, plan(), masks); });
}
// AddPrimitives uses the input elements as its selection.
std::optional<MeshTopologyTask> PlannedTask(state::Registry &r, uint32_t id, const TopologyInput &input, auto &&plan) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto selection = Handles(meshes, id, input);
    std::optional<MeshTopologyTask> task = plan(Mesh{meshes, id}, selection);
    if (task && task->Op == MeshTopologyOp::AddPrimitives) task->Selection = selection;
    return task;
}
// Return the input record until `take` converts the result of `then` to a planned outcome.
template<typename Read> Outcome AfterReads(uint32_t id, const Masks &masks, auto &&record, std::function<Outcome(Read)> take) {
    masks.Step.Waits = true;
    record(ReadsOf(masks.Step), [planned = masks.Planned, take = std::move(take)](Read read) {
        const auto outcome = take(std::move(read));
        if (planned) *planned = outcome;
    });
    return id;
}
// Return whether any attributes remain.
bool ReleaseAttributes(MeshStore &meshes, uint32_t id, auto discard) {
    std::vector<uint32_t> held;
    bool keep = false;
    meshes.ForEachNamedAttribute(id, [&](uint32_t index, const NamedAttribute &a) {
        if (discard(a)) held.push_back(index);
        else keep = true;
    });
    for (const auto index : held) meshes.ReleaseAttribute(index);
    return keep;
}

// Preserve point handles for material attributes. Transform-only placements need no point storage.
void FinishPlacementPoints(state::Registry &r, std::span<const uint32_t> ids) {
    std::vector<MeshTopologyTask> tasks;
    auto &store = r.Resources.get<MeshStore>();
    for (const auto id : ids) {
        if (store.Get(id).PointData.Count) store.ReplacePointData(id, {});
        const bool keep = ReleaseAttributes(store, id, std::not_fn(&NamedAttribute::PublicVertex));
        if (!keep && Mesh{store, id}.VertexCount()) tasks.push_back(Task(id, MeshTopologyOp(uint32_t(DeleteMode::Vertices)), {}));
    }
    if (!tasks.empty()) ExecuteGeometryTopology(r, tasks);
}
// Measure from `reference` or the first selected vertex.
Outcome Reposition(state::Registry &r, uint32_t id, const Masks &masks, PositionEditOp op, float factor, uint32_t repeat, const PositionOperationOptions &options = {}, const Affine &world = {}, uint32_t reference = InvalidOffset) {
    if (options.Shape && !FindLayer(r.Resources.get<const MeshStore>().Get(id).Shapes, options.Shape)) return std::unexpected(NodeFault::Parameter);
    const PositionOperationTarget target{.StoreId = id, .Selection = masks.In ? SelectionSource{*masks.In} : SelectionSource{}, .World = world, .Reference = reference, .Every = !masks.In};
    EditPositions(r, masks, target, op, factor, repeat, options);
    return id;
}
// Rotate corner UVs or colors clockwise for 0, counterclockwise for 1, and reverse them for 2.
Outcome EditFaceAttributes(state::Registry &r, uint32_t id, const Masks &masks, bool colors, uint32_t uv_set, uint32_t operation) {
    if (uv_set >= MeshStore::MaxUvSets) return std::unexpected(NodeFault::Parameter);
    if (masks.Drawn) masks.Drawn->Recorded = true;
    AfterRound(masks, [&r, id, masks, colors, uv_set, operation] {
        auto &meshes = r.Resources.get<MeshStore>();
        auto &chain = ChainOf(masks.Round);
        const PositionOperationTarget target{.StoreId = id, .Selection = SourceOf(meshes, id, masks)};
        chain.Lane(id, [&] {
            const auto change = EncodeFaceAttributeOperation(meshes, GetMeshPipelines(r), chain, target, colors, uv_set, operation);
            if (!masks.Drawn || !change) return;
            const auto &a = meshes.Arenas();
            const auto &record = meshes.Get(id);
            const auto &faces = change->Faces;
            const auto bound = std::min(faces.Incidence, a.Triangles.Set(record.TriangleData).BlockCount);
            const auto handles = a.Triangles.HandleBound(record.TriangleData);
            chain.Scratch.ReserveAdditional(1u + ElementWorkWords(handles, bound) + SortElementWorkWords(WorkCapacity(handles, bound)));
            chain.AfterSubmit([&r, &chain, &round = masks.Round, drawn = masks.Drawn, id, triangles = EncodeFaceTriangles(r, chain, id, faces)] mutable {
                triangles.Finish(chain);
                TakeShaded(r, chain, round.Repairs, *drawn, id, triangles);
            });
        });
    });
    return id;
}
uint32_t Axes(bool x, bool y, bool z) { return uint32_t(x) | uint32_t(y) << 1u | uint32_t(z) << 2u; }

// InvalidOffset selects the constant parameter unless a position edit evaluates a program per vertex.
struct LinkedAttributes {
    std::array<uint32_t, MaxInputs> Attributes;
    std::array<std::optional<PositionProgram>, MaxInputs> Programs;
    template<auto M> uint32_t Of() const { return Attributes[ParameterSocket<M>]; }
};
template<typename K> constexpr auto ElementSockets = [] {
    constexpr auto sockets = KindSockets(KindOf<K>);
    constexpr auto per_element = [](const Socket &socket) { return socket.Varies && socket.Field != NoField; };
    std::array<uint16_t, std::ranges::count_if(sockets, per_element)> found{};
    for (uint16_t s = 0u, n = 0u; s < sockets.size(); ++s) {
        if (per_element(sockets[s])) found[n++] = s;
    }
    return found;
}();
// Returns the attribute when its domain and type match, or InvalidOffset for a constant.
std::expected<uint32_t, NodeFault> ElementParameter(const MeshStore &meshes, uint32_t attribute, AttributeDomain domain, AttributeType type = AttributeType::Float) {
    if (attribute == InvalidOffset) return InvalidOffset;
    const auto &a = meshes.GetAttribute(attribute);
    if (a.Domain != domain || a.Type != type) return std::unexpected(NodeFault::Attribute);
    return attribute;
}
AttributeDomain FieldDomain(const Extrude &p) { return p.Mode == ExtrudeMode::FacesIndividual ? AttributeDomain::Face : AttributeDomain::Vertex; }
AttributeDomain FieldDomain(const Poke &) { return AttributeDomain::Face; }
AttributeDomain FieldDomain(const Bevel &p) { return p.Vertices ? AttributeDomain::Vertex : AttributeDomain::Edge; }
AttributeDomain FieldDomain(const auto &) { return AttributeDomain::Vertex; }
// Evaluate linked selections over all elements of the operator's domain.
Element NaturalDomain(const Delete &p) {
    switch (p.Mode) {
        case DeleteMode::Edges:
        case DeleteMode::OnlyEdgesAndFaces: return Element::Edge;
        case DeleteMode::Faces:
        case DeleteMode::OnlyFaces: return Element::Face;
        case DeleteMode::Vertices:
        case DeleteMode::Loose: return Element::Vertex;
    }
    std::unreachable();
}
Element NaturalDomain(const Dissolve &p) {
    if (p.Mode == DissolveMode::Edges) return Element::Edge;
    if (p.Mode == DissolveMode::Faces) return Element::Face;
    return Element::Vertex;
}
Element NaturalDomain(const Extrude &p) {
    if (p.Mode == ExtrudeMode::Region || p.Mode == ExtrudeMode::FacesIndividual) return Element::Face;
    if (p.Mode == ExtrudeMode::Edges) return Element::Edge;
    return Element::Vertex;
}
Element NaturalDomain(const Bevel &p) { return p.Vertices ? Element::Vertex : Element::Edge; }
template<typename K> Element NaturalDomain(const K &) { return Kind<K>.Natural; }
NamedAttributeRef RefOf(const MeshStore &meshes, uint32_t attribute) { return attribute == InvalidOffset ? NamedAttributeRef{} : meshes.AttributeRef(attribute); }
Outcome ExecuteElement(state::Registry &r, MeshTopologyTask task, const Masks &masks, AttributeDomain domain, uint32_t param0, uint32_t param1 = InvalidOffset) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto first = ElementParameter(meshes, param0, domain), second = ElementParameter(meshes, param1, domain);
    if (!first || !second) return std::unexpected(NodeFault::Attribute);
    task.Param0Attribute = RefOf(meshes, *first);
    task.Param1Attribute = RefOf(meshes, *second);
    return Stage(r, std::move(task), masks);
}
// Use the per-vertex program or the linked float attribute.
template<typename K> Outcome RepositionBy(state::Registry &r, uint32_t id, const Masks &masks, PositionEditOp op, float factor, uint32_t repeat, const LinkedAttributes &linked, PositionOperationOptions options) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto socket = ElementSockets<K>[0];
    if (const auto &program = linked.Programs[socket]) {
        options.Input = *program;
    } else {
        const auto attribute = ElementParameter(meshes, linked.Attributes[socket], AttributeDomain::Vertex);
        if (!attribute) return std::unexpected(attribute.error());
        if (*attribute != InvalidOffset) options.Input = meshes.AttributeRef(*attribute);
    }
    return Reposition(r, id, masks, op, factor, repeat, options);
}

// Name hidden attributes by producer occurrence and socket for reuse across plans.
// Store a creation mask or a captured field.
constexpr std::string_view OutputPrefix = ".out.";
std::string OutputName(std::span<const state::Entity> path, uint16_t socket) {
    uint64_t h = store::Mix64(socket);
    for (const auto entity : path) h = store::Mix64(h ^ state::Integral(entity));
    return std::format("{}{:016x}", OutputPrefix, h);
}
// Varying outputs of non-op nodes use hidden attributes.
bool HiddenOutput(const CookPlan &plan, uint32_t node, uint16_t socket) {
    const auto kind = plan.Nodes[node].Kind;
    return kind != KindOf<Op> && socket >= InputCount[kind] && NodeSockets(plan, node)[socket].Varies;
}
// Write only outputs with a required reader.
bool Linked(const CookPlan &plan, uint32_t node, uint16_t socket) { return plan.Consumers[plan.SocketFirst[node] + socket] != 0u; }
// Read the output's hidden attribute on record `id` or the stored-field op's output.
uint32_t StoredFieldOf(const MeshStore &meshes, const CookPlan &plan, std::span<const SocketValue> values, uint32_t id, uint32_t from, uint16_t socket) {
    return HiddenOutput(plan, from, socket) ? meshes.FindAttribute(id, OutputName(PathOf(plan, from), socket)) : values[plan.SocketFirst[from] + socket].Attribute;
}
// Zero identifies an empty set.
store::Hash128 OutputsHash(std::vector<std::string_view> names) {
    if (names.empty()) return {};
    std::ranges::sort(names);
    std::string joined;
    for (const auto name : names) (joined += name) += '\n';
    return store::HashBytes(std::as_bytes(std::span{joined}));
}
store::Hash128 RecordOutputs(const MeshStore &meshes, uint32_t id) {
    std::vector<std::string_view> names;
    meshes.ForEachNamedAttribute(id, [&](uint32_t, const auto &a) {
        if (a.NameView().starts_with(OutputPrefix)) names.push_back(a.NameView());
    });
    return OutputsHash(std::move(names));
}

// Zero selects all elements.
// Hash linked fields separately from literals.
store::Hash128 SelectionKey(const NodeSelection &selection) {
    if (!selection.Field && !selection.Literal) return {};
    std::vector<uint32_t> words{uint32_t(selection.Domain), uint32_t(selection.Field.has_value()), uint32_t(!selection.Field && selection.Literal->Published)};
    if (selection.Field) return store::HashBytes(std::as_bytes(std::span{words}));
    for (auto id : selection.Literal->PointIds) {
        const auto pair = std::bit_cast<uvec2>(id);
        words.push_back(pair.x);
        words.push_back(pair.y);
    }
    for (const auto *domain : {&selection.Literal->Vertices, &selection.Literal->Edges, &selection.Literal->Faces}) {
        words.push_back(uint32_t(domain->Handles.size()));
        words.append_range(domain->Handles);
        words.push_back(uint32_t(domain->Blocks.size()));
        for (const auto &[local, mask] : domain->Blocks) {
            words.push_back(local);
            words.append_range(mask);
        }
    }
    return store::HashBytes(std::as_bytes(std::span{words}));
}

enum class TopologyReuse { None,
                           Input,
                           Restored };
// Reuse may restore a previous topology for extrusion or placement.
// Replaced identifies the live record to release on publication.
struct PathNodeRun {
    DrawnEdits *Drawn;
    TopologyReuse Reuse;
    bool KeepsTopology;
    uint32_t Replaced;
};

// Extract Param0 and inset depth Param1 and reset them to zero.
// Moving vertices invalidates corner tangents on incident faces.
std::array<float, 2> TakeScalars(MeshTopologyTask &task, bool tangents) {
    if (!TopologyPlaces(task.Op)) return {};
    const bool inset = task.Op == MeshTopologyOp::InsetRegion || task.Op == MeshTopologyOp::InsetIndividual;
    const std::array scalars{task.Param0, inset ? task.Param1 : 0.f};
    task.Param0 = 0.f;
    if (inset) task.Param1 = 0.f;
    if (tangents && (scalars[0] != 0.f || scalars[1] != 0.f)) task.Flags |= TopologyFlagPlacedMove;
    return scalars;
}
bool HasTangents(const MeshStore &meshes, uint32_t id) { return id != InvalidOffset && (meshes.Get(id).CornerAttributes & MeshAttributeBit_Tangent) != 0u; }
// Include corner tangent availability and exclude selection and placement scalars.
store::Hash128 TopologyKey(MeshTopologyTask task, bool tangents) {
    TakeScalars(task, tangents);
    const std::array words{uint32_t(task.Op), task.Flags & ~TopologyFlagSelectAll, task.Steps, std::bit_cast<uint32_t>(task.Param0), std::bit_cast<uint32_t>(task.Param1)};
    return store::HashBytes(std::as_bytes(std::span{words}));
}

vec3 NormalizedSum(std::span<const vec3> vectors) {
    vec3 sum{};
    for (const auto &v : vectors) sum += v;
    return Length(sum) > 0.f ? Normalize(sum) : sum;
}
// Use the selected vertices' centroid and the normalized sum of selected face normals.
void KeepHandle(state::Registry &r, std::span<const state::Entity> path, uint32_t id, const Masks &masks) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto selection = Handles(meshes, id, masks);
    NodeHandle support;
    for (const auto &position : VertexPositions(meshes, id, selection.Vertices)) support.Center += position;
    if (!selection.Vertices.empty()) support.Center /= float(selection.Vertices.size());
    support.Normal = NormalizedSum(FaceNormals(meshes, id, selection.Faces));
    Keep(r, path, support);
}
std::vector<uint32_t> MaterialsOf(const MeshStore &meshes, uint32_t id) {
    const auto materials = meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(id).PrimitiveMaterials);
    return {materials.begin(), materials.end()};
}
void TakeMaterials(MeshStore &meshes, std::span<const uint32_t> materials, uint32_t to) {
    const auto held = MaterialsOf(meshes, to);
    const auto count = std::min(materials.size(), held.size());
    if (std::ranges::equal(materials.first(count), std::span{held}.first(count))) return;
    std::ranges::copy(materials.first(count), meshes.EditPrimitiveMaterials(to).begin());
}
// Cache the computed extrusion on the display path.
// Reusing topology also requires current render records and an unlinked selection.
Outcome RunExtrude(state::Registry &r, std::span<const state::Entity> node, const Extrude &p, uint32_t id, const Masks &m, const NodeSelection &resolved, const LinkedAttributes &linked, std::vector<uint32_t> &temporaries, const std::optional<PathNodeRun> &path_run) {
    const bool retain = path_run.has_value();
    const auto reuse = path_run && !resolved.Field ? path_run->Reuse : TopologyReuse::None;
    const bool keep = path_run && path_run->KeepsTopology && !resolved.Field && m.Drawn;
    const auto replaced = path_run ? path_run->Replaced : InvalidOffset;
    const auto domain = FieldDomain(p);
    const auto offset = ElementParameter(r.Resources.get<const MeshStore>(), linked.Of<&Extrude::Offset>(), domain, AttributeType::Vec3);
    const auto scale = ElementParameter(r.Resources.get<const MeshStore>(), linked.Of<&Extrude::OffsetScale>(), domain);
    if (!offset || !scale) return std::unexpected(NodeFault::Attribute);
    const auto key = retain ? SelectionKey(resolved) : store::Hash128{};
    const auto topology = TopologyKey(*PlanTopology(r, p, id, {}), false);
    if (m.Drawn) m.Drawn->Recorded = true;
    return PlanAfterRound(m, id, [&r, node, p, id, m, domain, offset = *offset, scale = *scale, key, topology, reuse, temporaries = std::exchange(temporaries, {}), retain, keep, replaced] -> Outcome {
        auto &meshes = r.Resources.get<MeshStore>();
        const auto *prior = retain ? CookedOf<NodeResult>(r, node) : nullptr;
        const auto *cached = CookedOf<NodeTopology>(r, node);
        const auto *stage = reuse != TopologyReuse::None && prior && cached && prior->StoreId == id && cached->Topology == topology && cached->Selection == key ? cached : nullptr;
        // Apply offsets after the extrusion stage produces its vertices.
        const auto computed = std::make_shared<NodeTopology>(NodeTopology{.Selection = key, .Topology = topology});
        std::vector<std::pair<uint32_t, vec3>> offsets;
        const bool fields = offset != InvalidOffset || scale != InvalidOffset;
        const bool per_element = fields && p.Mode != ExtrudeMode::Region && p.AlongNormals;
        if (!stage || fields) {
            const auto selection = Handles(meshes, id, m);
            const bool faces = domain == AttributeDomain::Face;
            const auto face_normals = !stage || (per_element && faces) ? FaceNormals(meshes, id, selection.Faces) : std::vector<vec3>{};
            if (!stage) {
                computed->RegionNormal = NormalizedSum(face_normals);
                stage = computed.get();
            }
            if (fields) {
                const auto &elements = faces ? selection.Faces : selection.Vertices;
                const auto vertex_normals = per_element && !faces ? VertexNormals(meshes, id, selection.Vertices) : std::vector<vec3>{};
                const auto &normals = faces ? face_normals : vertex_normals;
                for (uint32_t i = 0u; i < elements.size(); ++i) {
                    const auto source = elements[i];
                    const auto normal = per_element ? normals[i] : stage->RegionNormal;
                    const auto direction = offset != InvalidOffset ? meshes.AttributeView<vec3>(offset)[source] : p.AlongNormals ? normal :
                                                                                                                                   p.Offset;
                    offsets.emplace_back(source, direction * (scale != InvalidOffset ? meshes.AttributeView<float>(scale)[source] : p.OffsetScale));
                }
                std::ranges::sort(offsets, {}, &std::pair<uint32_t, vec3>::first);
            }
        }
        for (const auto attribute : temporaries) meshes.ReleaseAttribute(attribute);
        bool restored = reuse == TopologyReuse::Restored;
        if (!restored && stage->State != store::Hash128{}) {
            WaitForRender(r);
            // Use separate readers because mesh storage can change between restores.
            MeshStore::StateReaders readers;
            const auto materials = MaterialsOf(meshes, id);
            if (const auto change = meshes.RestoreRecord(stage->State, id, readers, m.Drawn && RefreshesRestore(r, id, m.Drawn->Entity))) {
                TakeMaterials(meshes, materials, id);
                // Reconcile all restores before applying offsets.
                if (m.Drawn) m.Drawn->Restored = JoinRestore(r, m.Round, *change, m.Drawn->Entity);
                else m.Round.Restored.push_back(*change);
                restored = true;
            }
        }
        // Restored runs reuse the node's cached extrusion.
        const auto edit = [&r, node, p, id, m, scale, offsets = std::move(offsets), computed = !restored || stage == computed.get() ? computed : nullptr, retain] {
            auto &meshes = r.Resources.get<MeshStore>();
            const auto &extrusion = computed ? *computed : *CookedOf<NodeTopology>(r, node);
            GeometrySelection selected;
            for (const auto &vertex : extrusion.Extruded) selected.Vertices.push_back(vertex.Output);
            SortUnique(selected.Vertices);
            if (!selected.Vertices.empty() && (p.OffsetScale != 0.f || scale != InvalidOffset)) {
                const PositionOperationTarget target{.StoreId = id, .Selection = std::move(selected)};
                const bool common = offsets.empty() && (!p.AlongNormals || p.Mode == ExtrudeMode::Region);
                uint32_t attribute = InvalidOffset;
                PositionOperationOptions options;
                if (common) {
                    options.Transform = PositionTransform{.Delta = {.P = (p.AlongNormals ? extrusion.RegionNormal : p.Offset) * p.OffsetScale}};
                } else {
                    attribute = meshes.AddAttribute(id, AttributeDomain::Vertex, AttributeType::Vec3, ".cook.extrude-offset").value();
                    for (const auto &vertex : extrusion.Extruded) {
                        const auto normal = p.Mode == ExtrudeMode::Region ? extrusion.RegionNormal : vertex.Normal;
                        const vec3 displacement = offsets.empty() ? (p.AlongNormals ? normal : p.Offset) * p.OffsetScale : std::ranges::lower_bound(offsets, vertex.Source, {}, &std::pair<uint32_t, vec3>::first)->second;
                        meshes.SetAttribute<vec3>(attribute, vertex.Output, std::span{&displacement, 1u});
                    }
                    options.Flags = PositionEditAttributeOffset;
                    options.Input = meshes.AttributeRef(attribute);
                }
                EditPositions(r, m, target, common ? PositionEditOp::Transform : PositionEditOp::Attribute, 1.f, 1u, options);
                if (attribute != InvalidOffset) m.Round.Temporaries.push_back(attribute);
                SubmitPastBudget(r, m.Round);
            }
            if (retain && computed) Keep(r, node, std::move(*computed));
        };
        if (restored) {
            m.Topology.Later.push_back([edit](StageRound &) { edit(); });
            return id;
        }
        computed->RegionNormal = stage->RegionNormal;
        ReplaceKeptTopology(r);
        auto task = *PlanTopology(r, p, id, InputOf(m));
        (void)ExecuteStages(r, std::span{&task, 1u}, m, &computed->Extruded, keep);
        m.Topology.Keeps = m.Topology.Keeps || keep;
        m.Topology.Later.push_back([&r, id, edit, computed, keep, mesh_entity = m.Drawn ? m.Drawn->Entity : state::Null, replaced](StageRound &later) {
            if (keep) {
                computed->State = later.Kept;
                computed->Outputs = RecordOutputs(r.Resources.get<const MeshStore>(), id);
                ListExact(r, mesh_entity, {later.Kept, replaced, true});
            }
            edit();
        });
        return id;
    });
}
bool Stepped(const Extrude &p) { return p.Steps > 1u || p.Angle != 0.f; }
} // namespace

MeshTopologyTask PlanTopology(state::Registry &, const Delete &p, uint32_t id, const TopologyInput &input) { return Task(id, MeshTopologyOp(uint32_t(p.Mode)), input); }
MeshTopologyTask PlanTopology(state::Registry &, const Dissolve &p, uint32_t id, const TopologyInput &input) {
    switch (p.Mode) {
        case DissolveMode::Vertices: return Task(id, MeshTopologyOp::DissolveVertices, input);
        case DissolveMode::Edges: return Task(id, MeshTopologyOp::DissolveEdges, input, 0.f, 0.f, p.KeepVertices ? TopologyFlagKeepVertices : 0u);
        case DissolveMode::Faces: return Task(id, MeshTopologyOp::DissolveFaces, input);
        case DissolveMode::Limited: {
            const auto flags = (input.Domain == Element::Face ? TopologyFlagFaceSelection : 0u) | (p.AllBoundaries ? TopologyFlagAllBoundaries : 0u) | (p.DelimitMaterials ? TopologyFlagDelimitMaterial : 0u) | (p.DelimitSharpEdges ? TopologyFlagDelimitSharp : 0u) | (p.DelimitUVs ? TopologyFlagDelimitUV : 0u);
            return Task(id, MeshTopologyOp::DissolveLimited, input, std::clamp(p.Angle, 0.f, .5f * std::numbers::pi_v<float>), 0.f, flags);
        }
        case DissolveMode::Degenerate: return Task(id, MeshTopologyOp::DissolveDegenerate, input, std::max(p.Distance, 0.f));
    }
    std::unreachable();
}
std::optional<MeshTopologyTask> PlanTopology(state::Registry &r, const Merge &p, uint32_t id, const TopologyInput &input) {
    return PlannedTask(r, id, input, [&](Mesh mesh, const GeometrySelection &selection) {
        const auto &vertices = selection.Vertices;
        const auto reference = vertices.empty() ? InvalidOffset : p.Mode == MergeMode::Last ? vertices.back() :
                                                                                              vertices.front();
        return MergeTask(r, mesh, selection, p.Mode, std::max(p.Distance, 0.f), reference);
    });
}
MeshTopologyTask PlanTopology(state::Registry &, const Wireframe &p, uint32_t id, const TopologyInput &input) {
    const auto flags = (p.Even ? TopologyFlagEvenOffset : 0u) | (p.Boundary ? TopologyFlagWireBoundary : 0u) | (p.Relative ? TopologyFlagWireRelative : 0u) | (p.Replace ? TopologyFlagWireReplace : 0u);
    return Task(id, MeshTopologyOp::Wireframe, input, std::max(p.Thickness, 0.f), std::clamp(p.Offset, -1.f, 1.f), flags);
}
MeshTopologyTask PlanTopology(state::Registry &, const Bevel &p, uint32_t id, const TopologyInput &input) {
    auto task = Task(id, p.Vertices ? MeshTopologyOp::BevelVertices : MeshTopologyOp::BevelEdges, input, std::max(p.Width, 0.f));
    task.Steps = std::max(p.Segments, 1u);
    return task;
}
MeshTopologyTask PlanTopology(state::Registry &, const TrisToQuads &, uint32_t id, const TopologyInput &input) { return Task(id, MeshTopologyOp::TrisToQuads, input); }
MeshTopologyTask PlanTopology(state::Registry &, const SplitFaces &p, uint32_t id, const TopologyInput &input) {
    switch (p.Target) {
        case SplitTarget::Triangle: return Task(id, MeshTopologyOp::Triangulate, input);
        case SplitTarget::Convex: return Task(id, MeshTopologyOp::SplitConcaveFaces, input);
        case SplitTarget::Planar: return Task(id, MeshTopologyOp::SplitNonplanarFaces, input, std::clamp(p.Angle, 0.f, std::numbers::pi_v<float>));
    }
    std::unreachable();
}
MeshTopologyTask PlanTopology(state::Registry &, const FlipNormals &, uint32_t id, const TopologyInput &input) { return Task(id, MeshTopologyOp::FlipNormals, input); }
MeshTopologyTask PlanTopology(state::Registry &, const Split &, uint32_t id, const TopologyInput &input) { return Task(id, MeshTopologyOp::SplitGeometry, input); }
MeshTopologyTask PlanTopology(state::Registry &, const Duplicate &, uint32_t id, const TopologyInput &input) { return Task(id, MeshTopologyOp::DuplicateGeometry, input); }
// Only regions support stepped extrusion around a nonzero axis.
std::optional<MeshTopologyTask> PlanTopology(state::Registry &r, const Extrude &p, uint32_t id, const TopologyInput &input) {
    if (!Stepped(p)) {
        const auto op = p.Mode == ExtrudeMode::Vertices ? MeshTopologyOp::ExtrudeVertices : p.Mode == ExtrudeMode::Edges ? MeshTopologyOp::ExtrudeEdges :
            p.Mode == ExtrudeMode::FacesIndividual                                                                       ? MeshTopologyOp::ExtrudeFacesIndividual :
                                                                                                                           MeshTopologyOp::ExtrudeRegion;
        return Task(id, op, input);
    }
    if (p.Mode != ExtrudeMode::Region || Dot(p.Axis, p.Axis) <= 0.f) return std::nullopt;
    const auto steps = std::max(p.Steps, 1u);
    return PlannedTask(r, id, input, [&](Mesh mesh, const GeometrySelection &selection) {
        const auto direction = p.AlongNormals ? NormalizedSum(FaceNormals(r.Resources.get<const MeshStore>(), id, selection.Faces)) : p.Offset;
        return ExtrudeStepsTask(mesh, selection, Element::None, steps, ToMat3(AngleAxis(p.Angle / float(steps), Normalize(p.Axis))), direction * p.OffsetScale / float(steps), p.Center);
    });
}
std::optional<MeshTopologyTask> PlanTopology(state::Registry &r, const Subdivide &p, uint32_t id, const TopologyInput &input) {
    if (p.MaxLength > 0.f) return PlannedTask(r, id, input, [&](Mesh mesh, const GeometrySelection &selection) { return SubdivideLengthTask(r, mesh, selection, p.MaxLength); });
    return Task(id, MeshTopologyOp::Subdivide, input, float(std::max(p.Cuts, 1u)), 0.f, p.NewLoopsOnly ? TopologyFlagNewLoopsOnly : 0u);
}
MeshTopologyTask PlanTopology(state::Registry &, const EdgeSplit &p, uint32_t id, const TopologyInput &input) { return Task(id, MeshTopologyOp::EdgeSplit, input, 0.f, 0.f, p.SelectCopies ? TopologyFlagSelectCopies : 0u); }
MeshTopologyTask PlanTopology(state::Registry &, const Poke &p, uint32_t id, const TopologyInput &input) { return Task(id, MeshTopologyOp::Poke, input, p.Offset); }
MeshTopologyTask PlanTopology(state::Registry &, const Inset &p, uint32_t id, const TopologyInput &input) { return Task(id, p.Individual ? MeshTopologyOp::InsetIndividual : MeshTopologyOp::InsetRegion, input, std::max(p.Thickness, 0.f), p.Depth, p.Even ? TopologyFlagEvenOffset : 0u); }
MeshTopologyTask PlanTopology(state::Registry &, const Solidify &p, uint32_t id, const TopologyInput &input) { return Task(id, MeshTopologyOp::Solidify, input, p.Thickness); }
MeshTopologyTask PlanTopology(state::Registry &, const ConnectVertices &, uint32_t id, const TopologyInput &input) { return Task(id, MeshTopologyOp::ConnectVertices, input); }

namespace {
Outcome RunExtrudeSteps(state::Registry &r, const Extrude &p, uint32_t id, const Masks &m, const LinkedAttributes &linked) {
    if (linked.Of<&Extrude::Offset>() != InvalidOffset || linked.Of<&Extrude::OffsetScale>() != InvalidOffset) return std::unexpected(NodeFault::Parameter);
    return PlanAfterRound(m, id, [&r, p, id, m] -> Outcome {
        auto task = PlanTopology(r, p, id, InputOf(m));
        if (!task) return std::unexpected(NodeFault::Parameter);
        return Stage(r, std::move(task), m);
    });
}
// Remove faces marked as holes after the last level.
Outcome Run(state::Registry &r, const SubdivisionSurface &p, uint32_t id, const Masks &m, state::Entity terminal) {
    const auto &surfaces = r.Resources.get<const CookPass>();
    const bool displayed = terminal != state::Null;
    const bool editing = displayed && surfaces.Cages.contains(terminal);
    const bool render = displayed && surfaces.Capture && (!editing || p.EditCage);
    const auto requested = render && p.RenderLevels != SubdivisionSurface::Auto ? p.RenderLevels : p.Levels;
    const bool cage = requested && editing && (p.EditCage || surfaces.ShapeCage.Mesh == terminal);
    const auto input = id;
    if (cage) id = CloneOnRound(r, m.Round, id);
    return PlanAfterRound(m, input, [&r, p, id, input, m, terminal, displayed, cage, render, levels = requested] mutable -> Outcome {
        auto &meshes = r.Resources.get<MeshStore>();
        const Mesh mesh{meshes, id};
        auto &pass = r.Resources.get<CookPass>();
        if (displayed) {
            pass.Forget(terminal);
            meshes.WriteRecord(input).SubdivisionLevel = 0;
        }
        const auto unchanged = [&](Outcome result) {
            if (cage) meshes.Release(id);
            return result;
        };
        if (!mesh.FaceCount() || !levels) return unchanged(input);
        const auto &record = meshes.Get(id);
        const uint64_t corners = uint64_t(record.TriangleCount) + 2ull * mesh.FaceCount();
        if (p.Scheme == SubdivisionScheme::Loop && corners != 3ull * mesh.FaceCount()) return unchanged(std::unexpected(NodeFault::NeedsTriangles));
        // Estimate the materialized mesh and topology scratch before reserving blocks.
        const auto *preview_layer = cage && pass.ShapeCage.Mesh == terminal ? FindLayer(record.Shapes, pass.ShapeCage.Id) : nullptr;
        const uint64_t face_bytes = displayed && (!cage || preview_layer) ? 1024 : 1024 + 16 * record.SkinGroups + 32 * record.MorphTargetCount;
        const uint64_t first = p.Scheme == SubdivisionScheme::Loop ? 4ull * mesh.FaceCount() : corners;
        const auto cost = [&](uint32_t n) { return n ? (first * face_bytes) << (2u * (n - 1)) : 0ull; };
        if (levels == SubdivisionSurface::Auto) {
            levels = render ? 2 : 1;
            const auto budget = (render ? 2ull : 1ull) * (1ull << 30) / (displayed ? pass.SurfaceShare : 1u);
            while (levels && cost(levels) > budget) --levels;
        }
        if (!levels) return unchanged(input);
        if (levels > 6 || cost(levels) > (4ull << 30)) return unchanged(std::unexpected(NodeFault::TooLarge));
        if (cage) {
            pass.Previews[terminal] = id;
            // The first split records each parent face. Subsequent levels inherit it like a face set.
            (void)meshes.AddAttribute(id, AttributeDomain::Face, AttributeType::Int, CageFaceName, {InvalidOffset}).value();
        }
        if (displayed) meshes.WriteRecord(id).SubdivisionLevel = levels;
        auto plan = PlanSubdivision(meshes, id, levels, {p.Scheme, p.Boundary, p.FaceVarying, p.Triangles}, p.Limit);
        if (displayed) {
            const auto &graph = r.get<const CookPlan>(terminal);
            const auto input = SurfaceInput(graph);
            const auto source = input == NoNode ? state::Null : graph.Nodes[input].Entity;
            const auto *link = source != state::Null && !graph.Nodes[input].InBuiltinSubgraph ? r.try_get<const CacheLink>(source) : nullptr;
            const bool moving = !cage && plan.HoleAttribute == InvalidOffset && link && link->PointsOnly && link->Slot == UINT32_MAX;
            const bool deform = !cage && (record.SkinGroups || record.MorphTargetCount);
            if (moving || deform || preview_layer || (cage && plan.HoleAttribute == InvalidOffset)) {
                if (!pass.Weights) pass.Weights = std::make_unique<BufferArena<uint32_t>>(meshes.BufferContext());
                auto &motion = pass.Motion[terminal];
                motion.Limit = plan.Levels.size() > levels;
                motion.Preview = cage && plan.HoleAttribute == InvalidOffset;
                motion.Source = moving ? source : state::Null;
                motion.CageSize = mesh.VertexCount();
                motion.Stages.resize(plan.Levels.size());
                if (preview_layer) motion.Stages.front().Control.PreviewLayer = preview_layer->Layer;
                if (deform) {
                    // LayerEntryIndex addresses complete blocks. Align the three typed regions in the shared word arena.
                    const auto span = meshes.Arenas().Vertices.LiveBound(record.Vertices);
                    const auto capacity = MeshElementBlockSize * TileCount(span, MeshElementBlockSize);
                    const uint32_t skin = capacity * record.SkinGroups * (sizeof(BoneDeformVertex) / 4u);
                    const uint32_t morph = capacity * record.MorphTargetCount * (sizeof(MorphTargetVertex) / 4u);
                    auto &arena = *pass.Weights;
                    motion.Control = arena.Allocate(23u + skin + morph + 3u * capacity);
                    const auto offset = (motion.Control.Offset + 23u) / 24u * 24u;
                    const auto slot = arena.Buffer.Slot;
                    motion.Stages.front().Control = {{slot, offset / 3u}, {slot, (offset + morph + 3u * capacity) / 8u}, {slot, (offset + 3u * capacity) / 6u}, span};
                    if (span != motion.CageSize) std::ranges::fill(arena.GetMutable(motion.Control), 0u);
                }
                for (size_t i = 0; i < plan.Levels.size(); ++i) {
                    motion.Stages[i].Arena = pass.Weights.get();
                    plan.Levels[i].Stencil = &motion.Stages[i];
                }
            }
        }
        auto target = m;
        if (cage) {
            target.Drawn = nullptr;
            target.Publish = false;
            target.Outputs = {};
        }
        const auto edited = ExecuteStages(r, plan.Levels, target);
        if (plan.HoleAttribute != InvalidOffset) {
            m.Topology.Later.push_back([&r, id, attribute = plan.HoleAttribute, temporary = plan.AddsHoles, m = target](StageRound &later) {
                (void)Stage(r, HoleTask(r.Resources.get<const MeshStore>(), id, attribute), Later(m, later));
                if (temporary) later.Later.push_back([&r, attribute](StageRound &) { r.Resources.get<MeshStore>().ReleaseAttribute(attribute); });
            });
        }
        return cage ? Outcome{input} : edited;
    });
}
Outcome Run(state::Registry &r, const SmoothSurface &p, uint32_t id, const Masks &m) {
    return PlanAfterRound(m, id, [&r, p, id, m] -> Outcome {
        const Mesh mesh{r.Resources.get<const MeshStore>(), id};
        if (!mesh.FaceCount()) return id;
        if (!mesh.HasClosedSurface()) return std::unexpected(NodeFault::NotClosed);
        auto tasks = SmoothSurfaceTasks(mesh, p.Cuts);
        return ExecuteStages(r, tasks, m);
    });
}
template<typename K> Outcome RunElement(state::Registry &r, const K &p, uint32_t id, const Masks &m, const LinkedAttributes &linked) {
    constexpr auto &sockets = ElementSockets<K>;
    const auto field = [&](size_t i) { return i < sockets.size() ? linked.Attributes[sockets[i]] : InvalidOffset; };
    return PlanAfterRound(m, id, [&r, p, id, m, first = field(0u), second = field(1u)] { return ExecuteElement(r, PlanTopology(r, p, id, InputOf(m)), m, FieldDomain(p), first, second); });
}
// Placement parameters change vertex positions without affecting topology.
template<typename K> constexpr bool PlacesTopology = std::same_as<K, Inset> || std::same_as<K, Poke> || std::same_as<K, Bevel> || std::same_as<K, Solidify> || std::same_as<K, Wireframe>;
// Release placement attributes after submission.
// Zero offsets preserve corner tangents.
void Place(state::Registry &r, const Masks &m, uint32_t id, std::span<const uint32_t> placed, std::array<float, 2> scalars) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto attributes = PlacementAttributes(meshes, id);
    if (!placed.empty()) {
        const PositionOperationTarget target{.StoreId = id, .Selection = GeometrySelection{.Vertices = {placed.begin(), placed.end()}}};
        EditPositions(r, m, target, PositionEditOp::Place, scalars[0], 1u, {.Placement = PositionPlacement{meshes.AttributeRef(attributes[0]), meshes.AttributeRef(attributes[1]), scalars[1]}});
    }
    m.Round.Temporaries.append_range(attributes);
    SubmitPastBudget(r, m.Round);
}
// Cache topology at zero offset for the first node with current render data and no linked parameters or selection.
// Reapply offsets after a restore and use the actual scalars directly for uncached runs.
template<typename K> Outcome RunPlacing(state::Registry &r, std::span<const state::Entity> node, const K &p, uint32_t id, const Masks &m, const NodeSelection &resolved, const LinkedAttributes &linked, const PathNodeRun &path_run) {
    const bool restored = path_run.Reuse == TopologyReuse::Restored;
    const bool keep = path_run.KeepsTopology && !resolved.Field && m.Drawn && std::ranges::all_of(ElementSockets<K>, [&](uint16_t socket) { return linked.Attributes[socket] == InvalidOffset; });
    if (!restored && !keep) {
        if (CookedOf<NodeTopology>(r, node)) ReplaceKeptTopology(r);
        Drop<NodeTopology>(r, node);
        return RunElement(r, p, id, m, linked);
    }
    if (m.Drawn) m.Drawn->Recorded = true;
    if (restored) {
        // Restore placement attributes from mesh storage and vertex handles from the node's cached topology.
        auto task = PlanTopology(r, p, id, {});
        m.Topology.Later.push_back([&r, node, m, id, scalars = TakeScalars(task, false)](StageRound &) { Place(r, m, id, CookedOf<NodeTopology>(r, node)->Placed, scalars); });
        return id;
    }
    const auto key = SelectionKey(resolved);
    ReplaceKeptTopology(r);
    return PlanAfterRound(m, id, [&r, node, p, id, m, key, mesh_entity = m.Drawn->Entity, replaced = path_run.Replaced] -> Outcome {
        auto task = PlanTopology(r, p, id, InputOf(m));
        const bool tangents = HasTangents(r.Resources.get<const MeshStore>(), id);
        const auto topology = TopologyKey(task, tangents);
        const auto scalars = TakeScalars(task, tangents);
        task.Places = true;
        (void)ExecuteStages(r, std::span{&task, 1u}, m, nullptr, true);
        m.Topology.Keeps = true;
        m.Topology.Later.push_back([&r, node, m, id, key, topology, scalars, mesh_entity, replaced](StageRound &later) {
            const auto &meshes = r.Resources.get<const MeshStore>();
            NodeTopology kept{.State = later.Kept, .Selection = key, .Topology = topology, .Outputs = RecordOutputs(meshes, id), .Placed = PlacedVertices(meshes, id)};
            ListExact(r, mesh_entity, {later.Kept, replaced, true});
            Place(r, m, id, kept.Placed, scalars);
            Keep(r, node, std::move(kept));
        });
        return id;
    });
}
Outcome Run(state::Registry &r, const SmoothVertices &p, uint32_t id, const Masks &m, const LinkedAttributes &linked) {
    return RepositionBy<SmoothVertices>(r, id, m, PositionEditOp::Smooth, p.Factor, std::clamp(p.Repeat, 1u, 1000u), linked, {.Axes = Axes(p.X, p.Y, p.Z)});
}
Outcome Run(state::Registry &r, const ShrinkFatten &p, uint32_t id, const Masks &m, const LinkedAttributes &linked) {
    return RepositionBy<ShrinkFatten>(r, id, m, PositionEditOp::ShrinkFatten, p.Distance, 1u, linked, {.Flags = (p.Even ? PositionEditEvenOffset : 0u) | (m.Domain == Element::Face ? PositionEditSelectedFaceNormals : 0u)});
}
Outcome Run(state::Registry &r, const Randomize &p, uint32_t id, const Masks &m, const LinkedAttributes &linked) {
    return RepositionBy<Randomize>(r, id, m, PositionEditOp::Randomize, p.Amount, 1u, linked, {.Randomize = PositionRandomize{p.Uniform, p.Normal, p.Seed}});
}
Outcome Run(state::Registry &r, const SpaceEvenly &p, uint32_t id, const Masks &m) {
    return Reposition(r, id, m, PositionEditOp::SpaceEvenly, std::clamp(p.Factor, 0.f, 1.f), 1u, {.Axes = Axes(p.X, p.Y, p.Z), .Flags = p.Interpolation == EdgeLoopInterpolation::Cubic ? PositionEditCurveCubic : 0u});
}
Outcome Run(state::Registry &r, const RelaxEdgeLoops &p, uint32_t id, const Masks &m) {
    return Reposition(r, id, m, PositionEditOp::RelaxEdgeLoops, 1.f, std::min(p.Iterations, 1000u), {.Flags = (p.Interpolation == EdgeLoopInterpolation::Cubic ? PositionEditCurveCubic : 0u) | (p.EvenSpacing ? PositionEditRelaxEven : 0u)});
}
Outcome Run(state::Registry &r, const CurveBetweenSelected &p, uint32_t id, const Masks &m) {
    const auto elevation = p.Elevation == CurveElevation::Raise ? PositionEditCurveRaise : p.Elevation == CurveElevation::Lower ? PositionEditCurveLower :
                                                                                                                                  0u;
    const auto flags = (p.Interpolation == EdgeLoopInterpolation::Cubic ? PositionEditCurveCubic : 0u) | (p.Regular ? PositionEditCurveRegular : 0u) | elevation;
    return Reposition(r, id, m, PositionEditOp::Copy, std::clamp(p.Factor, 0.f, 1.f), 1u, {.Axes = Axes(p.X, p.Y, p.Z), .Flags = flags, .Curve = PositionCurve{p.Extend}});
}
Outcome Run(state::Registry &r, const Circularize &p, uint32_t id, const Masks &m) {
    const auto flags = (p.Regular ? PositionEditCurveRegular : 0u) | (p.Method == CircleFit::Contract ? PositionEditCircleContract : 0u);
    return Reposition(r, id, m, PositionEditOp::Copy, std::clamp(p.Factor, 0.f, 1.f), 1u, {.Axes = Axes(p.X, p.Y, p.Z), .Flags = flags, .Circle = PositionCircle{p.Radius, p.Angle}});
}
Outcome Run(state::Registry &r, const MakePlanarFaces &p, uint32_t id, const Masks &m) {
    return Reposition(r, id, m, PositionEditOp::Planar, p.Factor, std::clamp(p.Repeat, 1u, 10000u));
}
Outcome Run(state::Registry &r, const Flatten &p, uint32_t id, const Masks &m) {
    const auto flags = p.Method == FlattenMethod::View ? PositionEditFlattenDirection : p.Method == FlattenMethod::FaceNormals ? PositionEditFlattenNormals :
                                                                                                                                 0u;
    return Reposition(r, id, m, PositionEditOp::Copy, std::clamp(p.Factor, 0.f, 1.f), 1u, {.Axes = Axes(p.X, p.Y, p.Z), .Flags = flags, .Direction = p.ViewNormal}, p.Frame);
}
Outcome Run(state::Registry &r, const ToSphere &p, uint32_t id, const Masks &m) {
    return Reposition(r, id, m, PositionEditOp::ToSphere, p.Factor, 1u, {.Center = p.Center, .SphereRadius = p.Radius > 0.f ? std::optional{p.Radius} : std::nullopt}, p.Frame);
}
Outcome Run(state::Registry &r, const PushPull &p, uint32_t id, const Masks &m) {
    return Reposition(r, id, m, PositionEditOp::PushPull, p.Distance, 1u, {.Center = p.Center}, p.Frame);
}
Outcome Run(state::Registry &r, const Shear &p, uint32_t id, const Masks &m) {
    return Reposition(r, id, m, PositionEditOp::Shear, std::tan(p.Angle), 1u, {.Direction = p.Direction, .Gradient = Cross(p.Direction, p.Normal), .Center = p.Center}, p.Frame);
}
Outcome Run(state::Registry &r, const Warp &p, uint32_t id, const Masks &m) {
    return Reposition(r, id, m, PositionEditOp::Warp, p.Angle, 1u, {.Warp = PositionWarp{p.Orientation, p.Center, p.OffsetAngle, p.Min, p.Max, p.AutoRange}}, p.Frame);
}
Outcome Run(state::Registry &r, const Bend &p, uint32_t id, const Masks &m) {
    return Reposition(r, id, m, PositionEditOp::Bend, p.Angle, 1u, {.Flags = p.Clamp ? PositionEditBendClamp : 0u, .Bend = PositionBend{p.Orientation, p.Center, p.OffsetAngle, p.Radius}}, p.Frame);
}
Outcome Run(state::Registry &r, const VertexSlide &p, uint32_t id, const Masks &m) {
    const auto factor = p.Clamp ? std::clamp(p.Factor, 0.f, 1.f) : p.Factor;
    return Reposition(r, id, m, PositionEditOp::VertexSlide, factor, 1u, {.Flags = p.Clamp ? 0u : PositionEditSlideUnclamped, .Slide = PositionSlide{p.Direction, p.Even, p.Flipped}}, p.Frame, p.Reference);
}
Outcome Run(state::Registry &r, const EdgeSlide &p, uint32_t id, const Masks &m) {
    const auto factor = p.Clamp ? std::clamp(p.Factor, -1.f, 1.f) : p.Factor;
    return Reposition(r, id, m, PositionEditOp::EdgeSlide, factor, 1u, {.Flags = p.Clamp ? 0u : PositionEditSlideUnclamped, .EdgeSlide = PositionSlide{p.Direction, p.Even, p.Flipped}}, p.Frame, p.Reference);
}
Outcome Run(state::Registry &r, const SnapSymmetry &p, uint32_t id, const Masks &m) {
    if (uint32_t(p.Axis) > 2u) return std::unexpected(NodeFault::Parameter);
    return Reposition(r, id, m, PositionEditOp::SnapSymmetry, std::clamp(p.Factor, 0.f, 1.f), 1u, {.Axes = 1u << uint32_t(p.Axis), .Flags = p.Negative ? PositionEditSymmetryNegative : 0u, .SnapSymmetry = PositionSymmetry{p.Threshold, p.Center}});
}
// Recompute plane sides each round because the previous deletion changed the topology.
Outcome ClearSides(state::Registry &r, const Bisect &p, Outcome cut, uint32_t first, const Masks &m) {
    const std::array sides{std::pair{p.ClearInner, PlaneSideKind::Negative}, std::pair{p.ClearOuter, PlaneSideKind::Positive}};
    const auto side = std::ranges::find(sides.begin() + first, sides.end(), true, &std::pair<bool, PlaneSideKind>::first);
    if (!cut || side == sides.end()) return cut;
    m.Topology.Later.push_back([&r, p, next = uint32_t(side - sides.begin()) + 1u, kind = side->second, id = *cut, m](StageRound &later) {
        const auto staged = Later(m, later);
        const auto record = [&](mtl::ComputeChain &chain, auto then) { RecordPlaneSideDeleteTask(r, chain, Mesh{r.Resources.get<const MeshStore>(), id}, p.Point, p.Normal, kind, PlaneSideTolerance, std::move(then)); };
        (void)AfterReads<std::optional<MeshTopologyTask>>(id, staged, record, [&r, p, next, id, staged](std::optional<MeshTopologyTask> task) { return ClearSides(r, p, task ? Stage(r, std::move(task), staged) : Outcome{id}, next, staged); });
    });
    return cut;
}
Outcome Run(state::Registry &r, const Bisect &p, uint32_t id, const Masks &m) {
    if (Dot(p.Normal, p.Normal) <= 0.f) return std::unexpected(NodeFault::Parameter);
    return PlanAfterRound(m, id, [&r, p, id, m] { return ClearSides(r, p, Stage(r, PlaneCutTask(Mesh{r.Resources.get<const MeshStore>(), id}, p.Point, p.Normal), m), 0u, m); });
}
Outcome Run(state::Registry &r, const Project &p, uint32_t id, const Masks &m) {
    if (Dot(p.Normal, p.Normal) <= 0.f) return std::unexpected(NodeFault::Parameter);
    return PlanAfterRound(m, id, [&r, p, id, m] {
        const auto record = [&](mtl::ComputeChain &chain, auto then) { RecordProjection(r, chain, id, PlaneAt(p.Point, p.Normal), std::move(then)); };
        return AfterReads<std::optional<uint32_t>>(id, m, record, [](std::optional<uint32_t> projected) -> Outcome {
            if (!projected) return std::unexpected(NodeFault::Empty);
            return *projected;
        });
    });
}
Outcome Run(state::Registry &r, const ConvexHull &, uint32_t id, const Masks &m) {
    return PlanAfterRound(m, id, [&r, id, m] {
        const auto &meshes = r.Resources.get<const MeshStore>();
        const auto record = [&](mtl::ComputeChain &chain, auto then) { RecordConvexHullTasks(r, chain, Mesh{meshes, id}, Handles(meshes, id, m), std::move(then)); };
        return AfterReads<std::vector<MeshTopologyTask>>(id, m, record, [&r, m](std::vector<MeshTopologyTask> tasks) -> Outcome {
            if (tasks.empty()) return std::unexpected(NodeFault::Selection);
            return ExecuteStages(r, tasks, m);
        });
    });
}
// Each simplification round reads the preceding Decimate result.
// Report the node fault only if every round left the record unchanged.
Outcome Run(state::Registry &r, const Simplify &p, uint32_t id, const Masks &m) {
    if (m.Drawn) m.Drawn->Last = false;
    return PlanAfterRound(m, id, [&r, p, id, m] -> Outcome {
        const auto selection = Handles(r.Resources.get<const MeshStore>(), id, m);
        const auto staged = std::make_shared<StageRound *>(&m.Topology);
        const auto decimate = [&r, m, staged](const MeshTopologyTask &task, std::function<void()> next) {
            (void)Stage(r, task, Later(m, **staged));
            (*staged)->Later.push_back([staged, next = std::move(next)](StageRound &later) {
                *staged = &later;
                next();
            });
        };
        const auto done = [id, planned = m.Planned](bool changed) {
            if (planned) *planned = changed ? Outcome{id} : Outcome{std::unexpected(NodeFault::Selection)};
        };
        if (!RecordSimplify(r, ReadsOf(m.Step), id, selection, p.Tolerance, p.Ratio, p.Triangles, decimate, done)) return std::unexpected(NodeFault::Selection);
        return id;
    });
}
// Read face flips after each connected component round.
Outcome Run(state::Registry &r, RecalculateNormals, uint32_t id, const Masks &m) {
    return PlanAfterRound(m, id, [&r, id, m] {
        const auto selection = Handles(r.Resources.get<const MeshStore>(), id, m);
        const auto record = [&](mtl::ComputeChain &chain, auto then) { RecordFaceFlips(r.Resources.get<const MeshStore>(), GetMeshPipelines(r), chain, id, selection, std::move(then)); };
        return AfterReads<std::vector<uint32_t>>(id, m, record, [&r, id, m, selection](std::vector<uint32_t> faces) -> Outcome {
            if (faces.empty()) return id;
            faces.insert(faces.begin(), uint32_t(faces.size()));
            return Stage(r, MeshTopologyTask{.SourceId = id, .Op = MeshTopologyOp::FlipNormals, .List = std::move(faces), .Selection = selection}, m);
        });
    });
}

Outcome PlanAfterReads(state::Registry &r, uint32_t id, const Masks &m, auto &&record) {
    return PlanAfterRound(m, id, [&r, id, m, record] {
        const auto selection = Handles(r.Resources.get<const MeshStore>(), id, m);
        return AfterReads<std::optional<MeshTopologyTask>>(id, m, [&](mtl::ComputeChain &chain, auto then) { record(chain, Mesh{r.Resources.get<const MeshStore>(), id}, selection, std::move(then)); }, [&r, m, selection](std::optional<MeshTopologyTask> task) {
            if (task && task->Op == MeshTopologyOp::AddPrimitives) task->Selection = selection;
            return Stage(r, std::move(task), m); });
    });
}
Outcome Run(state::Registry &r, const Fill &p, uint32_t id, const Masks &m) {
    return PlanAfterReads(r, id, m, [&r, sides = p.Sides](mtl::ComputeChain &chain, const Mesh &mesh, const GeometrySelection &selection, auto then) { RecordFillTask(r, chain, mesh, selection, sides, std::move(then)); });
}
Outcome Run(state::Registry &r, BridgeEdgeLoops, uint32_t id, const Masks &m) {
    return PlanAfterReads(r, id, m, [&r](mtl::ComputeChain &chain, const Mesh &mesh, const GeometrySelection &selection, auto then) { RecordBridgeEdgeLoopsTask(r, chain, mesh, selection, std::move(then)); });
}
Outcome Run(state::Registry &r, const GridFill &p, uint32_t id, const Masks &m) {
    return PlanAfterReads(r, id, m, [&r, span = p.Span](mtl::ComputeChain &chain, const Mesh &mesh, const GeometrySelection &selection, auto then) { RecordGridFillTask(r, chain, mesh, selection, span, std::move(then)); });
}
// Select edges only because the kernel connects the opposite vertices.
Outcome Run(state::Registry &r, EdgeRotate, uint32_t id, const Masks &m) {
    return Execute(r, id, m, [&r, id, m] { return std::optional{MeshTopologyTask{.SourceId = id, .Op = MeshTopologyOp::RotateEdges, .SelectionElement = Element::Edge, .Selection = GeometrySelection{.Edges = Handles(r.Resources.get<const MeshStore>(), id, m).Edges}}}; });
}
Outcome Run(state::Registry &r, const BeautifyFaces &, uint32_t id, const Masks &m) {
    return PlanAfterReads(r, id, m, [&r](mtl::ComputeChain &chain, const Mesh &mesh, const GeometrySelection &selection, auto then) { RecordBeautifyFaceTask(r, chain, mesh, selection, std::move(then)); });
}
// Replan from surviving elements after each iteration until nothing changes or `remaining` reaches zero.
Outcome Unsubdivided(state::Registry &r, Outcome edited, GeometrySelection selection, uint32_t remaining, const Masks &m) {
    if (!edited || !remaining) return edited;
    m.Topology.Later.push_back([&r, selection = std::move(selection), remaining, id = *edited, m](StageRound &later) {
        const auto staged = Later(m, later);
        const auto &meshes = r.Resources.get<const MeshStore>();
        auto surviving = staged.Publish ? EditorGeometrySelection(meshes, id) : selection;
        for (const auto [element, handles] : {std::pair{Element::Vertex, &surviving.Vertices}, std::pair{Element::Edge, &surviving.Edges}, std::pair{Element::Face, &surviving.Faces}}) {
            std::erase_if(*handles, [&](uint32_t handle) { return !meshes.IsLiveElement(id, element, ElementHandle{handle}); });
        }
        const auto record = [&](mtl::ComputeChain &chain, auto then) { RecordUnsubdivideTask(r, chain, Mesh{meshes, id}, surviving, std::move(then)); };
        (void)AfterReads<std::optional<MeshTopologyTask>>(id, staged, record, [&r, surviving, remaining, id, staged](std::optional<MeshTopologyTask> task) {
            return task ? Unsubdivided(r, Stage(r, std::move(task), staged), surviving, remaining - 1u, staged) : Outcome{id};
        });
    });
    return edited;
}
Outcome Run(state::Registry &r, const Unsubdivide &p, uint32_t id, const Masks &m) {
    return PlanAfterRound(m, id, [&r, p, id, m] {
        const auto selection = Handles(r.Resources.get<const MeshStore>(), id, m);
        const auto record = [&](mtl::ComputeChain &chain, auto then) { RecordUnsubdivideTask(r, chain, Mesh{r.Resources.get<const MeshStore>(), id}, selection, std::move(then)); };
        return AfterReads<std::optional<MeshTopologyTask>>(id, m, record, [&r, m, selection, remaining = std::clamp(p.Iterations, 1u, 1000u) - 1u](std::optional<MeshTopologyTask> task) { return Unsubdivided(r, Stage(r, std::move(task), m), selection, remaining, m); });
    });
}
Outcome Run(state::Registry &r, const Knife &p, uint32_t id, const Masks &m) {
    return Execute(r, id, m, [&r, p, id] {
        auto task = KnifeTask(Mesh{r.Resources.get<const MeshStore>(), id}, p.ViewProjection * ToMatrix(p.Frame), p.Extent, p.Start, p.End);
        task.Flags |= TopologyFlagSelectAll;
        return std::optional{std::move(task)};
    });
}
Outcome Run(state::Registry &r, const CycleCornerAttribute &p, uint32_t id, const Masks &m) {
    return EditFaceAttributes(r, id, m, p.Attribute == CornerAttribute::Colors, p.UVSet, uint32_t(p.Cycle));
}
// Record the parts sequentially after the selection passes complete.
// Accumulate changed triangles for deferred or end-of-step repair.
Outcome EditSharpness(state::Registry &r, uint32_t id, const Masks &masks, SelectionSource selection, EditSharpnessOperation operation, bool value, float angle = 0.f) {
    if (masks.Drawn) masks.Drawn->Recorded = true;
    AfterRound(masks, [&r, id, masks, selection = std::move(selection), operation, value, angle] {
        auto &chain = ReadsOf(masks.Step);
        RecordSharpness(r, chain, {id, selection}, operation, value, angle, [&r, &chain, id, masks](std::optional<SharpnessOperationChange> change) {
            if (!masks.Drawn || !change) return;
            r.Resources.get<GpuSceneState>().EditSelectionDirty = true;
            TakeShaded(r, chain, masks.Step.Repairs, *masks.Drawn, id, change->Triangles);
        });
    });
    return id;
}
Outcome Run(state::Registry &r, const MarkSharp &p, uint32_t id, const Masks &m) {
    const auto operation = m.Domain == Element::Face ? EditSharpnessOperation::SetSelectedFaces : m.Domain == Element::Edge ? EditSharpnessOperation::SetSelectedEdges :
                                                                                                                              EditSharpnessOperation::SetVertexEdges;
    return EditSharpness(r, id, m, SourceOf(r.Resources.get<const MeshStore>(), id, m), operation, p.Sharp);
}
Outcome Run(state::Registry &r, const Shade &p, uint32_t id, const Masks &m) {
    if (p.Mode == ShadeMode::ByAngle) return EditSharpness(r, id, m, GeometrySelection{}, EditSharpnessOperation::SmoothByAngle, false, p.Angle);
    return EditSharpness(r, id, m, GeometrySelection{}, p.Mode == ShadeMode::Smooth ? EditSharpnessOperation::SmoothAll : EditSharpnessOperation::SetAllFaces, p.Mode == ShadeMode::Flat);
}
Outcome Run(state::Registry &r, const DefineShape &p, uint32_t id, const Masks &m) {
    return PlanAfterRound(m, id, [&r, id, p]() -> Outcome {
        if (!r.Resources.get<MeshStore>().DefineShape(id, p.Id, p.Parent, p.Name.data(), p.Weight, p.Remove)) return std::unexpected(NodeFault::Parameter);
        return id;
    });
}
void AddValues(MeshSource &source, std::string_view name, AttributeType type, const auto &values) { source.Attrs.Custom.push_back(CustomAttributeOf(name, type, std::as_bytes(std::span{values}))); }
MeshSource ColoredSource(const ml::ColoredMesh &mesh) {
    MeshSource source;
    auto &positions = source.Data.Positions;
    positions.resize(mesh.Positions.size() / 3u);
    std::memcpy(positions.data(), mesh.Positions.data(), positions.size() * sizeof(vec3));
    source.Attrs.Colors0.emplace(std::vector<vec4>{}, AttributeDomain::Vertex);
    source.Attrs.Colors0ComponentCount = 3u;
    for (size_t at = 0u; at < mesh.Colors.size(); at += 3u) source.Attrs.Colors0->Values.push_back({mesh.Colors[at], mesh.Colors[at + 1u], mesh.Colors[at + 2u], 1.f});
    std::ranges::copy(mesh.Indices, source.Data.AddTriangleCorners(uint32_t(mesh.Indices.size())).begin());
    return source;
}
template<typename T> std::vector<T> TakeValues(std::span<const std::byte> &bytes, size_t count) {
    std::vector<T> values(count);
    std::memcpy(values.data(), bytes.data(), count * sizeof(T));
    bytes = bytes.subspan(count * sizeof(T));
    return values;
}
Outcome Run(state::Registry &r, const Unwrap &p, uint32_t id, const Masks &m) {
    if (r.Resources.get<const MeshStore>().Get(id).PointData.Count) return std::unexpected(NodeFault::NeedsMesh);
    return PlanAfterRound(m, id, [&r, p, id, m] {
        const auto record = [&](mtl::ComputeChain &chain, auto then) { RecordUnwrap(r.Resources.get<const MeshStore>(), GetMeshPipelines(r), chain, id, p.Angle, p.Padding, std::move(then)); };
        return AfterReads<std::vector<vec2>>(id, m, record, [&r, id](std::vector<vec2> uvs) -> Outcome {
            if (!uvs.empty()) r.Resources.get<MeshStore>().SetCornerUvs(id, uvs);
            return id;
        });
    });
}
// Copy each vertex's joints and weights from the nearest rig vertex, compared in `frame`.
Outcome RunSkin(state::Registry &r, const std::filesystem::path &file, const Affine &frame, uint32_t id, const Masks &m) {
    if (file.empty()) return id;
    auto rig = gltf::ReadRig(file);
    if (!rig || rig->Points.empty()) return std::unexpected(NodeFault::Model);
    return PlanAfterRound(m, id, [&r, id, frame, rig = std::move(*rig)] -> Outcome {
        auto &meshes = r.Resources.get<MeshStore>();
        const Mesh mesh{meshes, id};
        const auto handles = HandleList(mesh.vertices());
        if (handles.empty()) return id;
        auto positions = PositionsOf(mesh);
        if (frame != Affine{}) TransformPositions(frame, positions);
        const auto nearest = ml::NearestPoints(rig.Points, positions);
        const auto skin = meshes.CreateSkin(id);
        for (size_t i = 0u; i < handles.size(); ++i) {
            const auto *bones = &rig.Bones[size_t(nearest[i]) * 4u];
            const auto *weights = &rig.Weights[size_t(nearest[i]) * 4u];
            skin[handles[i]] = {.Joints = {bones[0], bones[1], bones[2], bones[3]}, .Weights = {weights[0], weights[1], weights[2], weights[3]}};
        }
        return id;
    });
}
// Joins follow face order, so skip stale joins of another face count.
Outcome RunParts(state::Registry &r, const std::filesystem::path &file, uint32_t count, uint32_t id, const Masks &m) {
    if (file.empty()) return id;
    const auto bytes = File::Read(file);
    if (!bytes || bytes->size() % (2u * sizeof(uint32_t)) != 0u) return std::unexpected(NodeFault::Model);
    std::span<const std::byte> rest{*bytes};
    return PlanAfterRound(m, id, [&r, id, count, joins = TakeValues<uint32_t>(rest, rest.size() / sizeof(uint32_t))] -> Outcome {
        auto &meshes = r.Resources.get<MeshStore>();
        const Mesh mesh{meshes, id};
        if (size_t(mesh.FaceCount()) != joins.size() / 2u + 1u) return id;
        const auto parts = ml::PartLabels(joins, count);
        static constexpr std::string_view Name{"part"};
        if (const auto existing = meshes.FindAttribute(id, Name); existing != InvalidOffset) meshes.ReleaseAttribute(existing);
        const auto attribute = meshes.AddAttribute(id, AttributeDomain::Face, AttributeType::Int, Name);
        if (!attribute) return std::unexpected(NodeFault::Attribute);
        const auto faces = HandleList(mesh.faces());
        std::vector<int32_t> values(size_t(std::ranges::max(faces)) + 1u);
        for (size_t f = 0u; f < faces.size(); ++f) values[faces[f]] = int32_t(parts[f]);
        meshes.SetAttribute<int32_t>(*attribute, 0u, std::span<const int32_t>{values});
        return id;
    });
}
Outcome Run(state::Registry &r, const TransformElements &p, uint32_t id, const Masks &m) {
    const bool mirrors = Dot(p.Mirror, p.Mirror) > 0.f;
    if (p.Delta == Transform{} && !mirrors) return id;
    return Reposition(r, id, m, PositionEditOp::Transform, 1.f, 1u, {.Transform = PositionTransform{p.Delta, p.Pivot, mirrors ? Normalize(p.Mirror) : vec3{}, p.AlignHandles}, .Shape = p.Shape}, p.Frame);
}
Outcome Run(state::Registry &r, MeshToPoints, uint32_t id, const Masks &m) {
    if (const auto shape = r.Resources.get<const MeshStore>().Points(id)) {
        if (shape->Basis != PointBasis::Points) return std::unexpected(NodeFault::Unavailable);
        return id;
    }
    return PlanAfterRound(m, id, [&r, id, m] -> Outcome {
        m.Step.ToPoints.push_back(id);
        if (!Mesh{r.Resources.get<const MeshStore>(), id}.EdgeCount()) return id;
        auto task = Task(id, MeshTopologyOp(uint32_t(DeleteMode::OnlyEdgesAndFaces)), {});
        return ExecuteStages(r, std::span{&task, 1u}, Masks{.Round = m.Round, .Step = m.Step, .Topology = m.Topology});
    });
}
// March in place over the lattice points used to evaluate Value.
Outcome Run(state::Registry &r, const LevelSet &p, uint32_t id, uint32_t attribute, const Masks &m) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    if (attribute == InvalidOffset || !ElementParameter(meshes, attribute, AttributeDomain::Vertex)) return std::unexpected(NodeFault::Attribute);
    const auto lattice = *LatticeOver(p.Min, p.Max, p.EdgeLength);
    auto &stages = m.Topology.Stages;
    if (stages.empty()) stages.emplace_back();
    stages.front().push_back({.Task = LevelSetTask(meshes, id, lattice, attribute, p.Level), .Created = m.Planned});
    return id;
}
Outcome Run(state::Registry &r, const SetPosition &p, uint32_t id, uint32_t attribute, const std::optional<PositionProgram> &program, const Masks &m) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    if (!program && (attribute == InvalidOffset || !ElementParameter(meshes, attribute, AttributeDomain::Vertex, AttributeType::Vec3))) return std::unexpected(NodeFault::Attribute);
    using Input = decltype(PositionOperationOptions::Input);
    return Reposition(r, id, m, PositionEditOp::Attribute, 1.f, 1u, {.Flags = p.Offset ? PositionEditAttributeOffset : 0u, .Input = program ? Input{*program} : Input{meshes.AttributeRef(attribute)}, .Shape = p.Shape});
}

std::string_view NameOf(const AttributeName &name) { return {name.data(), strnlen(name.data(), name.size())}; }

// Transfer temporary values without copying.
Outcome Store(MeshStore &meshes, std::string_view name, AttributeDomain domain, uint32_t id, const Operand &value, std::vector<uint32_t> &temporaries) {
    const auto attribute = value.Attribute;
    if (attribute == InvalidOffset && !value.Constant) return std::unexpected(NodeFault::Attribute);
    if (name.empty()) return std::unexpected(NodeFault::Parameter);
    if (attribute != InvalidOffset && meshes.GetAttribute(attribute).NameView() == name) return id;
    if (const auto i = FindCornerIndices(meshes, id, name); i != InvalidOffset) meshes.ReleaseAttribute(i);
    if (const auto existing = meshes.FindAttribute(id, name); existing != InvalidOffset) meshes.ReleaseAttribute(existing);
    if (attribute == InvalidOffset) return meshes.AddAttribute(id, domain, StorageOf(value.Constant->Type), name, value.Constant->Words) ? Outcome{id} : std::unexpected(NodeFault::Attribute);
    const auto temporary = std::ranges::find(temporaries, attribute);
    if (temporary == temporaries.end()) {
        const auto &entry = meshes.GetAttribute(attribute);
        const auto indices = entry.Domain == AttributeDomain::Corner ? FindCornerIndices(meshes, id, entry.NameView()) : InvalidOffset;
        if (!meshes.CopyAttribute(attribute, name)) return std::unexpected(NodeFault::Attribute);
        if (indices != InvalidOffset && !meshes.CopyAttribute(indices, CornerIndexName(name))) return std::unexpected(NodeFault::Attribute);
        return id;
    }
    temporaries.erase(temporary);
    return meshes.RenameAttribute(attribute, name) ? Outcome{id} : std::unexpected(NodeFault::Attribute);
}

void WriteSelection(MeshStore &meshes, uint32_t attribute, const GeometryMasks &masks) {
    const auto &held = meshes.GetAttribute(attribute);
    const auto element = ElementOf(held.Domain);
    const auto handles = ReadMasks(meshes, held.Record, element, masks.Get(element));
    if (handles.empty()) return;
    const auto count = handles.back() + 1u;
    const auto values = std::make_unique<bool[]>(count);
    for (const auto handle : handles) values[handle] = true;
    meshes.SetAttribute<bool>(attribute, 0u, std::span<const bool>{values.get(), count});
}
// Absent masks select every element.
Outcome Store(MeshStore &meshes, const StoreSelection &p, uint32_t id, const Masks &masks) {
    const auto name = NameOf(p.Name);
    if (name.empty()) return std::unexpected(NodeFault::Parameter);
    if (const auto existing = meshes.FindAttribute(id, name); existing != InvalidOffset) meshes.ReleaseAttribute(existing);
    const auto attribute = meshes.AddAttribute(id, AttributeDomainOf(masks.Domain), AttributeType::Bool, name, {masks.In ? 0u : 1u});
    if (!attribute) return std::unexpected(NodeFault::Attribute);
    if (masks.In) WriteSelection(meshes, *attribute, *masks.In);
    return id;
}

// Copy instance attributes after evaluation completes.
Outcome Run(state::Registry &r, const InstanceOnPoints &p, uint32_t id, const Masks &m, const LinkedAttributes &linked) {
    return PlanAfterRound(m, id, [&r, p, id, m, linked] -> Outcome {
        auto &meshes = r.Resources.get<MeshStore>();
        const auto rotation = ElementParameter(meshes, linked.Of<&InstanceOnPoints::Rotation>(), AttributeDomain::Vertex, AttributeType::Vec4);
        const auto scale = ElementParameter(meshes, linked.Of<&InstanceOnPoints::Scale>(), AttributeDomain::Vertex, AttributeType::Vec3);
        if (Mesh{meshes, id}.EdgeCount()) {
            auto task = Task(id, MeshTopologyOp(uint32_t(DeleteMode::OnlyEdgesAndFaces)), {});
            (void)ExecuteStages(r, std::span{&task, 1u}, Masks{.Round = m.Round, .Step = m.Step, .Topology = m.Topology});
        }
        for (const auto &[name, type, value, attribute] : {std::tuple{InstanceRotation, AttributeType::Vec4, Words(p.Rotation), rotation.value_or(InvalidOffset)}, std::tuple{InstanceScale, AttributeType::Vec3, Words(p.Scale), scale.value_or(InvalidOffset)}}) {
            if (const auto existing = meshes.FindAttribute(id, name); existing != InvalidOffset) meshes.ReleaseAttribute(existing);
            if (attribute != InvalidOffset) (void)meshes.CopyAttribute(attribute, name);
            else (void)meshes.AddAttribute(id, AttributeDomain::Vertex, type, name, value);
        }
        if (!rotation) return std::unexpected(rotation.error());
        return scale ? Outcome{id} : std::unexpected(scale.error());
    });
}

// Mirror each selectable domain by block and reuse each record's masks for one node at a time.
struct MaskArenas {
    explicit MaskArenas(mtl::BufferContext &buffers)
        : Domains{BufferArena<SelectionBlock>{buffers, mtl::BufferLifetime::Workspace}, BufferArena<SelectionBlock>{buffers, mtl::BufferLifetime::Workspace}, BufferArena<SelectionBlock>{buffers, mtl::BufferLifetime::Workspace}} {}
    std::array<BufferArena<SelectionBlock>, 3> Domains;
};
GeometryMasks MasksOf(MeshStore &meshes, std::optional<MaskArenas> &arenas, uint32_t id) {
    if (!arenas) arenas.emplace(meshes.BufferContext());
    auto &domains = arenas->Domains;
    for (uint32_t d = 0u; d < 3u; ++d) {
        const auto owned = meshes.GetBlockList(id, SelectionDomains[d]).Blocks;
        if (!owned.empty()) domains[d].Mirror({0u, std::ranges::max(owned) + 1u});
    }
    return {{&domains[0], 0u}, {&domains[1], 0u}, {&domains[2], 0u}};
}
// Clear the record's blocks before calling `fill(domain, masks)` for each domain.
GeometryMasks ZeroedMasks(MeshStore &meshes, std::optional<MaskArenas> &arenas, uint32_t id, auto &&fill) {
    const auto geometry = MasksOf(meshes, arenas, id);
    for (uint32_t d = 0u; d < 3u; ++d) {
        const auto owned = meshes.GetBlockList(id, SelectionDomains[d]).Blocks;
        const auto masks = owned.empty() ? std::span<SelectionBlock>{} : arenas->Domains[d].GetMutable({0u, std::ranges::max(owned) + 1u});
        for (const auto block : owned) masks[block] = SelectionBlock{};
        fill(d, masks);
    }
    return geometry;
}
// Return no masks for all elements and derive other domains in the record's lane for published selections.
std::optional<GeometryMasks> UploadSelection(state::Registry &r, std::optional<MaskArenas> &arena, uint32_t id, const InlineSelection *selection, mtl::ComputeChain &chain, uint32_t *fault = nullptr) {
    if (!selection) return {};
    auto &meshes = r.Resources.get<MeshStore>();
    const bool identified = !selection->Published && !selection->PointIds.empty();
    const std::array lists{&selection->Vertices, &selection->Edges, &selection->Faces};
    const auto uploaded = ZeroedMasks(meshes, arena, id, [&](uint32_t d, std::span<SelectionBlock> masks) {
        const auto entries = WithDomain(meshes.Arenas(), SelectionDomains[d], [&](const auto &elements) { return elements.Entries(DomainSet(meshes.Get(id), SelectionDomains[d])); });
        // A literal may predate the record.
        // Ignore blocks beyond the current table.
        const auto write = [&](uint32_t local, const SelectionBlock &words) {
            if (local < entries.size() && entries[local] != InvalidOffset) masks[entries[local]] = words;
        };
        if (d == 0 && identified) return;
        if (!selection->Published) ForEachSelectedBlock(*lists[d], write);
        else if (SelectionElements[d] == selection->Domain) {
            const auto bits = meshes.GetSelectedElements(id, selection->Domain).Bits;
            for (auto block : entries)
                if (block != InvalidOffset)
                    std::copy_n(bits.data() + block * MeshElementBlockWords, MeshElementBlockWords, masks[block].begin());
        }
    });
    if (identified) {
        const auto shape = meshes.Points(id);
        if (!shape || !shape->Ids) {
            if (fault) *fault = InvalidOffset;
        } else if (shape->Controls) {
            const auto &record = meshes.Get(id);
            const uint32_t count = selection->PointIds.size();
            PointIdMask job{
                .Data = meshes.PointBinding(record), .Bits = MaskBinding(uploaded.Vertices), .Keys = chain.Upload(std::as_bytes(std::span{selection->PointIds})), .Controls = shape->Controls, .Count = count, .Seen = chain.Scratch.Allocate(TileCount(count, 32)).Offset, .Fault = chain.Scratch.Allocate(1).Offset
            };
            job.Bits.Offset += meshes.Arenas().Vertices.Dense(record.Vertices).Offset / 32;
            if (fault) *fault = job.Fault;
            chain.Lane(id, [&] { mtl::GatherPass(chain, GetMeshPipelines(r)[MeshPass::PointIdSelection], job, job.Controls); });
        }
    }
    if (selection->Published) chain.Lane(id, [&] { meshes.DeriveSelectionMasks(r, chain, id, uploaded, selection->Domain); });
    return uploaded;
}

constexpr std::string_view TemporaryPrefix = ".cook.";
std::string TemporaryName(uint32_t node, uint32_t socket) { return std::format("{}{}.{}", TemporaryPrefix, node, socket); }
void ReleasePrefixed(MeshStore &meshes, uint32_t id, std::string_view prefix) {
    ReleaseAttributes(meshes, id, [&](const NamedAttribute &a) { return a.NameView().starts_with(prefix); });
}

bool Takes(const CookPlan &plan, uint32_t node, uint16_t socket, DataType type) { return NodeSockets(plan, node)[socket].Types & TypeBit(type); }
// Return the constant, compatible scalar output or stored varying field for the input socket.
// Return no value for an incompatible type or failed evaluation.
Operand OperandOf(const CookPlan &plan, std::span<const SocketValue> values, std::span<const uint32_t> attributes, uint32_t node, uint32_t input) {
    if (input >= InputCount[plan.Nodes[node].Kind]) return {};
    const auto link = plan.Inputs[plan.InputFirst[node] + input];
    if (link.Constant) return Takes(plan, node, uint16_t(input), link.Constant->Type) ? Operand{.Constant = link.Constant} : Operand{};
    if (link.FromNode == NoNode) return {};
    if (NodeSockets(plan, link.FromNode)[link.FromSocket].Varies) return {attributes.empty() ? InvalidOffset : attributes[input]};
    const auto &source = values[plan.SocketFirst[link.FromNode] + link.FromSocket];
    if (!Takes(plan, node, uint16_t(input), source.Type)) return {};
    return {.Constant = NumericValue{source.Value, source.Type}};
}
// Clamp to the parameter range and interpret MaterialX integers as signed.
template<typename K> K Parameters(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, std::optional<double> seconds = {}) {
    const auto &[entity, kind, parent, in_builtin_subgraph] = plan.Nodes[node];
    auto p = Authored(r, plan.Nodes[node]).get<const K>(entity);
    // Sample the generator's own settings before applying any overrides from connected ports.
    if constexpr (Generator<K>)
        if (seconds && !in_builtin_subgraph)
            for (const auto &ch : ChannelsOf(animation::ActiveClip(r, entity))) animation::ApplyChannel(p, ch, seconds);
    if constexpr (field::Walkable<K>) {
        const auto [first, end] = ParameterRange(kind);
        for (auto s = first; s < end; ++s) {
            const auto value = OperandOf(plan, values, {}, node, s).Constant;
            if (!value) continue;
            AssignSocketParameter(p, KindSockets(kind)[s], value->Words);
        }
    }
    return p;
}
// Prefer the subgraph port's selection over the node's literal.
const InlineSelection *SelectionLiteral(const state::Registry &r, const CookPlan &plan, uint32_t node, uint16_t socket) {
    const auto &link = plan.Inputs[plan.InputFirst[node] + socket];
    if (link.SelectionUse != NoNode) return &*NodePortOf(Authored(r, plan.Nodes[link.SelectionUse]), plan.Nodes[link.SelectionUse].Entity, link.SelectionPort)->Selection;
    return Authored(r, plan.Nodes[node]).try_get<const InlineSelection>(plan.Nodes[node].Entity);
}
// Use the literal's edit domain, the operator's domain for a linked selection or Vertex for all elements.
Element SelectionDomain(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, uint16_t socket) {
    if (const auto *literal = SelectionLiteral(r, plan, node, socket)) return literal->Domain;
    const auto &link = plan.Inputs[plan.InputFirst[node] + socket];
    if (link.FromNode == NoNode && !link.Constant) return Element::Vertex;
    const auto &[entity, kind, parent, in_builtin_subgraph] = plan.Nodes[node];
    auto domain = Element::Vertex;
    VisitKind(kind, [&]<typename K> { domain = NaturalDomain(values.empty() ? Authored(r, plan.Nodes[node]).get<const K>(entity) : Parameters<K>(r, plan, values, node)); });
    return domain;
}
// Treat socket constants as Boolean field operands.
// A missing selection socket selects every element.
NodeSelection ResolveSelection(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, std::span<const uint32_t> attributes, uint32_t node) {
    const auto sockets = KindSockets(plan.Nodes[node].Kind);
    const auto socket = uint16_t(std::ranges::find(sockets, true, &Socket::Selection) - sockets.begin());
    if (socket == sockets.size()) return {};
    const auto *literal = SelectionLiteral(r, plan, node, socket);
    const auto &link = plan.Inputs[plan.InputFirst[node] + socket];
    const bool linked = link.FromNode != NoNode || link.Constant;
    return {.Field = linked ? std::optional{OperandOf(plan, values, attributes, node, socket)} : std::nullopt, .Literal = literal && !literal->All ? literal : nullptr, .Domain = SelectionDomain(r, plan, values, node, socket)};
}
LinkedAttributes LinkedParameters(const CookPlan &plan, std::span<const SocketValue> values, std::span<const uint32_t> attributes, uint32_t node, const std::array<std::optional<PositionProgram>, MaxInputs> &programs) {
    const auto kind = plan.Nodes[node].Kind;
    const auto sockets = KindSockets(kind);
    const auto [first, end] = ParameterRange(kind);
    LinkedAttributes linked{.Programs = programs};
    linked.Attributes.fill(InvalidOffset);
    for (auto s = first; s < end; ++s) {
        if (sockets[s].Varies) linked.Attributes[s] = OperandOf(plan, values, attributes, node, s).Attribute;
    }
    return linked;
}

struct OpProgram {
    ops::Domain Domain;
    OpGraph Graph;
    const ops::Compiled *Compiled;
};
// Include filters without images in the program key.
using OpProgramKey = std::tuple<uint32_t, uint32_t, ops::Domain, ops::Domain, std::vector<std::pair<uint32_t, uint16_t>>, std::vector<uint32_t>>;
// Only op nodes and their readers contribute entity IDs to the plan shape.
struct PlanShape {
    std::vector<NodeRecord> Nodes;
    std::vector<PlanLink> Inputs;
    std::vector<Socket> Sockets;
    std::vector<uint32_t> Order, InputFirst, SocketFirst;
    bool operator==(const PlanShape &) const = default;
};
PlanShape ShapeOf(const CookPlan &plan) {
    const auto op = [&](uint32_t node) { return node != NoNode && plan.Nodes[node].Kind == KindOf<Op>; };
    PlanShape shape{.Inputs = plan.Inputs, .Sockets = plan.ViewSockets, .Order = plan.Order, .InputFirst = plan.InputFirst, .SocketFirst = plan.SocketFirst};
    shape.Nodes.reserve(plan.Nodes.size());
    for (uint32_t n = 0u; n < plan.Nodes.size(); ++n) {
        const auto &node = plan.Nodes[n];
        const bool reads = op(n) || std::ranges::any_of(NodeLinks(plan, n), [&](const PlanLink &link) { return op(link.FromNode); });
        shape.Nodes.push_back({reads ? node.Entity : state::Null, node.Kind, node.Parent, node.InBuiltinSubgraph});
    }
    return shape;
}
uint64_t HashOf(const PlanShape &shape) {
    uint64_t h = shape.Nodes.size();
    const auto mix = [&h](uint64_t value) { h = store::Mix64(h ^ value); };
    for (const auto &node : shape.Nodes) mix(uint64_t(state::Integral(node.Entity)) << 32 | uint64_t(node.Kind) << 16 | node.InBuiltinSubgraph), mix(node.Parent);
    for (const auto &link : shape.Inputs) {
        mix(uint64_t(link.FromNode) << 32 | link.FromSocket);
        if (link.Constant) {
            mix(uint64_t(link.Constant->Type));
            for (const auto word : link.Constant->Words) mix(word);
        }
        if (link.Text) mix(std::hash<std::string>{}(*link.Text));
    }
    for (const auto &socket : shape.Sockets) mix(uint64_t(socket.Types) << 8 | socket.Varies);
    for (const auto *values : {&shape.Order, &shape.InputFirst, &shape.SocketFirst})
        for (const auto value : *values) mix(value);
    return h;
}
// Compile once per plan shape across meshes using the same subgraph.
struct OpPass {
    ShutterSample *Shutter{};
    std::map<state::Entity, CacheSample> Samples;
    std::vector<PlanShape> Shapes;
    std::unordered_multimap<uint64_t, uint32_t> ShapesByHash;
    std::deque<OpLayout> Layouts;
    std::map<state::Entity, uint32_t> MeshShapes;
    std::map<OpProgramKey, OpProgram> Programs;
    std::map<std::pair<uint32_t, std::string>, OpProgram> Splits; // Split program by shape and temporary name
    std::set<std::pair<uint32_t, std::vector<bool>>> Prepared; // Compiled shapes and required nodes
    std::map<state::Entity, std::vector<bool>> Reset; // Nodes with reset faults by mesh
    double Frame;
    float Time;
    std::optional<double> SampleTime;
    std::map<state::Entity, uint32_t> Records; // Object Info uses these records instead of drawn records at other frames
    std::optional<MaskArenas> Masks;
};
OpPass PassAt(const state::Registry &r, double frame) {
    return {.Frame = frame, .Time = float(animation::FrameSeconds(r, frame))};
}
// Published and display evaluations cache images per occurrence at the cook frame.
// Unheld lists filters without images in evaluation order for direct reads of their inputs.
struct OpCook {
    OpPass &Pass;
    state::Entity Mesh;
    uint32_t Shape;
    const OpLayout &Layout;
    SlotOffset Values;
    bool Publish, Keeps;
    std::vector<uint32_t> Unheld{};
    std::vector<std::string> Texts{}; // Indexed by SocketValue::Text
};
// Index program values relative to the graph's first value.
SlotOffset ValuesOf(const OpCook &cook, const OpProgram &program) { return {cook.Values.Slot, cook.Values.Offset + program.Graph.Base}; }
bool HasOps(const CookPlan &plan) {
    return std::ranges::any_of(plan.Nodes, [](const NodeRecord &node) { return node.Kind == KindOf<Op>; });
}
uint32_t ShapeIn(OpPass &pass, const state::Registry &r, state::Entity mesh, const CookPlan &plan) {
    if (const auto found = pass.MeshShapes.find(mesh); found != pass.MeshShapes.end()) return found->second;
    auto shape = ShapeOf(plan);
    const auto hash = HashOf(shape);
    const auto [first, last] = pass.ShapesByHash.equal_range(hash);
    const auto match = std::find_if(first, last, [&](const auto &entry) { return pass.Shapes[entry.second] == shape; });
    const auto index = match != last ? match->second : uint32_t(pass.Shapes.size());
    if (match == last) {
        pass.Shapes.push_back(std::move(shape));
        pass.Layouts.push_back(LayoutOf(r, plan));
        pass.ShapesByHash.emplace(hash, index);
    }
    pass.MeshShapes.emplace(mesh, index);
    return index;
}
const OpLayout &LayoutIn(OpPass &pass, const state::Registry &r, state::Entity mesh, const CookPlan &plan) {
    static const OpLayout None{};
    return HasOps(plan) ? pass.Layouts[ShapeIn(pass, r, mesh, plan)] : None;
}

ops::Domain DomainNamed(std::string_view name) {
    if (name == "edge") return ops::Domain::Edge;
    if (name == "face") return ops::Domain::Face;
    if (name == "corner") return ops::Domain::Corner;
    return ops::Domain::Vertex;
}
struct StoredDomains {
    ops::Domain Input, Output;
};
StoredDomains StoredDomainsOf(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node) {
    const auto &op = Authored(r, plan.Nodes[node]).get<const Op>(plan.Nodes[node].Entity);
    // Every declaration of a stored-field op has the same text inputs.
    const auto declaration = mx::NodeDeclarations(mx::Libraries(), op.Node).front();
    const auto domain = [&](std::string_view input) { return DomainNamed(TextOf(op, input, declaration)); };
    switch (StoredOpOf(op.Node)->Domains) {
        case StoredDomainRule::Text: return {domain("domain"), domain("domain")};
        case StoredDomainRule::SourceTarget: return {domain("source"), domain("target")};
        case StoredDomainRule::Selection: {
            const auto selected = ops::DomainOf(AttributeDomainOf(SelectionDomain(r, plan, values, node, 0u)));
            return {selected, selected};
        }
        case StoredDomainRule::Vertex: return {ops::Domain::Vertex, ops::Domain::Vertex};
        case StoredDomainRule::Edge: return {ops::Domain::Edge, ops::Domain::Edge};
    }
    std::unreachable();
}
// Evaluate varying inputs on the consumer's domain.
// Use node parameters when socket values are unavailable.
ops::Domain InputDomain(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, uint16_t socket) {
    const auto &[entity, kind, parent, in_builtin_subgraph] = plan.Nodes[node];
    const auto &at = Authored(r, plan.Nodes[node]);
    if (kind == KindOf<Op>) return IsFilterOp(r, plan, node) ? ops::Domain::Uv : StoredDomainsOf(r, plan, values, node).Input;
    if (KindSockets(kind)[socket].Selection) return ops::DomainOf(AttributeDomainOf(SelectionDomain(r, plan, values, node, socket)));
    if (kind == KindOf<StoreNamedAttribute>) return ops::DomainOf(at.get<const StoreNamedAttribute>(entity).Domain);
    if (kind == KindOf<Capture>) return ops::DomainOf(at.get<const Capture>(entity).Domain);
    if (kind == KindOf<Bake>) return ops::Domain::Texel;
    auto domain = ops::Domain::Vertex;
    VisitKind(kind, [&]<typename K> { domain = ops::DomainOf(FieldDomain(values.empty() ? at.get<const K>(entity) : Parameters<K>(r, plan, values, node))); });
    return domain;
}

struct OpRequest {
    ops::Domain Domain;
    std::vector<std::pair<uint32_t, uint16_t>> Outputs;
    std::vector<std::pair<uint16_t, uint32_t>> Inputs{}; // Input socket and index of the output it reads
    std::optional<uint16_t> Called{}; // Single input evaluated per element
    ops::Domain Colors{ops::Domain::Corner};
};
// Selections on non-op nodes, per-vertex position parameters and Bake values can evaluate programs directly.
bool CallsAtElements(uint16_t kind, uint16_t socket) {
    if (kind == KindOf<Op>) return false;
    const auto input = KindSockets(kind)[socket];
    return input.Selection || input.Called || (input.Varies && kind == KindOf<Bake>);
}
// Group requests by domain and issue separate requests for programs called per element.
// Stored-field ops also request uniform inputs, while filters request varying inputs only.
std::vector<OpRequest> RequestsOf(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, ops::Domain colors) {
    std::vector<OpRequest> requests;
    const auto kind = plan.Nodes[node].Kind;
    const bool stored = kind == KindOf<Op>;
    for (uint16_t slot = 0; slot < InputsOf(plan, node); ++slot) {
        const auto &link = plan.Inputs[plan.InputFirst[node] + slot];
        const auto socket = SlotSocket(kind, slot);
        if (!IsInlineOp(r, plan, link.FromNode) || !NodeSockets(plan, node)[socket].Varies) continue;
        if ((!stored || IsFilterOp(r, plan, node)) && !NodeSockets(plan, link.FromNode)[link.FromSocket].Varies) continue;
        const auto domain = InputDomain(r, plan, values, node, socket);
        const std::pair output{link.FromNode, link.FromSocket};
        if (CallsAtElements(kind, socket)) {
            requests.push_back({domain, {output}, {{socket, 0u}}, socket, colors});
            continue;
        }
        auto request = std::ranges::find_if(requests, [&](const OpRequest &request) { return request.Domain == domain && !request.Called; });
        if (request == requests.end()) request = requests.insert(requests.end(), OpRequest{domain, {}, {}, {}, colors});
        auto read = std::ranges::find(request->Outputs, output);
        if (read == request->Outputs.end()) read = request->Outputs.insert(read, output);
        request->Inputs.emplace_back(socket, uint32_t(read - request->Outputs.begin()));
    }
    return requests;
}

// Return the stored field or geompropvalue property name, if any.
std::optional<std::string_view> ReadName(const mx::Library &lib, const ops::Node &node) {
    const auto *named = std::get_if<std::string>(&node.Op);
    if ((named ? std::string_view{*named} : lib.Declarations[std::get<uint32_t>(node.Op)].Node) != "geompropvalue") return {};
    const auto input = std::ranges::find(node.Inputs, "geomprop", &ops::Input::Name);
    return input == node.Inputs.end() ? std::string_view{} : std::string_view{std::get<std::string>(std::get<ops::Literal>(input->Source).Value)};
}

// Reuse compiled programs for matching shapes and filters without images.
OpProgram &ProgramOf(state::Registry &r, OpPass &pass, uint32_t shape, const CookPlan &plan, const OpLayout &layout, uint32_t consumer, const OpRequest &request, std::span<const uint32_t> unheld = {}) {
    OpProgramKey key{shape, consumer, request.Domain, request.Colors, request.Outputs, {unheld.begin(), unheld.end()}};
    if (const auto found = pass.Programs.find(key); found != pass.Programs.end()) return found->second;
    auto graph = OpGraphOf(r, plan, layout, request.Outputs, unheld);
    graph.Graph.Colors = request.Colors;
    for (const auto &read : graph.Reads) std::get<std::string>(std::get<ops::Literal>(graph.Graph.Nodes[read.Node].Inputs.front().Source).Value) = TemporaryName(read.From, read.Socket);
    const auto &compiled = ops::CompileShared(ops::GetDrivers(r), graph.Graph, request.Domain);
    return pass.Programs.emplace(std::move(key), OpProgram{request.Domain, std::move(graph), &compiled}).first->second;
}
// Return the split graph with relative offsets and the position of its first word in the graph's block.
std::pair<ops::Graph, uint32_t> Rebased(const ops::Split &split, uint32_t base) {
    auto graph = split.Graph;
    const auto first = Rebase(graph);
    return {std::move(graph), base + first};
}
bool EvaluatesPrograms(const state::Registry &r, const CookPlan &plan, uint32_t n) {
    return (!IsInlineOp(r, plan, n) || IsFilterOp(r, plan, n)) && (plan.Demanded.empty() || plan.Demanded[n]);
}
// Visit scalar connections as (reader, op, output socket, taken).
// Accept only uniform outputs of compatible types.
// Stored-field ops and filters consume varying inputs as whole fields.
void ForEachSingle(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, auto &&visit) {
    for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
        if (!EvaluatesPrograms(r, plan, n)) continue;
        const bool stored = plan.Nodes[n].Kind == KindOf<Op>;
        for (uint16_t slot = 0; slot < InputsOf(plan, n); ++slot) {
            const auto &link = plan.Inputs[plan.InputFirst[n] + slot];
            const auto socket = SlotSocket(plan.Nodes[n].Kind, slot);
            if (link.FromNode == NoNode || plan.Nodes[link.FromNode].Kind != KindOf<Op> || (stored && NodeSockets(plan, n)[socket].Varies)) continue;
            if (NodeSockets(plan, link.FromNode)[link.FromSocket].Varies) {
                if (!NodeSockets(plan, n)[socket].Varies) visit(n, link.FromNode, link.FromSocket, false);
                continue;
            }
            const auto type = OutputType(r, plan, layout, link.FromNode, link.FromSocket);
            visit(n, link.FromNode, link.FromSocket, !type || Takes(plan, n, socket, *DataTypeOf(*type)));
        }
    }
}
// Return the source value and constant or dot nodes, or none for an output evaluated at one point.
struct PassedValue {
    std::vector<uint32_t> Nodes;
    const OpLayout::Slot *Slot;
};
std::optional<PassedValue> Passed(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, uint32_t node) {
    std::vector<uint32_t> nodes;
    for (;;) {
        const auto &op = Authored(r, plan.Nodes[node]).get<const Op>(plan.Nodes[node].Entity);
        if (!layout.Nodes[node].Declaration || (op.Node != "constant" && op.Node != "dot")) return {};
        nodes.push_back(node);
        const auto from = plan.Inputs[plan.InputFirst[node]].FromNode;
        if (from == NoNode) break;
        if (plan.Nodes[from].Kind != KindOf<Op>) return {};
        node = from;
    }
    const std::string_view input{DefinitionOf(Authored(r, plan.Nodes[node]).get<const Op>(plan.Nodes[node].Entity).Node)->Sockets.front().Name};
    const auto slot = std::ranges::find_if(layout.Slots, [&](const OpLayout::Slot &s) { return s.Node == node && s.Input == input; });
    if (slot == layout.Slots.end()) return {};
    return PassedValue{std::move(nodes), &*slot};
}
// Precompile input programs for records with faces, cross-domain splits and uniform outputs.
void PrepareOpPrograms(state::Registry &r, OpPass &pass, state::Entity mesh, const CookPlan &plan) {
    if (!HasOps(plan)) return;
    const auto shape = ShapeIn(pass, r, mesh, plan);
    if (!pass.Prepared.emplace(shape, plan.Demanded).second) return;
    const auto &layout = pass.Layouts[shape];
    auto &drivers = ops::GetDrivers(r);
    const auto prepare = [&](this const auto &self, const ops::Compiled &compiled) -> void {
        for (const auto &attribute : compiled.Program ? std::span{compiled.Program->Attributes} : std::span<const ops::Attribute>{}) {
            if (attribute.Source) self(ops::CompileShared(drivers, Rebased(*attribute.Source, 0u).first, attribute.Source->Domain));
        }
    };
    for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
        if (!EvaluatesPrograms(r, plan, n)) continue;
        for (const auto &request : RequestsOf(r, plan, {}, n, ops::Domain::Corner)) prepare(*ProgramOf(r, pass, shape, plan, layout, n, request).Compiled);
    }
    ForEachSingle(r, plan, layout, [&](uint32_t, uint32_t from, uint16_t socket, bool taken) {
        if (taken && !Passed(r, plan, layout, from)) ProgramOf(r, pass, shape, plan, layout, from, {ops::Domain::Point, {{from, socket}}});
    });
}
bool ReadsTexcoords(ops::Drivers &drivers, const ops::Compiled &compiled) {
    if (!compiled.Program) return false;
    if (compiled.Program->Needs & OpNeedsTexcoords) return true;
    return std::ranges::any_of(compiled.Program->Attributes, [&](const ops::Attribute &attribute) { return attribute.Source && ReadsTexcoords(drivers, ops::CompileShared(drivers, Rebased(*attribute.Source, 0u).first, attribute.Source->Domain)); });
}
// Return sorted occurrences of required generators whose UV set 0 a Bake or op program reads downstream.
std::vector<NodePath> ReadGenerators(state::Registry &r, OpPass &pass, state::Entity mesh, const CookPlan &plan, std::span<const uint32_t> generators) {
    const auto demanded = [&](uint32_t n) { return plan.Demanded.empty() || plan.Demanded[n]; };
    std::vector<int8_t> reads(plan.Nodes.size(), -1);
    const auto read = [&](uint32_t n) {
        if (reads[n] >= 0) return reads[n] != 0;
        reads[n] = plan.Nodes[n].Kind == KindOf<Bake> || (HasOps(plan) && EvaluatesPrograms(r, plan, n) && std::ranges::any_of(RequestsOf(r, plan, {}, n, ops::Domain::Corner), [&](const OpRequest &request) {
                                                              const auto shape = ShapeIn(pass, r, mesh, plan);
                                                              return ReadsTexcoords(ops::GetDrivers(r), *ProgramOf(r, pass, shape, plan, pass.Layouts[shape], n, request).Compiled);
                                                          }));
        return reads[n] != 0;
    };
    std::vector<NodePath> read_generators;
    for (const auto g : generators) {
        if (!demanded(g)) continue;
        std::vector<bool> seed(plan.Nodes.size());
        seed[g] = true;
        const auto after = Downstream(plan, std::move(seed));
        if (std::ranges::any_of(plan.Order, [&](uint32_t n) { return n != g && after[n] && demanded(n) && read(n); })) read_generators.emplace_back(std::from_range, PathOf(plan, g));
    }
    std::ranges::sort(read_generators);
    return read_generators;
}
void ResetFaults(state::Registry &r, OpCook &cook, const CookPlan &plan, std::span<const uint32_t> nodes) {
    if (!cook.Publish) return;
    auto &reset = cook.Pass.Reset[cook.Mesh];
    reset.resize(plan.Nodes.size());
    for (const auto n : nodes) {
        if (!reset[n]) Drop<NodeError>(r, PathOf(plan, n));
        reset[n] = true;
    }
}
using GraphFault = std::pair<uint32_t, NodeFault>;
// Reset op faults once per pass before reporting compilation and evaluation failures.
void ApplyFaults(state::Registry &r, OpCook &cook, const CookPlan &plan, const OpProgram &program, std::span<const GraphFault> faults) {
    if (!cook.Publish) return;
    ResetFaults(r, cook, plan, program.Graph.Nodes);
    if (!program.Compiled->Program) KeepFaults(r, plan, program.Graph, program.Compiled->Program.error());
    for (const auto [node, fault] : faults) Keep(r, PathOf(plan, program.Graph.Nodes[node]), NodeError{fault});
}
// Prefer the node output over the input's document texture.
ImageValue ImageOf(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, const OpImage &image) {
    if (image.From == NoNode) return DocumentImage(r, image);
    const auto &value = values[plan.SocketFirst[image.From] + image.Socket];
    return value.Type == DataType::Image ? value.Image : NoImage;
}
std::vector<OpImageTexture> ImageTable(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, const OpGraph &graph) {
    return graph.Images | std::views::transform([&](const OpImage &image) { return ImageOf(r, plan, values, image).Texture; }) | std::ranges::to<std::vector>();
}

// Evaluate uniform outputs at one point unless constant and dot ops supply the value directly.
struct Single {
    uint32_t Node;
    uint16_t Socket;
    std::optional<PassedValue> Passed;
    OpProgram *Program;
    std::vector<uint32_t> Readers;
};
struct SingleWork {
    const CookPlan *Plan;
    std::vector<SocketValue> *Values;
    OpCook *Cook;
    std::vector<Single> Singles;
    std::vector<uint32_t> Mismatched{};
};
// Evaluate uniform outputs in one submission before reporting type mismatches.
// Skip a filter output that stores the filter's image for its readers.
void EvaluateSingles(state::Registry &r, std::span<SingleWork> work) {
    const auto &store = r.Resources.get<const GpuBuffers>().OpValues;
    for (auto &[plan, values, cook, singles, mismatched] : work) {
        for (const auto &[node, socket, passed, program, readers] : singles) {
            if (!passed) continue;
            ResetFaults(r, *cook, *plan, passed->Nodes);
            auto &value = (*values)[plan->SocketFirst[node] + socket];
            value = {};
            value.Type = *DataTypeOf(passed->Slot->Type);
            std::ranges::copy(store.Get({cook->Values.Offset + passed->Slot->Offset, mx::Words(passed->Slot->Type)}), value.Value.begin());
        }
    }
    const auto held = [](const CookPlan &plan, std::span<const SocketValue> values, const Single &single) { return values[plan.SocketFirst[single.Node] + single.Socket].Type == DataType::Image; };
    if (std::ranges::any_of(work, [](const SingleWork &cook) { return std::ranges::any_of(cook.Singles, &Single::Program); })) {
        auto &drivers = ops::GetDrivers(r);
        ops::LinkCompiled(drivers);
        mtl::ComputeChain chain{r.Resources.get<MeshStore>().BufferContext()};
        std::vector<std::vector<Range>> results;
        for (auto &[plan, values, cook, singles, mismatched] : work) {
            auto &ranges = results.emplace_back(singles.size());
            for (size_t i = 0; i < singles.size(); ++i) {
                if (!singles[i].Program || held(*plan, *values, singles[i])) continue;
                ApplyFaults(r, *cook, *plan, *singles[i].Program, {});
                if (const auto &compiled = *singles[i].Program->Compiled; compiled.Program) ranges[i] = ops::RecordPoint(chain, drivers, compiled, ValuesOf(*cook, *singles[i].Program), ImageTable(r, *plan, *values, singles[i].Program->Graph), cook->Pass.Frame, cook->Pass.Time);
            }
        }
        chain.Submit();
        for (size_t w = 0; w < work.size(); ++w) {
            auto &[plan, values, cook, singles, mismatched] = work[w];
            for (size_t i = 0; i < singles.size(); ++i) {
                if (!singles[i].Program || held(*plan, *values, singles[i])) continue;
                auto &value = (*values)[plan->SocketFirst[singles[i].Node] + singles[i].Socket];
                value = {};
                if (const auto &program = singles[i].Program->Compiled->Program) {
                    value.Type = *DataTypeOf(program->Outputs.front());
                    std::ranges::copy(chain.Scratch.Get(results[w][i]), value.Value.begin());
                }
            }
        }
    }
    for (auto &[plan, values, cook, singles, mismatched] : work) {
        ResetFaults(r, *cook, *plan, mismatched);
        if (cook->Publish) {
            for (const auto node : mismatched) Keep(r, PathOf(*plan, node), NodeError{NodeFault::Mismatch});
        }
    }
}
// Defer programs that read node images until the first consumer runs.
struct CookSingles {
    std::vector<Single> Start, Later;
    std::vector<uint32_t> Mismatched;
};
CookSingles SinglesOf(state::Registry &r, const CookPlan &plan, OpCook &cook) {
    std::vector<Single> singles;
    std::vector<uint32_t> mismatched;
    ForEachSingle(r, plan, cook.Layout, [&](uint32_t reader, uint32_t from, uint16_t socket, bool taken) {
        if (!taken) return mismatched.push_back(from);
        if (const auto held = std::ranges::find_if(singles, [&](const Single &single) { return single.Node == from && single.Socket == socket; }); held != singles.end()) return held->Readers.push_back(reader);
        auto passed = Passed(r, plan, cook.Layout, from);
        auto *program = passed ? nullptr : &ProgramOf(r, cook.Pass, cook.Shape, plan, cook.Layout, from, {ops::Domain::Point, {{from, socket}}}, cook.Unheld);
        singles.push_back({from, socket, std::move(passed), program, {reader}});
    });
    const auto reads_images = [](const Single &single) { return single.Program && std::ranges::any_of(single.Program->Graph.Images, [](const OpImage &image) { return image.From != NoNode; }); };
    const auto later = std::ranges::stable_partition(singles, std::not_fn(reads_images));
    std::vector<Single> reading{std::make_move_iterator(later.begin()), std::make_move_iterator(later.end())};
    singles.erase(later.begin(), later.end());
    return {std::move(singles), std::move(reading), std::move(mismatched)};
}
void TakeLater(const CookPlan &plan, std::vector<SocketValue> &values, OpCook &cook, std::vector<Single> &later, uint32_t node, std::vector<SingleWork> &work) {
    const auto read = std::ranges::stable_partition(later, [&](const Single &single) { return !std::ranges::contains(single.Readers, node); });
    if (read.empty()) return;
    work.push_back({&plan, &values, &cook, {std::make_move_iterator(read.begin()), std::make_move_iterator(read.end())}});
    later.erase(read.begin(), read.end());
}

// Repeated smoothing can call a program directly only if it reads no positions modified by earlier passes.
bool Calls(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, uint16_t socket, const OpProgram &program) {
    const auto kind = plan.Nodes[node].Kind;
    if (kind == KindOf<Bake>) return true;
    const auto &compiled = *program.Compiled->Program;
    const auto input = KindSockets(kind)[socket];
    if (ops::StorageOf(compiled.Outputs.front()) != StorageOf(DataType(std::countr_zero(input.Types)))) return false;
    return input.Selection || kind != KindOf<SmoothVertices> || !(compiled.Needs & OpNeedsPosition) || std::clamp(Parameters<SmoothVertices>(r, plan, values, node).Repeat, 1u, 1000u) == 1u;
}

struct OpJob {
    const OpProgram *Program;
    std::vector<OpAttributeRef> Attributes;
    std::vector<OpImageTexture> Images;
    std::vector<NamedAttributeRef> Outputs;
};
struct ConversionJob {
    uint32_t Source, Output;
    DomainReduction Reduction;
};
// Seed and Output share the same domain.
struct CurvatureJob {
    uint32_t Output;
    CurvatureKind Kind;
};
struct BoundaryJob {
    uint32_t Output;
};
struct AdjacentJob {
    uint32_t Seed, Output;
    bool More;
    uint32_t Steps;
};
// Linked, Edge Loop and Edge Ring require feedback between rounds.
struct ComponentsJob {
    uint32_t Seed, Output;
    FieldAdjacency Adjacency;
};
using FieldJob = std::variant<OpJob, ConversionJob, CurvatureJob, BoundaryJob, AdjacentJob, ComponentsJob>;
// Execute passes in dependency order and reuse temporaries by name across nodes of the same record.
struct FieldWork {
    std::vector<FieldJob> Jobs;
    std::vector<uint32_t> Temporaries, Reused;
    std::map<std::pair<uint32_t, ops::Domain>, uint32_t> Converted;
    std::map<std::string, uint32_t, std::less<>> Splits;
};
uint32_t TemporaryOf(MeshStore &meshes, uint32_t id, FieldWork &work, std::string_view name, AttributeDomain domain, AttributeType type, AttributeValue fallback = {}) {
    if (const auto held = meshes.FindAttribute(id, name); held != InvalidOffset) {
        work.Reused.push_back(held);
        return held;
    }
    const auto attribute = meshes.AddAttribute(id, domain, type, name, fallback).value();
    work.Temporaries.push_back(attribute);
    return attribute;
}
void Record(state::Registry &r, mtl::ComputeChain &chain, const OpCook &cook, uint32_t id, const FieldJob &job) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &pipelines = GetMeshPipelines(r);
    std::visit(
        overloaded{
            [&](const OpJob &elements) {
                const auto &program = *elements.Program;
                ops::RecordElements(chain, ops::GetDrivers(r), meshes, id, program.Domain, *program.Compiled, ValuesOf(cook, program), elements.Attributes, elements.Images, elements.Outputs, cook.Pass.Frame, cook.Pass.Time);
            },
            [&](const ConversionJob &conversion) { RecordDomainConversion(meshes, pipelines, chain, conversion.Source, conversion.Output, conversion.Reduction); },
            [&](const CurvatureJob &curvature) { RecordCurvature(meshes, pipelines, chain, curvature.Output, curvature.Kind); },
            [&](const BoundaryJob &boundary) { RecordBoundary(meshes, pipelines, chain, boundary.Output); },
            [&](const AdjacentJob &adjacent) { RecordAdjacent(meshes, pipelines, chain, adjacent.Seed, adjacent.Output, adjacent.More, adjacent.Steps); },
            [](const ComponentsJob &) { std::unreachable(); },
        },
        job
    );
}
// Resume after a components job only when all its rounds complete.
void RecordJobs(state::Registry &r, mtl::ComputeChain &chain, const OpCook &cook, uint32_t id, std::shared_ptr<const std::vector<FieldJob>> jobs, size_t first, std::function<void()> then) {
    for (auto i = first; i < jobs->size(); ++i) {
        if (const auto *components = std::get_if<ComponentsJob>(&(*jobs)[i])) {
            chain.Lane(id, [&] { RecordComponents(r.Resources.get<const MeshStore>(), GetMeshPipelines(r), chain, components->Seed, components->Output, components->Adjacency, [&r, &chain, &cook, id, jobs, i, then] { RecordJobs(r, chain, cook, id, jobs, i + 1u, then); }); });
            return;
        }
        chain.Lane(id, [&] { Record(r, chain, cook, id, (*jobs)[i]); });
    }
    then();
}

// Read directly on matching domains or through the vertex or face when `through` is set.
// Otherwise apply the type's default reduction into a temporary.
uint32_t ConvertedTo(MeshStore &meshes, uint32_t id, FieldWork &work, uint32_t attribute, ops::Domain domain, bool through) {
    const auto [held, type] = [&] {
        const auto &a = meshes.GetAttribute(attribute);
        return std::pair{ops::DomainOf(a.Domain), a.Type};
    }();
    const auto stored = ops::StoringDomain(domain);
    if (held == stored || (through && ops::Through(held, domain))) return attribute;
    if (const auto found = work.Converted.find({attribute, stored}); found != work.Converted.end()) return found->second;
    const auto converted = TemporaryOf(meshes, id, work, std::format("{}a{}.{}", TemporaryPrefix, attribute, uint32_t(stored)), ops::AttributeDomainOf(stored), type);
    work.Jobs.push_back(ConversionJob{attribute, converted, ops::DefaultReduction(type, held, stored)});
    work.Converted.emplace(std::pair{attribute, stored}, converted);
    return converted;
}

std::vector<uint32_t> EvaluateElements(MeshStore &meshes, uint32_t id, FieldWork &work, const OpProgram &program, std::span<const std::string> names, std::vector<OpAttributeRef> table, std::vector<OpImageTexture> images) {
    const auto domain = ops::AttributeDomainOf(program.Domain);
    OpJob job{&program, std::move(table), std::move(images)};
    std::vector<uint32_t> attributes;
    for (size_t o = 0; o < names.size(); ++o) {
        const auto attribute = TemporaryOf(meshes, id, work, names[o], domain, *ops::StorageOf(program.Compiled->Program->Outputs[o]));
        attributes.push_back(attribute);
        job.Outputs.push_back(meshes.AttributeRef(attribute));
    }
    if (BlocksOf(meshes, id, ElementDomainOf(domain)).Count) work.Jobs.push_back(std::move(job));
    return attributes;
}
std::optional<std::vector<OpAttributeRef>> ResolveReads(state::Registry &, const CookPlan &, std::span<const SocketValue>, uint32_t id, OpCook &, const OpProgram &, FieldWork &);
// Share a temporary by split shape and first value word across programs in one evaluation.
// Return none on failure.
std::optional<uint32_t> EvaluateSplit(state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t id, OpCook &cook, const OpProgram &program, const ops::Split &split, FieldWork &work) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto domain = split.Domain;
    auto [graph, base] = Rebased(split, program.Graph.Base);
    const auto shape = ops::ShapeOf(graph, domain);
    auto name = std::format("{}split.{}.{}", TemporaryPrefix, store::Hex(shape), base);
    if (const auto found = work.Splits.find(name); found != work.Splits.end()) return found->second;
    auto evaluated = cook.Pass.Splits.find({cook.Shape, name});
    if (evaluated == cook.Pass.Splits.end()) {
        OpGraph split_graph{.Nodes = split.Nodes | std::views::transform([&](uint32_t node) { return program.Graph.Nodes[node]; }) | std::ranges::to<std::vector>(), .Images = program.Graph.Images, .Base = base};
        const auto &compiled = ops::CompileShared(ops::GetDrivers(r), graph, domain);
        split_graph.Graph = std::move(graph);
        evaluated = cook.Pass.Splits.emplace(std::pair{cook.Shape, name}, OpProgram{domain, std::move(split_graph), &compiled}).first;
    }
    auto table = ResolveReads(r, plan, values, id, cook, evaluated->second, work);
    if (!table) return {};
    const auto attribute = EvaluateElements(meshes, id, work, evaluated->second, std::array{name}, std::move(*table), ImageTable(r, plan, values, evaluated->second.Graph)).front();
    work.Splits.emplace(std::move(name), attribute);
    return attribute;
}
// Return the attribute table after recording field conversions, source-domain splits and named attribute reads.
// Report compile faults and missing fields or properties.
// Use the default value for missing geompropvalue attributes.
std::optional<std::vector<OpAttributeRef>> ResolveReads(state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t id, OpCook &cook, const OpProgram &program, FieldWork &work) {
    ops::LinkCompiled(ops::GetDrivers(r));
    std::vector<GraphFault> faults;
    if (!program.Compiled->Program) {
        ApplyFaults(r, cook, plan, program, faults);
        return {};
    }
    auto &meshes = r.Resources.get<MeshStore>();
    const auto &lib = mx::Libraries();
    const auto &graph = program.Graph.Graph.Nodes;
    const auto &read_attributes = program.Compiled->Program->Attributes;
    const auto slot_of = [&](std::string_view name, mx::Type type) { return size_t(std::ranges::find_if(read_attributes, [&](const ops::Attribute &a) { return a.Name == name && a.Type == type; }) - read_attributes.begin()); };
    std::vector<uint32_t> attributes(read_attributes.size(), InvalidOffset);
    std::vector<bool> stored(read_attributes.size());
    bool evaluates = true;
    for (const auto &read : program.Graph.Reads) {
        const auto &reader = graph[read.Node];
        const auto name = *ReadName(lib, reader);
        const auto slot = slot_of(name, *reader.Output);
        stored[slot] = true;
        // Resolve hidden attributes by plan temporary name and type to share programs across plans of the same shape.
        const auto attribute = StoredFieldOf(meshes, plan, values, id, read.From, read.Socket);
        if (attribute == InvalidOffset || (!HiddenOutput(plan, read.From, read.Socket) && meshes.GetAttribute(attribute).NameView() != name) || meshes.GetAttribute(attribute).Type != ops::StorageOf(*reader.Output)) {
            faults.emplace_back(read.Node, NodeFault::Attribute);
            evaluates = false;
            continue;
        }
        attributes[slot] = ConvertedTo(meshes, id, work, attribute, program.Domain, true);
    }
    for (size_t slot = 0; slot < read_attributes.size(); ++slot) {
        if (stored[slot]) continue;
        const auto &[name, type, split, _] = read_attributes[slot];
        if (split) {
            const auto evaluated = EvaluateSplit(r, plan, values, id, cook, program, *split, work);
            if (evaluated) attributes[slot] = ConvertedTo(meshes, id, work, *evaluated, program.Domain, true);
            evaluates &= evaluated.has_value();
            continue;
        }
        const auto found = meshes.FindAttribute(id, name);
        if (found != InvalidOffset && meshes.GetAttribute(found).Type == ops::StorageOf(type)) {
            attributes[slot] = ConvertedTo(meshes, id, work, found, program.Domain, true);
            continue;
        }
        for (uint32_t n = 0; n < graph.size(); ++n) {
            const auto *declaration = std::get_if<uint32_t>(&graph[n].Op);
            if (declaration && ReadName(lib, graph[n]) == name && lib.Declarations[*declaration].Outputs.front().Type == type) faults.emplace_back(n, NodeFault::NotFound);
        }
    }
    ApplyFaults(r, cook, plan, program, faults);
    if (!evaluates) return {};
    return ops::AttributeTable(meshes, program.Domain, attributes);
}

struct OpCalled {
    uint16_t Socket;
    const OpProgram *Program;
    std::vector<OpAttributeRef> Attributes;
    std::vector<OpImageTexture> Images;
};
// Evaluate or convert each varying input on its domain.
// On failure, try the op's first input if it reads a stored field directly from a non-op node on the same domain.
void EvaluateFieldInputs(state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, uint32_t id, OpCook &cook, FieldWork &work, std::span<uint32_t> attributes, std::vector<OpCalled> &calls) {
    auto &meshes = r.Resources.get<MeshStore>();
    for (const auto &request : RequestsOf(r, plan, values, node, ops::ColorDomain(meshes, id))) {
        const auto *program = &ProgramOf(r, cook.Pass, cook.Shape, plan, cook.Layout, node, request, cook.Unheld);
        auto table = ResolveReads(r, plan, values, id, cook, *program, work);
        if (table && request.Called && Calls(r, plan, values, node, *request.Called, *program)) {
            calls.push_back({*request.Called, program, std::move(*table), ImageTable(r, plan, values, program->Graph)});
            continue;
        }
        const auto names = request.Outputs | std::views::transform([&](const auto &output) { return std::format("{}.{}", TemporaryName(output.first, output.second), uint32_t(request.Domain)); }) | std::ranges::to<std::vector>();
        const auto outputs = table ? std::optional{EvaluateElements(meshes, id, work, *program, names, std::move(*table), ImageTable(r, plan, values, program->Graph))} : std::nullopt;
        for (const auto [socket, output] : request.Inputs) {
            if (outputs) {
                attributes[socket] = (*outputs)[output];
                continue;
            }
            const auto from = request.Outputs[output].first;
            const auto &first = plan.Inputs[plan.InputFirst[from]];
            const bool field = InputsOf(plan, from) && first.FromNode != NoNode && !IsInlineOp(r, plan, first.FromNode) && NodeSockets(plan, first.FromNode)[first.FromSocket].Varies;
            const auto passed = field ? StoredFieldOf(meshes, plan, values, id, first.FromNode, first.FromSocket) : InvalidOffset;
            attributes[socket] = passed == InvalidOffset ? InvalidOffset : ConvertedTo(meshes, id, work, passed, program->Domain, false);
        }
    }
    const auto kind = plan.Nodes[node].Kind;
    const auto sockets = NodeSockets(plan, node);
    for (uint16_t socket = 0; socket < (MultiInput[kind] == NoSocket ? InputsOf(plan, node) : InputCount[kind]); ++socket) {
        const auto &link = plan.Inputs[plan.InputFirst[node] + socket];
        if (link.FromNode == NoNode || IsInlineOp(r, plan, link.FromNode) || !NodeSockets(plan, link.FromNode)[link.FromSocket].Varies || !sockets[socket].Varies) continue;
        const auto attribute = StoredFieldOf(meshes, plan, values, id, link.FromNode, link.FromSocket);
        if (attribute == InvalidOffset) continue;
        attributes[socket] = ConvertedTo(meshes, id, work, attribute, InputDomain(r, plan, values, node, socket), false);
    }
}
// Return none for unsupported reduction modes.
std::optional<DomainReduction> ReductionNamed(std::string_view mode, mx::Type type) {
    const bool boolean = type == mx::Type::Boolean;
    if (boolean && mode == "any") return DomainReduction::Any;
    if (boolean && mode == "all") return DomainReduction::All;
    if (!boolean && mode == "mean") return DomainReduction::Mean;
    if (!boolean && mode == "min") return DomainReduction::Min;
    if (!boolean && mode == "max") return DomainReduction::Max;
    return {};
}
// Return the linked output or stored constant, literal or default words for a compatible input.
std::optional<AttributeValue> SingleOf(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, const OpCook &cook, uint32_t node, uint16_t socket) {
    const auto &link = plan.Inputs[plan.InputFirst[node] + socket];
    if (link.FromNode != NoNode) {
        const auto &source = values[plan.SocketFirst[link.FromNode] + link.FromSocket];
        return Takes(plan, node, socket, source.Type) ? std::optional{source.Value} : std::nullopt;
    }
    const std::string_view name{NodeSockets(plan, node)[socket].Name};
    const auto slot = std::ranges::find_if(cook.Layout.Slots, [&](const OpLayout::Slot &s) { return s.Node == node && s.Input == name && s.Kind != OpSlotKind::Read; });
    AttributeValue words{};
    if (slot == cook.Layout.Slots.end()) {
        // Omitted inputs have no value slot. Use the resolved overload's default.
        const auto &decl = mx::Libraries().Declarations[*cook.Layout.Nodes[node].Declaration];
        const auto &port = decl.Inputs[mx::PortOf(decl, name)];
        const auto *value = std::get_if<std::vector<uint32_t>>(&port.Default);
        if (!value || value->size() != mx::Words(port.Type)) return {};
        std::ranges::copy(*value, words.begin());
    } else std::ranges::copy(r.Resources.get<const GpuBuffers>().OpValues.Get({cook.Values.Offset + slot->Offset, mx::Words(slot->Type)}), words.begin());
    return words;
}
// Write to a temporary on the output domain and broadcast scalar inputs over the input domain.
// Reject unsupported input types and modes.
void EvaluateStored(state::Registry &r, const CookPlan &plan, std::vector<SocketValue> &values, uint32_t node, uint32_t id, OpCook &cook, FieldWork &work, std::span<const uint32_t> attributes) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto path = PathOf(plan, node);
    const auto &op = Authored(r, plan.Nodes[node]).get<const Op>(plan.Nodes[node].Entity);
    const auto &definition = *DefinitionOf(op.Node);
    auto &output = values[plan.SocketFirst[node] + definition.Inputs].Attribute;
    output = InvalidOffset;
    const auto &resolved = cook.Layout.Nodes[node];
    const auto fail = [&](NodeFault fault) {
        if (cook.Publish) Keep(r, path, NodeError{fault});
    };
    if (!resolved.Declaration) {
        // Report only the upstream fault for a failed field input.
        if (!definition.Inputs || !IsInlineOp(r, plan, plan.Inputs[plan.InputFirst[node]].FromNode)) fail(NodeFault::Unresolved);
        return;
    }
    const auto declaration = *resolved.Declaration;
    const auto type = resolved.Outputs.front();
    const auto storage = *ops::StorageOf(type);
    const auto [input_domain, output_domain] = StoredDomainsOf(r, plan, values, node);
    const auto stored = [&](AttributeValue fallback = {}) { return TemporaryOf(meshes, id, work, TemporaryName(node, definition.Inputs), ops::AttributeDomainOf(output_domain), storage, fallback); };
    const auto link = definition.Inputs ? plan.Inputs[plan.InputFirst[node]] : PlanLink{};
    const auto &stored_op = *StoredOpOf(op.Node);
    if (stored_op.Job == StoredJob::Selection && link.FromNode == NoNode && !link.Constant) {
        const auto *literal = SelectionLiteral(r, plan, node, 0u);
        // Wait for mask derivation before reading on the host.
        mtl::ComputeChain chain{meshes.BufferContext()};
        const auto masks = UploadSelection(r, cook.Pass.Masks, id, literal && !literal->All ? literal : nullptr, chain);
        chain.Submit();
        output = stored({masks ? 0u : 1u});
        if (masks) WriteSelection(meshes, output, *masks);
        return;
    }
    // Broadcast scalar inputs except for Curvature and Boundary.
    const bool fielded = stored_op.Job != StoredJob::Curvature && stored_op.Job != StoredJob::Boundary;
    auto field = attributes[0];
    if (fielded && link.FromNode == NoNode) {
        const auto words = SingleOf(r, plan, values, cook, node, 0u);
        if (!words) return fail(NodeFault::Parameter);
        field = TemporaryOf(meshes, id, work, TemporaryName(node, 0u), ops::AttributeDomainOf(input_domain), storage, *words);
    }
    if (fielded && field == InvalidOffset) return;
    switch (stored_op.Job) {
        case StoredJob::Curvature:
            output = stored();
            work.Jobs.push_back(CurvatureJob{output, TextOf(op, "kind", declaration) == "gaussian" ? CurvatureKind::Gaussian : CurvatureKind::Mean});
            return;
        case StoredJob::Boundary:
            output = stored();
            work.Jobs.push_back(BoundaryJob{output});
            return;
        case StoredJob::Selection:
            output = field;
            return;
        case StoredJob::Convert: {
            const auto reduction = ReductionNamed(TextOf(op, "mode", declaration), type);
            if (!reduction) return fail(NodeFault::Parameter);
            output = stored();
            work.Jobs.push_back(ConversionJob{field, output, *reduction});
            return;
        }
        case StoredJob::Adjacent: {
            const auto steps = SingleOf(r, plan, values, cook, node, *InputSocket(definition, "steps"));
            if (!steps) return;
            output = stored();
            work.Jobs.push_back(AdjacentJob{field, output, TextOf(op, "mode", declaration) == "more", uint32_t(std::clamp(std::bit_cast<int32_t>((*steps)[0]), 1, 64))});
            return;
        }
        case StoredJob::Components:
            output = stored();
            work.Jobs.push_back(ComponentsJob{field, output, stored_op.Adjacency});
            return;
    }
}

struct Evaluation {
    std::vector<uint32_t> Temporaries;
    std::array<uint32_t, MaxInputs> Attributes{}; // Stored field by socket, or InvalidOffset
    NodeSelection Selection;
    std::optional<GeometryMasks> In; // Absent masks select every element
    bool Failed{}; // Missing Boolean attribute on a selectable domain
    std::array<std::optional<PositionProgram>, MaxInputs> Programs{}; // Per-vertex program by input socket
};

// Prepare stored-field dependencies before other varying inputs and return direct calls in `calls`.
void PrepareFields(state::Registry &r, const CookPlan &plan, std::vector<SocketValue> &values, uint32_t node, uint32_t id, OpCook &cook, FieldWork &work, std::span<uint32_t> attributes, std::vector<OpCalled> &calls) {
    auto upstream = Upstream(plan, node, [&](uint32_t n) { return plan.Nodes[n].Kind == KindOf<Op>; });
    upstream[node] = false;
    for (const auto n : plan.Order) {
        if (!upstream[n] || IsInlineOp(r, plan, n)) continue;
        std::array<uint32_t, MaxInputs> inputs;
        inputs.fill(InvalidOffset);
        EvaluateFieldInputs(r, plan, values, n, id, cook, work, inputs, calls);
        if (cook.Publish) Drop<NodeError>(r, PathOf(plan, n));
        EvaluateStored(r, plan, values, n, id, cook, work, inputs);
    }
    EvaluateFieldInputs(r, plan, values, node, id, cook, work, attributes, calls);
}

// Return the evaluation after recording varying inputs and masks in the record's lane.
// For multi-round dependencies, return none and pass the result to `later` after completion.
std::optional<Evaluation> EvaluateInputs(state::Registry &r, const CookPlan &plan, std::vector<SocketValue> &values, uint32_t node, uint32_t id, OpCook &cook, CookRound &round, Step &step, std::function<void(Evaluation)> later) {
    auto &meshes = r.Resources.get<MeshStore>();
    Evaluation evaluation;
    evaluation.Attributes.fill(InvalidOffset);
    FieldWork work;
    std::vector<OpCalled> calls;
    PrepareFields(r, plan, values, node, id, cook, work, evaluation.Attributes, calls);
    evaluation.Temporaries = std::move(work.Temporaries);
    const auto kind = plan.Nodes[node].Kind;
    // Copy the selection call because mask recording can outlive the calls.
    std::optional<OpCalled> masked;
    for (const auto &call : calls) {
        if (KindSockets(kind)[call.Socket].Selection) {
            masked = call;
            continue;
        }
        evaluation.Programs[call.Socket] = ops::PositionInput(ops::GetDrivers(r), meshes, id, *call.Program->Compiled, ValuesOf(cook, *call.Program), call.Attributes, call.Images, cook.Pass.Frame, cook.Pass.Time);
    }
    std::vector<std::pair<AttributeMaskJob, std::vector<uint32_t>>> scatters;
    uint32_t id_fault = 0;
    evaluation.Selection = ResolveSelection(r, plan, values, evaluation.Attributes, node);
    const auto &field = evaluation.Selection.Field;
    if (!field) {
        const auto *literal = evaluation.Selection.Literal;
        if (literal && literal->CacheDomain && literal->CacheDomain != graph::CacheDomainHash(meshes, id, literal->Domain)) evaluation.Failed = true;
        else {
            auto &input = literal && !literal->Published && !literal->PointIds.empty() ? ReadsOf(step) : ChainOf(round);
            evaluation.In = UploadSelection(r, cook.Pass.Masks, id, literal, input, &id_fault);
            if (id_fault == InvalidOffset) {
                evaluation.Failed = true;
                id_fault = 0;
            }
        }
    } else if (masked) {
        evaluation.In = ZeroedMasks(meshes, cook.Pass.Masks, id, [](uint32_t, std::span<SelectionBlock>) {});
    } else if (field->Constant) {
        if (!(field->Constant->Words[0] & 1u)) evaluation.In = ZeroedMasks(meshes, cook.Pass.Masks, id, [](uint32_t, std::span<SelectionBlock>) {});
    } else if (field->Attribute == InvalidOffset || meshes.GetAttribute(field->Attribute).Type != AttributeType::Bool || meshes.GetAttribute(field->Attribute).Domain == AttributeDomain::Corner) {
        evaluation.Failed = true;
    } else {
        const auto ref = meshes.AttributeRef(field->Attribute);
        evaluation.In = MasksOf(meshes, cook.Pass.Masks, id);
        for (uint32_t d = 0u; d < 3u; ++d) {
            const auto domain = SelectionDomains[d];
            const auto blocks = meshes.GetBlockList(id, domain).Blocks;
            if (blocks.empty()) continue;
            const auto membership = WithDomain(meshes.Arenas(), domain, [](const auto &elements) { return elements.Blocks.Buffer.Slot; });
            const bool scattered = SelectionElements[d] == evaluation.Selection.Domain;
            scatters.push_back({{.Attribute = scattered ? ref : NamedAttributeRef{}, .MembershipSlot = membership, .Masks = MaskBinding(evaluation.In->Get(SelectionElements[d])), .Words = uint32_t(blocks.size()) * MeshElementBlockWords}, {blocks.begin(), blocks.end()}});
        }
    }
    if (!id_fault && work.Jobs.empty() && scatters.empty() && !masked) return evaluation;
    {
        // Keep reused temporaries until submission.
        for (const auto attribute : work.Reused) {
            if (std::erase(round.Temporaries, attribute)) evaluation.Temporaries.push_back(attribute);
        }
        const auto reads_surface = [](const FieldJob &job) {
            const auto *elements = std::get_if<OpJob>(&job);
            return std::holds_alternative<CurvatureJob>(job) || (elements && (elements->Program->Compiled->Program->Needs & OpNeedsNormal));
        };
        if (std::ranges::any_of(work.Jobs, reads_surface) || (masked && (masked->Program->Compiled->Program->Needs & OpNeedsNormal))) {
            RefreshMoved(r, round, id);
            if (const auto listed = std::ranges::find(round.Drawn, id, &DrawnRecord::Record); listed != round.Drawn.end() && listed->NormalsStale) {
                ChainOf(round).Lane(id, [&] { EncodeDeriveRecordNormals(r, ChainOf(round), std::span{&id, 1u}); });
                listed->NormalsStale = false;
            }
        }
    }
    // Label propagation requires feedback between rounds on the step's chain.
    const bool rounds = std::ranges::any_of(work.Jobs, [](const FieldJob &job) { return std::holds_alternative<ComponentsJob>(job); });
    auto &chain = rounds ? ReadsOf(step) : ChainOf(round);
    const auto masks = [&r, &chain, &cook, id, scatters = std::move(scatters), masked, in = evaluation.In, domain = evaluation.Selection.Domain] {
        auto &meshes = r.Resources.get<MeshStore>();
        const auto &pipelines = GetMeshPipelines(r);
        chain.Lane(id, [&] {
            if (!scatters.empty()) {
                std::vector<AttributeMaskJob> jobs;
                std::vector<uint32_t> tiles;
                for (auto [job, blocks] : scatters) {
                    job.Blocks = chain.Upload(std::as_bytes(std::span{blocks}));
                    jobs.push_back(job);
                    tiles.push_back(TileCount(job.Words, JobTileThreads));
                }
                mtl::GatherPass(chain, pipelines[MeshPass::AttributeSelectionMasks], std::span{jobs}, tiles, JobTileThreads);
            }
            if (masked) {
                ops::RecordMasks(chain, ops::GetDrivers(r), meshes, id, masked->Program->Domain, *masked->Program->Compiled, ValuesOf(cook, *masked->Program), masked->Attributes, masked->Images, MaskBinding(in->Get(domain)), cook.Pass.Frame, cook.Pass.Time);
            }
            if (!scatters.empty() || masked) meshes.DeriveSelectionMasks(r, chain, id, *in, domain);
        });
    };
    auto jobs = std::make_shared<const std::vector<FieldJob>>(std::move(work.Jobs));
    if (!rounds && !id_fault) {
        RecordJobs(r, chain, cook, id, jobs, 0u, masks);
        return evaluation;
    }
    step.Waits = true;
    auto &reads = ReadsOf(step);
    auto finish = [&reads, id_fault, later = std::move(later), evaluation = std::make_shared<Evaluation>(std::move(evaluation))] {
        if (id_fault) evaluation->Failed |= reads.Scratch.Get({id_fault, 1})[0] != 0;
        later(std::move(*evaluation));
    };
    if (rounds) RecordJobs(r, chain, cook, id, jobs, 0u, [masks, finish] { masks(); finish(); });
    else {
        RecordJobs(r, chain, cook, id, jobs, 0u, masks);
        reads.AfterSubmit(std::move(finish));
    }
    return std::nullopt;
}

bool HoldsImage(const state::Registry &r, const CookPlan &plan, uint32_t node) { return plan.Nodes[node].Kind == KindOf<Bake> || IsFilterOp(r, plan, node); }
uint16_t ImageSocket(const state::Registry &r, const CookPlan &plan, uint32_t node) {
    const auto &record = plan.Nodes[node];
    return record.Kind == KindOf<Bake> ? InputCount[KindOf<Bake>] : DefinitionOf(Authored(r, record).get<const Op>(record.Entity).Node)->Inputs;
}
// Return the texture format and swizzles for zero-filled and opaque views.
struct BakeFormat {
    MTL::PixelFormat Format;
    MTL::TextureSwizzleChannels Sampled, Shown;
};
BakeFormat BakeFormatOf(uint32_t components) {
    using enum MTL::TextureSwizzle;
    if (components == 1u) return {MTL::PixelFormatR32Float, {TextureSwizzleRed, TextureSwizzleZero, TextureSwizzleZero, TextureSwizzleZero}, {TextureSwizzleRed, TextureSwizzleRed, TextureSwizzleRed, TextureSwizzleOne}};
    if (components == 2u) return {MTL::PixelFormatRG32Float, {TextureSwizzleRed, TextureSwizzleGreen, TextureSwizzleZero, TextureSwizzleZero}, {TextureSwizzleRed, TextureSwizzleGreen, TextureSwizzleZero, TextureSwizzleOne}};
    return {MTL::PixelFormatRGBA32Float, {TextureSwizzleRed, TextureSwizzleGreen, TextureSwizzleBlue, components == 3u ? TextureSwizzleZero : TextureSwizzleAlpha}, {TextureSwizzleRed, TextureSwizzleGreen, TextureSwizzleBlue, TextureSwizzleOne}};
}
ImageValue ValueOf(const OccurrenceImage &image) { return {ImageTextureOf(*image.Views->Sampled), image.Views->Texture.Extent.Width, image.Views->Texture.Extent.Height, image.Components}; }

// Cache published and display images at the cook frame until their inputs change.
// Release other images when evaluation ends.
struct ImageHolder {
    std::pair<state::Entity, NodePath> Key;
    bool Keeps, Reuses;
};
ImageHolder HolderOf(const state::Registry &r, const CookPlan &plan, uint32_t node, const OpCook &cook) {
    const bool current = cook.Pass.Frame == r.Resources.get<const CookTime>().Frame && cook.Pass.Records.empty();
    return {{cook.Mesh, NodePath{std::from_range, PathOf(plan, node)}}, current && cook.Keeps, current};
}
std::optional<ImageValue> HeldImage(state::Registry &r, const ImageHolder &holder) {
    if (!holder.Reuses) return {};
    const auto &images = CurrentImages(r).Images;
    const auto held = images.find(holder.Key);
    if (held == images.end() || !held->second.Views) return {};
    return ValueOf(held->second);
}
void HoldNone(state::Registry &r, const ImageHolder &holder) {
    if (holder.Keeps) CurrentImages(r).Images[holder.Key] = {};
}
// Record texels top to bottom into level zero before generating mipmaps.
// Submit before exceeding the combined scratch and texel budget.
// Align texels to 256 bytes and at least double the page size on overflow.
// Show the first component as gray with `gray`, for components that are not a color's.
ImageValue StoreImage(state::Registry &r, CookRound &round, const ImageHolder &holder, uint32_t width, uint32_t height, uint32_t components, std::vector<OccurrenceImage> &transient, auto &&record, bool gray = false) {
    if (holder.Keeps) ++r.Resources.get<CookCount>().Images;
    const auto words = uint64_t(width) * height * ops::TexelStride(components);
    const auto scratch = round.Pending ? round.Pending->Scratch.Buffer.UsedSize / sizeof(float) + round.Pending->GatheredWords() : 0u;
    if (round.Texels && round.Texels + scratch + words > ScratchWordBudget) SubmitRound(r, round);
    round.Texels += words;
    constexpr uint64_t PageAlignment{64u}, FirstPageWords{1u << 16u};
    const auto capacity = [](const mtl::Buffer &page) { return uint64_t(page.Contents().size()) / sizeof(float); };
    auto offset = round.TexelPages.empty() ? 0u : (round.TexelPages.back().UsedSize / sizeof(float) + PageAlignment - 1u) / PageAlignment * PageAlignment;
    if (round.TexelPages.empty() || offset + words > capacity(round.TexelPages.back())) {
        const auto page_words = std::max({words, FirstPageWords, round.TexelPages.empty() ? 0u : 2u * capacity(round.TexelPages.back())});
        round.TexelPages.emplace_back(round.Buffers, page_words * sizeof(float), mtl::BufferLifetime::Workspace);
        offset = 0u;
    }
    auto &page = round.TexelPages.back();
    // Include texels in the used size for clearing recycled pages.
    page.SetUsedSize((offset + words) * sizeof(float));
    const auto &ctx = r.Resources.get<mtl::LibraryCache>().Ctx;
    const auto format = BakeFormatOf(components);
    OccurrenceImage image{.Views = std::make_shared<ImageViews>(), .Components = components};
    auto &views = *image.Views;
    views.Texture = mtl::CreateTexture2D(ctx, format.Format, {width, height}, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite | MTL::TextureUsagePixelFormatView, mtl::MipLevelCount(width, height));
    const auto view = [&](MTL::TextureSwizzleChannels swizzle) {
        const auto levels = NS::Range::Make(0, views.Texture.MipLevels), layers = NS::Range::Make(0, 1);
        return mtl::Texture{ctx, NS::TransferPtr(views.Texture.Handle->newTextureView(format.Format, MTL::TextureType2D, levels, layers, swizzle)), views.Texture.Extent, views.Texture.MipLevels};
    };
    views.Sampled = view(format.Sampled);
    views.Shown = view(gray ? BakeFormatOf(1u).Shown : format.Shown);
    views.Levels = mtl::CreateMipChain(views.Texture);
    const auto row = width * ops::TexelStride(components) * uint32_t(sizeof(float));
    // Each image has an independent lane because texels, textures and scratch ranges are disjoint.
    auto &chain = ChainOf(round);
    chain.Lane([&] {
        record(chain, SlotOffset{page.Slot, uint32_t(offset)});
        chain.Encode([buffer = *page, views = image.Views, offset, row, width, height](mtl::ComputeEncoder encoder) {
            encoder->copyFromBuffer(buffer, uint64_t(offset) * sizeof(float), row, uint64_t(row) * height, MTL::Size{width, height, 1u}, *views->Texture, 0u, 0u, MTL::Origin{0u, 0u, 0u});
        });
        for (uint32_t mip = 1u; mip < views.Texture.MipLevels; ++mip) {
            chain.Encode([views = image.Views, &pipeline = GetPipelines(r).MipDownsample, mip](mtl::ComputeEncoder encoder) { mtl::RecordMipLevel(encoder, pipeline, views->Levels, mip); });
        }
    });
    const auto value = ValueOf(image);
    if (holder.Keeps) CurrentImages(r).Images[holder.Key] = std::move(image);
    else transient.push_back(std::move(image));
    return value;
}

// Bake over the UV layout for record `id` and report a missing layout or failed value program.
std::expected<ImageValue, NodeFault> BakeNode(state::Registry &r, const CookPlan &plan, std::vector<SocketValue> &values, uint32_t node, uint32_t id, OpCook &cook, CookRound &round, std::vector<OccurrenceImage> &transient) {
    const auto holder = HolderOf(r, plan, node, cook);
    if (const auto held = HeldImage(r, holder)) return *held;
    auto &meshes = r.Resources.get<MeshStore>();
    const auto p = Parameters<Bake>(r, plan, values, node);
    if (p.UvSet >= 4u || !meshes.Get(id).CornerUvs[p.UvSet].Count) {
        HoldNone(r, holder);
        return std::unexpected{p.UvSet >= 4u ? NodeFault::Parameter : NodeFault::Attribute};
    }
    RefreshMoved(r, round, id);
    FieldWork work;
    std::array<uint32_t, MaxInputs> attributes;
    attributes.fill(InvalidOffset);
    std::vector<OpCalled> calls;
    PrepareFields(r, plan, values, node, id, cook, work, attributes, calls);
    // Use the program, scalar or linked field in that order, defaulting to zero.
    const auto &link = plan.Inputs[plan.InputFirst[node] + 1u];
    const auto called = std::ranges::find(calls, uint16_t{1u}, &OpCalled::Socket);
    auto &drivers = ops::GetDrivers(r);
    const auto compile = [&](ops::Graph graph) -> const ops::Compiled * {
        const auto &compiled = ops::CompileShared(drivers, graph, ops::Domain::Texel);
        ops::LinkCompiled(drivers);
        return &compiled;
    };
    const auto constant = [&](mx::Type type, std::vector<uint32_t> words) { return compile({.Nodes = {{.Op = std::string{"dot"}, .Inputs = {{"in", ops::Literal{type, std::move(words)}}}}}, .Outputs = {{0u, 0u}}}); };
    const ops::Compiled *compiled{};
    SlotOffset program_values{};
    std::vector<OpAttributeRef> table;
    std::vector<OpImageTexture> images;
    if (called != calls.end()) {
        compiled = called->Program->Compiled;
        program_values = ValuesOf(cook, *called->Program);
        table = std::move(called->Attributes);
        images = std::move(called->Images);
    } else if (const auto single = OperandOf(plan, values, {}, node, 1u).Constant) {
        const auto type = ValueTypeOf(single->Type);
        compiled = constant(type, {single->Words.begin(), single->Words.begin() + mx::Words(type)});
    } else if (link.FromNode != NoNode && IsInlineOp(r, plan, link.FromNode)) {
    } else if (attributes[1] != InvalidOffset) {
        const auto &attribute = meshes.GetAttribute(attributes[1]);
        const auto type = ValueTypeOf(DataTypeOf(attribute.Type));
        compiled = compile({.Nodes = {{.Op = std::string{"geompropvalue"}, .Output = type, .Inputs = {{"geomprop", ops::Literal{mx::Type::String, std::string{attribute.NameView()}}}, {"default", ops::Literal{type, std::vector<uint32_t>(mx::Words(type))}}}}}, .Outputs = {{0u, 0u}}});
        table = ops::AttributeTable(meshes, ops::Domain::Texel, std::array{attributes[1]});
    } else if (link.FromNode == NoNode && !link.Constant) {
        compiled = constant(mx::Type::Float, {0u});
    }
    const auto image = [&] {
        if (!compiled || !compiled->Program) {
            HoldNone(r, holder);
            return NoImage;
        }
        for (const auto &job : work.Jobs) Record(r, ChainOf(round), cook, id, job);
        return StoreImage(r, round, holder, p.Width, p.Height, mx::Words(compiled->Program->Outputs.front()), transient, [&](mtl::ComputeChain &chain, SlotOffset output) {
            ops::RecordTexels(chain, drivers, meshes, id, *compiled, program_values, table, images, {p.UvSet, p.Width, p.Height, p.Margin}, output, cook.Pass.Frame, cook.Pass.Time);
        });
    }();
    round.Temporaries.append_range(work.Temporaries);
    return image;
}

// Blur over the unit UV square with kernel width `size` in texture coordinates.
// At zero size, return the input image or pass the field through without an image.
// Reject fields that read multiple UV sets.
std::expected<ImageValue, NodeFault> FilterNode(state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, OpCook &cook, CookRound &round, std::vector<OccurrenceImage> &transient) {
    const auto &op = Authored(r, plan.Nodes[node]).get<const Op>(plan.Nodes[node].Entity);
    const auto &definition = *DefinitionOf(op.Node);
    const auto &resolved = cook.Layout.Nodes[node];
    const auto holder = HolderOf(r, plan, node, cook);
    const auto none = [&] {
        HoldNone(r, holder);
        return NoImage;
    };
    const auto size_words = resolved.Declaration ? SingleOf(r, plan, values, cook, node, *InputSocket(definition, "size")) : std::nullopt;
    if (!size_words) return none();
    const auto size = std::bit_cast<float>((*size_words)[0]);
    // Limit kernel width even on the coarsest grid of one texel per UV unit.
    if (size > 32.f) {
        none();
        return std::unexpected{NodeFault::Parameter};
    }
    const bool gaussian = TextOf(op, "filtertype", *resolved.Declaration) == "gaussian";
    auto &drivers = ops::GetDrivers(r);
    // Target 32 texels per kernel width, capped per axis by the image extent or the field resolution limit.
    const auto texels = [&](uint32_t limit) { return uint32_t(std::clamp(std::ceil(32.f / size), 1.f, float(limit))); };
    const auto blur = [&](const ops::Compiled &compiled, SlotOffset program_values, std::vector<OpImageTexture> images, uint32_t width, uint32_t height) {
        // Extend the grid by half the kernel width to sample fields beyond the square and clamp images to edge texels.
        const ops::UvGrid grid{width, height, uint32_t(std::ceil(.5f * size * float(std::max(width, height)) + .5f))};
        const auto components = mx::Words(compiled.Program->Outputs.front());
        const auto stride = ops::TexelStride(components);
        return StoreImage(r, round, holder, width, height, components, transient, [&](mtl::ComputeChain &chain, SlotOffset output) {
            const SlotOffset evaluated{chain.Scratch.Buffer.Slot, TakeScratch(chain, uint64_t(ops::GridTexels(grid)) * stride).Offset};
            ops::RecordGrid(chain, drivers, compiled, program_values, images, grid, evaluated, cook.Pass.Frame, cook.Pass.Time);
            ops::RecordBlur(chain, drivers.Pipelines, grid, evaluated, stride, size, gaussian, output);
        });
    };
    const auto &link = plan.Inputs[plan.InputFirst[node]];
    if (resolved.Outputs.front() == mx::Type::Filename) {
        const auto *read = ImageInputOf(r, op, definition.Sockets.front().Name);
        const auto input = ImageOf(r, plan, values, {link.FromNode, link.FromSocket, read ? *read : ImageRead{}});
        if (!input.Texture.Texture || !(size > 0.f)) {
            HoldNone(r, holder);
            return input;
        }
        if (const auto held = HeldImage(r, holder)) return *held;
        const auto type = input.Components == 1u ? mx::Type::Float : input.Components == 2u ? mx::Type::Vector2 :
            input.Components == 3u                                                          ? mx::Type::Color3 :
                                                                                              mx::Type::Color4;
        const auto &compiled = ops::CompileShared(drivers, {.Nodes = {ImageLookup(type, 0u)}, .Outputs = {{0u, 0u}}}, ops::Domain::Uv);
        ops::LinkCompiled(drivers);
        return blur(compiled, {}, {input.Texture}, texels(input.Width), texels(input.Height));
    }
    if (!NodeSockets(plan, node)[definition.Inputs].Varies || !(size > 0.f)) return none();
    if (const auto held = HeldImage(r, holder)) return *held;
    // Stored fields depend on the mesh and the grid supports only one UV set.
    const auto requests = RequestsOf(r, plan, values, node, ops::Domain::Corner);
    if (requests.empty() || !ReadsOneCoordinateSet(r, plan, cook.Layout, node, cook.Unheld)) {
        none();
        return std::unexpected{NodeFault::Coordinates};
    }
    const auto &program = ProgramOf(r, cook.Pass, cook.Shape, plan, cook.Layout, node, requests.front(), cook.Unheld);
    ops::LinkCompiled(drivers);
    const auto &compiled = *program.Compiled;
    if (!compiled.Program) {
        none();
        const auto lacks = [](const ops::NodeFault &fault) { return fault.Fault == ops::Fault::Unavailable || fault.Fault == ops::Fault::Ambiguous; };
        if (std::ranges::any_of(compiled.Program.error(), lacks)) return std::unexpected{NodeFault::Coordinates};
        return NoImage;
    }
    return blur(compiled, ValuesOf(cook, program), ImageTable(r, plan, values, program.Graph), texels(1024u), texels(1024u));
}

// Publish the marked node's selection or the source of a marked subgraph's first linked output.
bool Publishes(const state::Registry &r, const CookPlan &plan, uint32_t node) {
    const auto &record = plan.Nodes[node];
    if (Authored(r, record).all_of<PublishSelection>(record.Entity)) return true;
    if (record.Parent == NoNode) return false;
    const auto &use = plan.Nodes[record.Parent];
    const auto &at = Authored(r, use);
    if (!at.all_of<PublishSelection>(use.Entity)) return false;
    for (const auto &port : InterfaceOf(at, use.Entity)->Ports) {
        if (port.Direction == SocketDirection::Out && port.Source().FromNode != state::Null) return port.Source().FromNode == record.Entity;
    }
    return false;
}

// Cache display images without publishing geometry.
enum class RunMode { Publish,
                     RebuildSurface,
                     Transient,
                     Handle,
                     Display };

// Check editor selection dependencies on this node and upstream stored-field ops.
bool ReadsEditorSelection(const state::Registry &r, const CookPlan &plan, uint32_t node) {
    const auto published = [&](uint32_t n, uint16_t socket) {
        const auto *literal = SelectionLiteral(r, plan, n, socket);
        return literal && literal->Published;
    };
    const auto sockets = KindSockets(plan.Nodes[node].Kind);
    const auto socket = uint16_t(std::ranges::find(sockets, true, &Socket::Selection) - sockets.begin());
    if (socket < sockets.size() && published(node, socket)) return true;
    const auto upstream = Upstream(plan, node, [&](uint32_t n) { return plan.Nodes[n].Kind == KindOf<Op>; });
    for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
        if (upstream[n] && n != node && IsStoredOp(r, plan, n) && Authored(r, plan.Nodes[n]).get<const Op>(plan.Nodes[n].Entity).Node == "selection" && published(n, 0u)) return true;
    }
    return false;
}

Outcome RunKind(state::Registry &r, state::Entity mesh, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, uint32_t id, Evaluation &evaluation, const Masks &masks, RunMode mode, const std::optional<PathNodeRun> &path_run) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto kind = plan.Nodes[node].Kind;
    const auto path = PathOf(plan, node);
    const auto linked = LinkedParameters(plan, values, evaluation.Attributes, node, evaluation.Programs);
    if (mode == RunMode::Handle) return id;
    if (!path_run || path_run->Reuse != TopologyReuse::Restored) PublishInput(r, id, masks);
    Outcome edited = id;
    VisitKind(kind, [&]<typename K> {
        auto p = Parameters<K>(r, plan, values, node);
        if constexpr (requires { PointJob(p); }) {
            if (meshes.Get(id).PointData.Count) {
                auto &step = masks.Step;
                step.Waits = true;
                auto &task = step.Points.Tasks.emplace_back(id, masks.In, masks.Publish, masks.Planned);
                auto &job = step.Points.Jobs.emplace_back(PointJob(p));
                if constexpr (std::same_as<K, PointsToCurves>) {
                    task.Cyclic = p.Cyclic;
                    const auto field = [&](uint32_t socket) {
                        auto attr = OperandOf(plan, values, evaluation.Attributes, node, socket).Attribute;
                        return attr == InvalidOffset ? NamedAttributeRef{} : meshes.AttributeRef(attr);
                    };
                    job.Group = field(1);
                    job.Weight = field(2);
                }
                if (const auto &copies = masks.Outputs[0]) task.Copies = copies->Name;
                // Release linked fields after dispatch and before Take retires the source.
                step.Points.Inputs.append_range(std::exchange(evaluation.Temporaries, {}));
                return;
            }
            if constexpr (!std::same_as<K, action::mesh::Delete> && !std::same_as<K, action::mesh::Duplicate>) {
                edited = std::unexpected(NodeFault::Unavailable);
                return;
            }
        }
        if constexpr (std::same_as<K, Extrude> || PlacesTopology<K> || std::same_as<K, SubdivisionSurface> || std::same_as<K, Bisect> || std::same_as<K, Knife> || requires { PlanTopology(r, p, id, TopologyInput{}); }) {
            if (meshes.Get(id).PointData.Count) {
                edited = std::unexpected(NodeFault::NeedsMesh);
                return;
            }
        }
        if constexpr (std::same_as<K, Extrude>) {
            const auto &input = plan.Inputs[plan.InputFirst[node] + ParameterSocket<&Extrude::Offset>];
            if (input.FromNode != NoNode || input.Constant) p.AlongNormals = false;
            edited = Stepped(p) ? RunExtrudeSteps(r, p, id, masks, linked) : RunExtrude(r, path, p, id, masks, evaluation.Selection, linked, evaluation.Temporaries, path_run);
        } else if constexpr (PlacesTopology<K>) {
            edited = path_run ? RunPlacing(r, path, p, id, masks, evaluation.Selection, linked, *path_run) : RunElement(r, p, id, masks, linked);
        } else if constexpr (std::same_as<K, SubdivisionSurface>) {
            ApplyCacheRules(r, plan, node, p);
            // A cage-only export may end on an earlier subdivision node with its own level.
            if (node == plan.ResultNode && (mode == RunMode::Transient || mode == RunMode::RebuildSurface) && &plan == r.try_get<const CookPlan>(mesh)) {
                if (const auto *surface = TryRecordOf(r, SurfaceMesh(r, mesh))) p.Levels = surface->SubdivisionLevel;
                p.RenderLevels = SubdivisionSurface::Auto;
            }
            edited = Run(r, p, id, masks, node == plan.ResultNode && (mode == RunMode::Publish || mode == RunMode::RebuildSurface) ? mesh : state::Null);
        } else if constexpr (std::same_as<K, StoreNamedAttribute>) {
            // Remove renamed attributes from the step's temporaries after evaluation.
            edited = PlanAfterRound(masks, id, [&meshes, p, id, value = OperandOf(plan, values, evaluation.Attributes, node, 1u), &temporaries = masks.Step.Temporaries] { return Store(meshes, NameOf(p.Name), p.Domain, id, value, temporaries); });
        } else if constexpr (std::same_as<K, Capture>) {
            // Use the same storage as Store Named Attribute for linked Capture outputs.
            if (const auto output = FieldOutput(kind); Linked(plan, node, output)) edited = PlanAfterRound(masks, id, [&meshes, p, id, name = OutputName(path, output), value = OperandOf(plan, values, evaluation.Attributes, node, 1u), &temporaries = masks.Step.Temporaries] { return Store(meshes, name, p.Domain, id, value, temporaries); });
        } else if constexpr (std::same_as<K, Skin>) {
            edited = RunSkin(r, HeldResultFile(r, HolderOf(plan, node)), p.Frame, id, masks);
        } else if constexpr (std::same_as<K, Paint>) {
            // Mesh colors multiply the material's, so remove them from the mesh being painted.
            edited = PlanAfterRound(masks, id, [&meshes, id] -> Outcome {
                meshes.ReleaseCornerColors(id);
                return id;
            });
        } else if constexpr (std::same_as<K, Parts>) {
            edited = RunParts(r, HeldResultFile(r, HolderOf(plan, node)), p.Count, id, masks);
        } else if constexpr (std::same_as<K, StoreSelection>) {
            edited = PlanAfterRound(masks, id, [&meshes, p, id, masks] { return Store(meshes, p, id, masks); });
        } else if constexpr (std::same_as<K, LevelSet>) {
            edited = Run(r, p, id, OperandOf(plan, values, evaluation.Attributes, node, 0u).Attribute, masks);
        } else if constexpr (std::same_as<K, SetPosition>) {
            auto position = OperandOf(plan, values, evaluation.Attributes, node, 1u);
            if (position.Attribute == InvalidOffset && position.Constant) {
                position.Attribute = meshes.AddAttribute(id, AttributeDomain::Vertex, StorageOf(position.Constant->Type), TemporaryName(node, 1u), position.Constant->Words).value();
                evaluation.Temporaries.push_back(position.Attribute);
            }
            edited = Run(r, p, id, position.Attribute, evaluation.Programs[1u], masks);
        } else if constexpr (requires(const K &p, const Masks &m) { Run(r, p, id, m, linked); }) {
            edited = Run(r, p, id, masks, linked);
        } else if constexpr (requires(const K &p, const Masks &m) { Run(r, p, id, m); }) {
            edited = Run(r, p, id, masks);
        } else if constexpr (requires(const K &p) { std::optional<MeshTopologyTask>{PlanTopology(r, p, id, TopologyInput{})}; }) {
            if constexpr (ElementSockets<K>.empty()) edited = Execute(r, id, masks, [&r, p, id, masks] { return std::optional<MeshTopologyTask>{PlanTopology(r, p, id, InputOf(masks))}; });
            else edited = RunElement(r, p, id, masks, linked);
        }
    });
    return edited;
}

// Return the domain of created set `i` given selection domain `selected`.
AttributeDomain OutputDomain(const Extrude &p, uint32_t i, Element) {
    if (p.Mode == ExtrudeMode::Vertices) return i == 0u ? AttributeDomain::Vertex : AttributeDomain::Edge;
    return p.Mode == ExtrudeMode::Edges && i == 0u ? AttributeDomain::Edge : AttributeDomain::Face;
}
template<typename K>
concept CreatesFaces = std::same_as<K, Inset> || std::same_as<K, Solidify> || std::same_as<K, Fill> || std::same_as<K, GridFill> || std::same_as<K, BridgeEdgeLoops> || std::same_as<K, ConvexHull>;
template<typename K>
concept CutsEdges = std::same_as<K, Subdivide> || std::same_as<K, Bisect> || std::same_as<K, Knife> || std::same_as<K, ConnectVertices>;
AttributeDomain OutputDomain(const CreatesFaces auto &, uint32_t, Element) { return AttributeDomain::Face; }
AttributeDomain OutputDomain(const CutsEdges auto &, uint32_t, Element) { return AttributeDomain::Edge; }
AttributeDomain OutputDomain(const Bevel &, uint32_t i, Element) { return i < 2u ? AttributeDomain::Face : AttributeDomain::Edge; }
AttributeDomain OutputDomain(const Boolean &, uint32_t i, Element) { return i == 0u ? AttributeDomain::Edge : AttributeDomain::Face; }
AttributeDomain OutputDomain(const Poke &, uint32_t, Element) { return AttributeDomain::Vertex; }
AttributeDomain OutputDomain(const Duplicate &, uint32_t, Element selected) { return AttributeDomainOf(selected); }
TopologyOutputs OutputsOf(const state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, Element selected) {
    TopologyOutputs outputs{};
    const auto kind = plan.Nodes[node].Kind;
    VisitKind(kind, [&]<typename K> {
        if constexpr (requires(const K &p) { OutputDomain(p, 0u, selected); }) {
            const auto p = Parameters<K>(r, plan, values, node);
            for (uint32_t i = 0u; FieldOutput(kind, i) < SocketCount[kind]; ++i) {
                if (const auto socket = FieldOutput(kind, i); Linked(plan, node, socket)) outputs[i] = TopologyOutput{OutputName(PathOf(plan, node), socket), OutputDomain(p, i, selected)};
            }
        }
    });
    return outputs;
}

bool HandleActive(const state::Registry &r, state::Entity mesh, std::span<const state::Entity> path) {
    const auto *active = r.try_get<const OperationHandle>(state::Document);
    const auto *object = active ? r.try_get<const ObjectGeometry>(active->Object) : nullptr;
    return object && object->Entity == mesh && path.back() == active->Node && std::ranges::equal(path.first(path.size() - 1u), active->Path);
}
// Pass the outcome to `take` after the step completes.
// Start after recording inputs, or after completing them for multi-round dependencies.
// Keep temporaries alive through deferred plans.
void RunNode(state::Registry &r, const CookPlan &plan, std::vector<SocketValue> &values, uint32_t node, uint32_t id, OpCook &cook, RunMode mode, CookRound &round, Step &step, std::function<void(const Outcome &)> take = {}, std::optional<PathNodeRun> path_run = {}) {
    if (mode == RunMode::Publish) ++r.Resources.get<CookCount>().Nodes;
    auto &added = step.Nodes.emplace_back(StepNode{.Take = std::move(take)});
    auto *planned = &added.Planned;
    const auto run = [&r, &plan, &values, node, id, &cook, mode, &round, &step, planned, path_run](Evaluation evaluation) -> Outcome {
        if (evaluation.Failed) {
            step.Temporaries.append_range(evaluation.Temporaries);
            return std::unexpected(NodeFault::Attribute);
        }
        const Masks masks{.In = evaluation.In, .Domain = evaluation.Selection.Domain, .Publish = Publishes(r, plan, node), .Drawn = path_run ? path_run->Drawn : nullptr, .Round = round, .Step = step, .Topology = step.First, .Planned = planned, .Outputs = OutputsOf(r, plan, values, node, evaluation.Selection.Domain)};
        // Capture the input selection before the edit if the handle evaluation or active occurrence needs it.
        const auto kind = plan.Nodes[node].Kind;
        const auto path = PathOf(plan, node);
        const bool keeps_handle = std::ranges::any_of(HandleSpecs, [&](const auto &spec) { return spec.Kind == kind; }) && (mode == RunMode::Handle || (mode != RunMode::Transient && HandleActive(r, cook.Mesh, path))) && !CookedOf<NodeHandle>(r, path);
        if (!keeps_handle) {
            const auto edited = RunKind(r, cook.Mesh, plan, values, node, id, evaluation, masks, mode, path_run);
            step.Temporaries.append_range(evaluation.Temporaries);
            return edited;
        }
        AfterRound(masks, [&r, &cook, &plan, &values, node, id, mode, path_run, masks, path, evaluation = std::move(evaluation)] mutable {
            KeepHandle(r, path, id, masks);
            const auto edited = RunKind(r, cook.Mesh, plan, values, node, id, evaluation, masks, mode, path_run);
            masks.Step.Temporaries.append_range(evaluation.Temporaries);
            if (masks.Planned) *masks.Planned = edited;
        });
        return id;
    };
    auto evaluation = EvaluateInputs(r, plan, values, node, id, cook, round, step, [run, planned](Evaluation evaluation) {
        const auto edited = run(std::move(evaluation));
        if (planned) *planned = edited;
    });
    added.Ran = evaluation ? run(std::move(*evaluation)) : Outcome{id};
}

bool Writes(const TexcoordWriters *writers, std::span<const state::Entity> path) {
    return writers && (writers->All || std::ranges::binary_search(writers->Occurrences, NodePath{path.begin(), path.end()}));
}
// Include material reads of UV set 0 and reads by other graphs.
// Keep (mesh, reader) pairs sorted.
bool TexcoordsRead(const state::Registry &r, state::Entity mesh, std::span<const std::pair<state::Entity, state::Entity>> readers) {
    if (std::ranges::binary_search(readers, mesh, {}, &std::pair<state::Entity, state::Entity>::first)) return true;
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto *owned = r.try_get<const GraphOwnedMesh>(mesh);
    for (const auto drawing : {mesh, owned && r.valid(owned->MeshEntity) ? owned->MeshEntity : state::Null}) {
        const auto id = drawing == state::Null ? std::nullopt : DrawnStoreId(r, drawing);
        if (!id) continue;
        for (const auto material : meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(*id).PrimitiveMaterials)) {
            if (MaterialAttributes(r, material, 0u, false) & MeshAttributeBit_TexCoord0) return true;
        }
    }
    return false;
}
std::optional<MeshSource> GeneratedSourceOf(const state::Registry &r, state::Entity mesh, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, std::optional<double> seconds = {}) {
    std::optional<MeshSource> source;
    VisitKind(plan.Nodes[node].Kind, [&]<typename K> {
        if constexpr (Generator<K>) source = primitive::CreateMesh(Parameters<K>(r, plan, values, node, seconds), Writes(r.try_get<const TexcoordWriters>(mesh), PathOf(plan, node)));
    });
    return source;
}
void WriteGeneratedOutputs(state::Registry &r, const CookPlan &plan, std::span<const SocketValue> values, uint32_t node, uint32_t id, std::optional<double> seconds = {}) {
    const auto kind = plan.Nodes[node].Kind;
    if (kind != KindOf<primitive::Cylinder>) return;
    auto &meshes = r.Resources.get<MeshStore>();
    const auto parts = primitive::CylinderParts(Parameters<primitive::Cylinder>(r, plan, values, node, seconds));
    for (uint16_t i = 0u; i < parts.size(); ++i) {
        const auto socket = FieldOutput(kind, i);
        if (!Linked(plan, node, socket)) continue;
        const auto [domain, first, count] = parts[i];
        const auto attribute = meshes.AddAttribute(id, AttributeDomainOf(domain), AttributeType::Bool, OutputName(PathOf(plan, node), socket), {0u}).value();
        const auto marked = std::make_unique<bool[]>(count);
        std::fill_n(marked.get(), count, true);
        meshes.SetAttribute<bool>(attribute, first, std::span<const bool>{marked.get(), count});
    }
}
std::vector<uint32_t> CreateUnshaded(state::Registry &r, CookRound &round, std::vector<MeshSource> sources) {
    if (sources.empty()) return {};
    round.Unshaded = true;
    auto created = CreateMeshes(r, sources);
    if (std::ranges::any_of(created, [](const auto &m) { return !m.AuthoredCornerNormals.empty() || !m.HeldCornerNormals.empty(); })) {
        SubmitRound(r, round);
        auto &store = r.Resources.get<MeshStore>();
        for (const auto &m : created) ApplyCornerNormals(store, Mesh{store, m.StoreId}, m.AuthoredCornerNormals, m.HeldCornerNormals);
    }
    return created | std::views::transform(&CreatedMesh::StoreId) | std::ranges::to<std::vector>();
}

// Convert operand coordinates to Space using published physics poses.
// Compose from an invertible common ancestor and no intervening bodies to preserve bit identity when it moves.
// Null operands use Space coordinates and deleted objects use identity.
mat4 ToFirst(const state::Registry &r, state::Entity space, state::Entity operand) {
    if (operand == state::Null) return I4;
    const auto owned = r.view<const BodyPoseCache>() | std::ranges::to<std::vector>();
    const auto lineage = [&](state::Entity e) {
        std::vector<state::Entity> entities;
        for (e = r.valid(e) ? e : state::Null; e != state::Null; e = TransformParent(r, e)) entities.push_back(e);
        return entities;
    };
    const auto spaces = lineage(space), operands = lineage(operand);
    const auto frame = [&] {
        const auto common = std::ranges::find_if(operands, [&](state::Entity e) { return std::ranges::contains(spaces, e); });
        if (common == operands.end()) return state::Null;
        const auto bodies_below = [&](const std::vector<state::Entity> &entities) {
            return std::ranges::any_of(entities | std::views::take_while([&](state::Entity e) { return e != *common; }), [&](state::Entity e) { return ContainsInIndexOrder(owned, e); });
        };
        return !bodies_below(spaces) && !bodies_below(operands) && Invertible(ComposeTransform(r, *common, state::Null, owned)) ? *common : state::Null;
    }();
    const auto placed = [&](const std::vector<state::Entity> &entities) { return entities.empty() ? I4 : ToMatrix(ComposeTransform(r, entities.front(), frame, owned)); };
    return Inverse(placed(spaces)) * placed(operands);
}

struct Instancing {
    uint32_t Points, Instance;
};
// Batch all instances in point order using each point's transform and return no record for empty point sets.
std::vector<std::optional<uint32_t>> Realize(state::Registry &r, std::span<const Instancing> instancings) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto &pipelines = GetMeshPipelines(r);
    const auto &vertices = meshes.Arenas().Vertices;
    mtl::ComputeChain chain{meshes.BufferContext()};
    std::vector<std::vector<ConcatPart>> parts;
    std::vector<InstanceTransformsJob> jobs;
    std::vector<uint32_t> tiles;
    for (const auto &[points, instance] : instancings) {
        const auto count = vertices.Count(meshes.Get(points).Vertices);
        if (!count) continue;
        const auto blocks = meshes.GetBlockList(points, MeshStore::ElementDomain::Vertex);
        auto &job = jobs.emplace_back(InstanceTransformsJob{
            .Blocks = blocks.Gpu,
            .Transforms = {chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(uint32_t(count * sizeof(Transform) / sizeof(uint32_t))).Offset},
            .BlockCount = uint32_t(blocks.Blocks.size()),
            .VertexSlot = meshes.Slots().Vertices,
            .MembershipSlot = vertices.Blocks.Buffer.Slot,
            .Rotations = meshes.AttributeRef(meshes.FindAttribute(points, InstanceRotation)),
            .Scales = meshes.AttributeRef(meshes.FindAttribute(points, InstanceScale)),
        });
        // Live ranks already address point attributes unless the input has holes.
        if (count != vertices.LiveBound(meshes.Get(points).Vertices)) job.Handles = {chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(count).Offset};
        tiles.push_back(job.BlockCount);
        parts.push_back({{.StoreId = instance, .Copies = count, .Transforms = job.Transforms}});
    }
    mtl::GatherPass(chain, pipelines[MeshPass::InstanceTransforms], std::span{jobs}, tiles, MeshElementBlockSize);
    auto placed = meshes.Concatenate(r, chain, parts);
    std::vector<InstanceAttributeJob> attributes;
    std::vector<std::optional<uint32_t>> realized(instancings.size());
    for (uint32_t i = 0u, k = 0u; i < instancings.size(); ++i) {
        const auto [points, instance] = instancings[i];
        const auto count = vertices.Count(meshes.Get(points).Vertices);
        if (!count) continue;
        const auto handles = jobs[k].Handles;
        const auto id = placed[k++];
        if (id == InvalidOffset) continue;
        realized[i] = id;
        const auto bound = vertices.LiveBound(meshes.Get(instance).Vertices);
        meshes.ForEachNamedAttribute(points, [&](uint32_t index, const NamedAttribute &a) {
            if (!a.PublicVertex() || meshes.FindAttribute(instance, a.NameView()) != InvalidOffset) return;
            const auto type = a.Type;
            const auto destination = meshes.AddAttribute(id, a.Domain, type, a.NameView(), a.Default);
            attributes.push_back({handles, meshes.AttributeRef(index), meshes.AttributeRef(*destination), bound, count * bound, type});
        });
    }
    if (!attributes.empty()) mtl::GatherPass(chain, pipelines[MeshPass::InstanceAttribute], std::span{attributes}, &InstanceAttributeJob::Count);
    std::erase_if(placed, [&](auto id) { return id == InvalidOffset || meshes.Get(id).PointData.Count; });
    if (!placed.empty()) {
        std::vector<MeshRetessellation> tessellations;
        for (const auto id : placed) tessellations.push_back({.StoreId = id, .ChangedVertices = {.Count = vertices.HandleBound(meshes.Get(id).Vertices)}});
        (void)EncodeRetessellation(r, chain, tessellations);
        EncodeDeriveRecordNormals(r, chain, placed);
    }
    chain.Submit();
    return realized;
}

// Publish scene or geometry placements and trim selection indices to the new count.
// Selection changes here occur outside Apply because cooking can remove placements.
void PublishPlacements(state::Registry &r, state::Entity mesh_entity, state::Entity instanced, std::vector<Transform> transforms, state::Entity subgraph = state::Null, std::vector<int64_t> ids = {}) {
    const auto *current = r.try_get<const GraphPlacements>(mesh_entity);
    const auto count = uint32_t(transforms.size());
    if (!count) {
        if (current) r.remove<GraphPlacements>(mesh_entity);
    } else if (GraphPlacements placements{subgraph, subgraph == state::Null ? instanced : state::Null, std::move(transforms), ids.size() == count ? std::move(ids) : std::vector<int64_t>{}}; !current || *current != placements) {
        r.emplace_or_replace<GraphPlacements>(mesh_entity, std::move(placements));
    }
    std::vector<state::Entity> pruned;
    for (const auto [object, selection] : r.view<const PlacementSelection>().each()) {
        const auto *geometry = r.try_get<const ObjectGeometry>(object);
        if (geometry && geometry->Entity == mesh_entity && ((!selection.Placements.empty() && *selection.Placements.rbegin() >= count) || (selection.Active != InvalidOffset && selection.Active >= count))) pruned.push_back(object);
    }
    for (const auto object : pruned) {
        auto selection = r.get<const PlacementSelection>(object);
        selection.Placements.erase(selection.Placements.lower_bound(count), selection.Placements.end());
        if (selection.Active != InvalidOffset && selection.Active >= count) selection.Active = InvalidOffset;
        if (selection.Placements.empty() && selection.Active == InvalidOffset) r.remove<PlacementSelection>(object);
        else r.replace<PlacementSelection>(object, std::move(selection));
    }
}

state::Entity OwnMesh(state::Registry &r, state::Entity mesh_entity, uint32_t record) {
    const auto *owned = r.try_get<const GraphOwnedMesh>(mesh_entity);
    if (record == InvalidOffset) {
        r.remove<GraphOwnedMesh>(mesh_entity);
        return state::Null;
    }
    // Manual deletion of published instances can also delete their mesh.
    const bool kept = owned && r.valid(owned->MeshEntity);
    const auto e = kept ? owned->MeshEntity : r.create();
    if (!kept) {
        r.emplace<MeshHandle>(e, record);
        r.emplace_or_replace<GraphOwnedMesh>(mesh_entity, e);
    } else if (const auto held = r.get<const MeshHandle>(e).StoreId; held != record) {
        r.Resources.get<MeshStore>().Release(held);
        r.replace<MeshHandle>(e, record);
    }
    RefreshMeshBinding(r, record);
    r.emplace_or_replace<MeshGeometryDirty>(e);
    return e;
}

// Use an identity placement for the shaded surface. The graph's own mesh stays the pickable cage.
bool PublishPreview(state::Registry &r, state::Entity mesh) {
    auto preview = r.Resources.get<CookPass>().Previews.extract(mesh);
    if (!preview) return false;
    const auto owned = OwnMesh(r, mesh, preview.mapped());
    const auto *current = r.try_get<const GraphPlacements>(mesh);
    if (!current || !current->SurfacePreview || current->MeshEntity != owned)
        r.emplace_or_replace<GraphPlacements>(mesh, GraphPlacements{.MeshEntity = owned, .Transforms = {Transform{}}, .SurfacePreview = true});
    return true;
}

void ReleaseReplaced(state::Registry &r, uint32_t record) {
    if (record == InvalidOffset) return;
    FinishPendingSourceStates(r, record);
    r.Resources.get<MeshStore>().Release(record);
}

// Return an unselected copy or none when the source state is unavailable.
// Derive selection at submission and reset pending source clones afterward.
std::optional<uint32_t> MaterializeSource(state::Registry &r, const SourceState &source, CookRound &round) {
    auto &meshes = r.Resources.get<MeshStore>();
    if (source.StoreId == InvalidOffset) {
        round.Unshaded = true;
        return CreateMesh(r, {}).StoreId;
    }
    if (source.State == store::Hash128{}) {
        if (!meshes.TryGet(source.StoreId)) return std::nullopt;
        const auto id = CloneOnRound(r, round, source.StoreId);
        round.Reset.emplace_back(id, source.StoreId);
        return id;
    }
    const auto id = meshes.CloneStored(source.State, source.StoreId, round.Readers);
    if (!id) return std::nullopt;
    meshes.RebuildSelectionIndex(std::array{*id});
    round.Unselected.push_back(*id);
    return id;
}

void CarryMaterials(MeshStore &meshes, uint32_t from, uint32_t to) {
    if (from == InvalidOffset || from == to || !meshes.TryGet(from)) return;
    TakeMaterials(meshes, MaterialsOf(meshes, from), to);
}

bool MakesRoot(const CookPlan &plan, uint32_t node) {
    const auto kind = plan.Nodes[node].Kind;
    const bool rooted = kind == KindOf<Source> || GeneratorKind[kind];
    return rooted && std::ranges::all_of(NodeLinks(plan, node), [](const PlanLink &link) { return link.FromNode == NoNode; });
}
// Return the required Bake and filter images or none if the path cannot continue in place.
// Each successor must edit its predecessor's geometry without instancing or external geometry readers.
// Additional links may carry only fields, values or images.
std::optional<std::vector<uint32_t>> ChainImages(const state::Registry &r, const CookPlan &plan, std::span<const uint32_t> path, size_t root) {
    // The graph cook runs Quad Layout, which replaces its record with a model's, and Paint and Parts, which read a mesh for a model.
    for (const auto node : path.subspan(root)) {
        if (std::ranges::contains(std::array{KindOf<InstanceOnPoints>, KindOf<QuadLayout>, KindOf<Paint>, KindOf<Parts>}, plan.Nodes[node].Kind)) return {};
    }
    for (const auto node : path.subspan(root + 1u)) {
        if (plan.Nodes[node].Kind == KindOf<RealizeInstances>) return {};
    }
    // Realizing scene subgraph instances produces no root geometry.
    const auto first = path[root];
    if (std::ranges::any_of(NodeSockets(plan, first), [](const Socket &socket) { return socket.Direction == SocketDirection::Out && (socket.Types & TypeBit(DataType::Instances)); })) return {};
    if (plan.Nodes[first].Kind == KindOf<RealizeInstances>) {
        const auto from = plan.Inputs[plan.InputFirst[first]].FromNode;
        if (from == NoNode || plan.Nodes[from].Kind != KindOf<InstanceOnPoints> || Authored(r, plan.Nodes[from]).get<const InstanceOnPoints>(plan.Nodes[from].Entity).Subgraph != state::Null) return {};
    }
    std::vector<uint32_t> position(plan.Nodes.size(), NoNode);
    for (size_t i = root; i < path.size(); ++i) position[path[i]] = uint32_t(i - root);
    const auto cooked = Upstream(plan, path[root], [](uint32_t) { return true; });
    std::vector<uint32_t> images;
    for (uint32_t node = 0u; node < plan.Nodes.size(); ++node) {
        if (!plan.Demanded[node] || cooked[node]) continue;
        for (uint32_t input = 0u; input < InputsOf(plan, node); ++input) {
            const auto &link = plan.Inputs[plan.InputFirst[node] + input];
            const auto from = link.FromNode;
            if (from == NoNode) continue;
            const auto types = NodeSockets(plan, from)[link.FromSocket].Types;
            if ((types & TypeBit(DataType::Image)) && HoldsImage(r, plan, from) && !HoldsImage(r, plan, node)) images.push_back(from);
            if (position[node] != NoNode && position[node] != 0u && (types & (NumericTypes | TypeBit(DataType::Image)))) continue;
            const bool path_link = input == 0u && position[from] != NoNode && position[node] == position[from] + 1u;
            if ((position[node] != NoNode || (position[from] != NoNode && position[from] != 0u)) && !path_link) return {};
        }
    }
    SortUnique(images);
    return images;
}

// Keep each hidden attribute from its producer through its last reader, using path endpoints for missing indices.
struct PathOutput {
    std::string Name;
    size_t First, Last;
};
std::vector<PathOutput> PathOutputs(const CookPlan &plan, std::span<const uint32_t> path) {
    std::vector<PathOutput> outputs;
    const auto add = [&](uint32_t node, uint16_t socket, size_t first) -> PathOutput & {
        auto name = OutputName(PathOf(plan, node), socket);
        const auto held = std::ranges::find(outputs, name, &PathOutput::Name);
        return held != outputs.end() ? *held : outputs.emplace_back(std::move(name), first, path.size());
    };
    for (size_t i = 0u; i < path.size(); ++i) {
        for (auto s = InputCount[plan.Nodes[path[i]].Kind]; s < NodeSockets(plan, path[i]).size(); ++s) {
            if (HiddenOutput(plan, path[i], s) && Linked(plan, path[i], s)) add(path[i], s, i);
        }
    }
    for (size_t i = 0u; i < path.size(); ++i) {
        const auto readers = Upstream(plan, path[i], [&](uint32_t n) { return plan.Nodes[n].Kind == KindOf<Op>; });
        for (uint32_t n = 0u; n < plan.Nodes.size(); ++n) {
            if (!readers[n]) continue;
            for (const auto &link : NodeLinks(plan, n)) {
                if (link.FromNode != NoNode && HiddenOutput(plan, link.FromNode, link.FromSocket)) add(link.FromNode, link.FromSocket, 0u).Last = i;
            }
        }
    }
    return outputs;
}
store::Hash128 OutputsAfter(std::span<const PathOutput> outputs, size_t i) {
    std::vector<std::string_view> names;
    for (const auto &[name, first, last] : outputs) {
        if (first <= i && i < last) names.push_back(name);
    }
    return OutputsHash(std::move(names));
}

// Resume after the last reusable result and edit the record in place from First.
// Cache the input to the first changed node for repeated edits and mark intermediate results pending.
// Discard results from the first fault onward and repair render data at each saved state and at the end.
struct PathRun {
    state::Entity Mesh;
    const CookPlan *Plan;
    std::vector<uint32_t> Path;
    size_t First, Resume;
    uint32_t Record, Start, Replaced;
    std::array<uint32_t, 4> Topology;
    bool Rendered, Faulted{};
    bool DrewRender; // The previous record had render data
    bool RefreshPreview{};
    TopologyReuse Reuse;
    bool Kept{}; // Restored from the state before First
    // Cache a new root only when the next node changed.
    bool KeepsInput{true};
    std::vector<PathOutput> Outputs{};
    std::vector<SocketValue> Values{};
    DrawnEdits Drawn{};
};

void HoldResult(state::Registry &r, const PathRun &run, size_t i, store::Hash128 state) {
    const auto &plan = *run.Plan;
    const NodeResult result{i ? NodePath{std::from_range, PathOf(plan, run.Path[i - 1u])} : NodePath{}, state, run.Record, state != store::Hash128{} ? RecordOutputs(r.Resources.get<const MeshStore>(), run.Record) : store::Hash128{}};
    Keep(r, PathOf(plan, run.Path[i]), result);
    ListExact(r, run.Mesh, {state, run.Replaced, run.Rendered});
}

// Return uniform inputs for the path after recording its initial state.
SingleWork BeginPath(state::Registry &r, PathRun &run, OpCook &cook) {
    const auto &plan = *run.Plan;
    run.Values.resize(plan.SocketFirst.back());
    if (run.First >= run.Path.size()) return {&plan, &run.Values, &cook, {}};
    FinishPendingSourceStates(r, run.Record);
    // Save the entire store for exact restore on single-mesh passes.
    if (run.Reuse != TopologyReuse::Restored && (!run.Kept || r.Resources.get<const CookPass>().Mesh == run.Mesh)) HoldResult(r, run, run.First - 1u, run.KeepsInput ? r.Resources.get<MeshStore>().KeepState() : store::Hash128{});
    auto [start, later, mismatched] = SinglesOf(r, plan, cook);
    // All image inputs are available before evaluating uniform values.
    start.append_range(std::move(later));
    // Evaluate only uniform values needed beyond the root graph.
    const auto runs = std::span{run.Path}.subspan(run.First);
    std::erase_if(start, [&](const Single &single) { return std::ranges::none_of(single.Readers, [&](uint32_t reader) { return std::ranges::contains(runs, reader); }); });
    return {&plan, &run.Values, &cook, std::move(start), std::move(mismatched)};
}

void TakeOutcome(state::Registry &r, PathRun &run, size_t i, const Outcome &edited) {
    if (!edited) {
        Keep(r, PathOf(*run.Plan, run.Path[i]), NodeError{edited.error()});
        run.Faulted = true;
    } else if (*edited != run.Record) {
        run.Drawn = {.Entity = run.Mesh};
        ReleaseReplaced(r, run.Record);
        run.Record = *edited;
        run.Rendered = false;
    } else if (run.Rendered && !run.Drawn.Recorded) {
        run.Drawn = {.Entity = run.Mesh, .Restored = std::move(run.Drawn.Restored)};
        run.Rendered = false;
    }
    // Pending repairs invalidate position edit work.
    if (!run.Rendered) ReleaseMeshEditWork(r, run.Mesh);
}

// Return whether to cache the successful outcome in KeepPathNodes.
bool HoldPathNode(state::Registry &r, const PathRun &run, size_t i, bool keeps) {
    if (run.Faulted) {
        Drop<NodeResult, NodeTopology, NodeHandle>(r, PathOf(*run.Plan, run.Path[i]));
        return false;
    }
    if (!keeps) HoldResult(r, run, i, {});
    return keeps;
}

struct KeptNode {
    PathRun *Run;
    size_t Index;
};

// Complete pending plans and reads before executing each topology stage across meshes.
// Save requested states after their stages and retain temporary attributes through submission.
void RunStep(state::Registry &r, CookRound &round, Step &step) {
    if (step.Waits || !step.First.Stages.empty() || !step.First.Later.empty()) {
        SubmitRound(r, round);
        auto &reads = ReadsOf(step);
        reads.Drain();
        if (auto repairs = std::exchange(step.Repairs, {}); !repairs.empty()) {
            RepairFaceRender(r, reads, repairs);
            reads.Submit();
        }
        SubmitRound(r, round);
        auto *stages = &step.First;
        std::unique_ptr<StageRound> held;
        while (!stages->Stages.empty() || !stages->Later.empty()) {
            for (auto &stage : stages->Stages) ExecuteStage(r, stage);
            auto next = std::make_unique<StageRound>();
            if (stages->Keeps) next->Kept = r.Resources.get<MeshStore>().KeepState();
            for (const auto &later : stages->Later) later(*next);
            reads.Drain();
            held = std::move(next);
            stages = held.get();
        }
        for (auto id : step.ToPoints) {
            auto &store = r.Resources.get<MeshStore>();
            PointGeometry shape{.Controls = Mesh{store, id}.VertexCount()};
            const auto words = std::bit_cast<std::array<uint32_t, sizeof(PointGeometry) / 4>>(shape);
            store.ReplacePointData(id, words);
        }
        step.ToPoints.clear();
        if (!step.Points.Jobs.empty()) round.Unshaded |= step.Points.Execute(r, reads);
        reads.ReleaseScratch();
    }
    step.First = {};
    step.Waits = false;
    round.Temporaries.append_range(std::exchange(step.Temporaries, {}));
    for (auto &node : step.Nodes) {
        if (node.Take) node.Take(node.Planned.value_or(node.Ran));
    }
    step.Nodes.clear();
}

void RunPathNode(state::Registry &r, PathRun &run, size_t i, OpCook &cook, CookRound &round, Step &step, std::vector<KeptNode> &kept) {
    const auto &plan = *run.Plan;
    const auto node = run.Path[i];
    Drop<NodeError>(r, PathOf(plan, node));
    const bool keeps = i + 1u == run.Resume && i + 1u < run.Path.size();
    if (run.RefreshPreview && i + 1u == run.Path.size()) {
        HoldPathNode(r, run, i, false);
        return;
    }
    // Pass through the first input of a chained Join, Boolean or Minkowski without a second input.
    const auto passes_through = [&](uint32_t n) { return plan.Nodes[n].Kind == KindOf<Join> || plan.Nodes[n].Kind == KindOf<Boolean> || plan.Nodes[n].Kind == KindOf<Minkowski>; };
    if (passes_through(node)) {
        if (HoldPathNode(r, run, i, keeps)) kept.push_back({&run, i});
        return;
    }
    // Release hidden attributes after submission at their last use.
    const auto &meshes = r.Resources.get<const MeshStore>();
    for (const auto &output : run.Outputs) {
        if (const auto attribute = output.Last == i ? meshes.FindAttribute(run.Record, output.Name) : InvalidOffset; attribute != InvalidOffset) step.Temporaries.push_back(attribute);
    }
    run.Drawn.Last = keeps || std::ranges::all_of(std::span{run.Path}.subspan(i + 1u), passes_through);
    run.Drawn.Recorded = false;
    const auto take = [&r, &run, i, keeps, &kept](const Outcome &edited) {
        TakeOutcome(r, run, i, edited);
        if (HoldPathNode(r, run, i, keeps)) kept.push_back({&run, i});
    };
    RunNode(r, plan, run.Values, node, run.Record, cook, RunMode::Publish, round, step, take, PathNodeRun{run.Rendered ? &run.Drawn : nullptr, i == run.First ? run.Reuse : TopologyReuse::None, i == run.First, run.Replaced});
}

// Batch all repairs and refresh moved and restored positions together.
// If all finest clusters retired, rebuild using only the restored positions.
void RepairDrawn(state::Registry &r, std::span<PathRun *const> runs) {
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<AccumulatedTopologyEdits> repaired;
    repaired.reserve(runs.size());
    std::vector<std::pair<state::Entity, const AccumulatedTriangleEdits *>> renders;
    std::vector<DrawnRepair> repairs;
    std::vector<DrawnRecord> refreshed;
    std::optional<mtl::ComputeChain> chain;
    for (auto *run : runs) {
        if (!run->Rendered) continue;
        const auto record = run->Record;
        auto &edits = run->Drawn;
        if (edits.Topology.Edited && RetiresAll(meshes, record, edits.Topology)) {
            edits = {.Entity = edits.Entity, .Restored = std::move(edits.Restored)};
            run->Rendered = false;
            continue;
        }
        refreshed.push_back({record, &edits});
        if (!edits.Topology.Edited) continue;
        if (!chain) chain.emplace(meshes.BufferContext(), TopologyScratchWords);
        auto &accumulated = repaired.emplace_back(std::exchange(edits.Topology, {}));
        const auto &triangles = accumulated.Triangles;
        if ((meshes.Get(record).RenderTopologies & 1u) != 0u || std::ranges::any_of(triangles.Emitted, [](uint32_t word) { return word != 0u; })) renders.emplace_back(edits.Entity, &triangles);
        // Mark edges only through surviving halfedges because other edges were removed or reassigned.
        const auto &corners = meshes.Arenas().FaceCorners;
        const auto entries = corners.Entries(meshes.Get(record).FaceCorners);
        const auto blocks = corners.Blocks.Buffer.GetSpan<MeshElementBlock>();
        auto &halfedges = accumulated.Marked[2];
        for (size_t w = 0u; w < halfedges.size(); ++w) {
            const auto local = w / MeshElementBlockWords;
            halfedges[w] &= local < entries.size() && entries[local] != InvalidOffset ? blocks[entries[local]].Live[w % MeshElementBlockWords] : 0u;
        }
        auto &repair = repairs.emplace_back(DrawnRepair{edits.Entity, record, std::move(accumulated.Blocks)});
        if (std::ranges::any_of(accumulated.Marked, [](const auto &words) { return !words.empty(); })) {
            for (uint32_t d = 0u; d < 3u; ++d) repair.Marked.push_back({SeedElementWorkWords(chain->Scratch, accumulated.Marked[d]), d});
        }
    }
    if (!renders.empty()) RepairTopologyRender(r, *chain, renders);
    if (!repairs.empty()) RepairDrawnElements(r, *chain, repairs);
    RefreshDrawn(r, refreshed, true);
}

// Save one state per path step across meshes after repairing or rebuilding render records.
void KeepPathNodes(state::Registry &r, CookRound &round, std::span<const KeptNode> kept) {
    SubmitRound(r, round);
    RepairDrawn(r, kept | std::views::transform(&KeptNode::Run) | std::ranges::to<std::vector>());
    std::vector<state::Entity> built;
    std::vector<DrawnRecord> refreshed;
    for (const auto &[run, i] : kept) {
        if (run->Rendered || DrawnStoreId(r, run->Mesh) != run->Record) continue;
        refreshed.push_back({run->Record, &run->Drawn});
        built.push_back(run->Mesh);
    }
    RefreshDrawn(r, refreshed, false);
    if (!built.empty()) {
        SortUnique(built);
        mtl::ComputeChain chain{r.Resources.get<MeshStore>().BufferContext()};
        BuildMeshlets(r, chain, built, {});
        chain.Submit();
        for (const auto &[run, i] : kept) run->Rendered = run->Rendered || std::ranges::binary_search(built, run->Mesh);
    }
    const auto state = std::ranges::any_of(kept, [](const KeptNode &node) { return node.Run->Rendered; }) ? r.Resources.get<MeshStore>().KeepState() : store::Hash128{};
    for (const auto &[run, i] : kept) HoldResult(r, *run, i, run->Rendered ? state : store::Hash128{});
}

void EndPaths(state::Registry &r, std::span<PathRun *const> runs) {
    RepairDrawn(r, runs);
    std::vector<DrawnRecord> refreshed;
    for (auto *run : runs) {
        if (run->Rendered) continue;
        ReleaseMeshEditWork(r, run->Mesh);
        refreshed.push_back({run->Record, &run->Drawn});
    }
    RefreshDrawn(r, refreshed, false);
}

std::array<uint32_t, 4> TopologyRevisions(const MeshStore &meshes, uint32_t record) {
    using D = MeshStore::ElementDomain;
    std::array<uint32_t, 4> revisions{};
    for (uint32_t i = 0u; const auto domain : {D::Vertex, D::Halfedge, D::Edge, D::Face}) {
        revisions[i++] = WithDomain(meshes.Arenas(), domain, [&](const auto &elements) {
            const auto set = DomainSet(meshes.Get(record), domain);
            return set ? elements.Set(set).Revision : 0u;
        });
    }
    return revisions;
}

// Derive selection from the edit domain after topology or domain changes.
void PublishCooked(state::Registry &r, state::Entity mesh_entity, uint32_t record, const NodePath &tip, bool rendered, bool topology) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto *live = r.try_get<const EvaluatedMesh>(mesh_entity);
    if (!live || live->StoreId != record || live->Tip != tip) r.emplace_or_replace<EvaluatedMesh>(mesh_entity, record, tip);
    RefreshMeshBinding(r, record);
    const auto &cooked = meshes.Get(record);
    const bool ready = rendered && cooked.RenderTopologies != 0u;
    if (ready) {
        if (meshes.HasDirtyPositions(cooked)) r.emplace_or_replace<MeshletPositionsDirty>(mesh_entity);
        if (meshes.HasDirtyGroups(cooked)) r.emplace_or_replace<ClusterLodDirty>(mesh_entity);
        if (!meshes.ClusterGroupCount(cooked)) r.emplace_or_replace<ClusterLodDemand>(mesh_entity);
    } else {
        // A rebuild supersedes pending repairs.
        r.remove<MeshletPositionsDirty, ClusterLodDirty>(mesh_entity);
    }
    const bool other_domain = cooked.SelectionSummary.Count && meshes.GetSelectionSummary(record).Mode != r.get<const EditMode>(state::Document).Value;
    r.emplace_or_replace<MeshGeometryDirty>(mesh_entity, topology || other_domain ? EditSelectionAfter::Derive : EditSelectionAfter::Keep, ready);
}

// Include tangent availability in topology keys for single-step extrusion and placement.
std::optional<store::Hash128> AuthoredTopologyKey(state::Registry &r, const CookPlan &plan, uint32_t node, bool tangents) {
    std::optional<store::Hash128> key;
    VisitKind(plan.Nodes[node].Kind, [&]<typename K> {
        if constexpr (std::same_as<K, Extrude> || PlacesTopology<K>) {
            const auto &p = Authored(r, plan.Nodes[node]).get<const K>(plan.Nodes[node].Entity);
            if constexpr (std::same_as<K, Extrude>) {
                if (Stepped(p)) return;
            }
            key = TopologyKey(*std::optional<MeshTopologyTask>{PlanTopology(r, p, InvalidOffset, {})}, tangents);
        }
    });
    return key;
}

// Resume at the latest reusable output or cached topology, or recreate the root.
// Copied nodes can reuse original results while their inputs match.
// Restart before the producer of any missing hidden attribute required downstream.
// Submit the round before restoring the full store and defer individual record restores to the caller's submission.
std::optional<PathRun> StartChain(state::Registry &r, state::Entity mesh_entity, const CookPlan &plan, std::span<const uint32_t> path, const std::vector<bool> &changed, CookRound &round) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto *live = r.try_get<const EvaluatedMesh>(mesh_entity);
    const auto prior = live && meshes.TryGet(live->StoreId) ? live->StoreId : InvalidOffset;
    const auto entity_at = [&](size_t i) { return PathOf(plan, path[i]); };
    auto outputs = PathOutputs(plan, path);
    const auto after = [&](size_t i) { return OutputsAfter(outputs, i); };
    const auto invalid = Downstream(plan, changed.empty() ? std::vector<bool>(plan.Nodes.size()) : changed);
    size_t held = 0u;
    while (held < path.size() && !invalid[path[held]]) {
        if (held) {
            const auto *result = CookedOf<NodeResult>(r, entity_at(held));
            if (!result || !std::ranges::equal(result->Input, entity_at(held - 1u))) break;
        }
        ++held;
    }
    const auto resume = held;
    // A drag on the final cage transform changes only positions. Keep the preview's topology and render buffers.
    const auto &motions = r.Resources.get<const CookPass>().Motion;
    const auto preview = motions.find(mesh_entity);
    const bool refit = preview != motions.end() && preview->second.Preview && resume + 2 == path.size() &&
        plan.Nodes[path[resume]].Kind == KindOf<TransformElements> && r.all_of<StagedNode>(plan.Nodes[path[resume]].Entity) && !changed.empty() && !changed[path.back()] &&
        r.all_of<GraphOwnedMesh>(mesh_entity);
    auto record = prior;
    auto replaced = prior;
    const bool drawn = prior != InvalidOffset && meshes.Get(prior).RenderTopologies != 0u;
    bool rendered = drawn;
    MeshStore::Change restored{};
    const auto holds = [&](size_t count) { return prior != InvalidOffset && count && std::ranges::equal(live->Tip, entity_at(count - 1u)) && RecordOutputs(meshes, prior) == after(count - 1u); };
    auto reuse_topology = TopologyReuse::None;
    bool kept = false, keeps_input = true, restored_store = false;
    // Restore the entire store only when this mesh was its sole writer since capture.
    const auto restore = [&](store::Hash128 state, bool refreshes) {
        const auto &states = r.Resources.get<const CookPass>().Exact;
        const auto exact = std::ranges::find(states, state, &ExactState::State);
        if (!refit && exact != states.end()) SubmitRound(r, round);
        WaitForRender(r);
        if (!refit && exact != states.end() && meshes.RestoreKeptState(state)) {
            replaced = exact->Replaced;
            rendered = exact->Rendered;
            restored = ReconcileRestoredStore(r, mesh_entity);
            return restored_store = true;
        }
        const auto change = meshes.RestoreRecord(state, prior, round.Readers, refreshes);
        if (change) restored = JoinRestore(r, round, *change, mesh_entity);
        return change.has_value();
    };
    if (holds(held)) {
        if (held == path.size()) return std::nullopt;
        reuse_topology = TopologyReuse::Input;
    } else {
        bool restored_record = false;
        // Preserve material assignments made after capture.
        const auto materials = prior != InvalidOffset ? MaterialsOf(meshes, prior) : std::vector<uint32_t>{};
        store::Hash128 topology_state{};
        if (const auto *result = held ? CookedOf<NodeResult>(r, entity_at(held - 1u)) : nullptr; result && held < path.size() && result->StoreId == prior) {
            const auto node = path[held];
            const auto entity = entity_at(held);
            const auto *cached = CookedOf<NodeResult>(r, entity);
            const auto *topology = CookedOf<NodeTopology>(r, entity);
            const bool plain = std::ranges::all_of(NodeLinks(plan, node).subspan(1u), [](const auto &input) { return input.FromNode == NoNode && !input.Constant; });
            if (plain && cached && std::ranges::equal(cached->Input, entity_at(held - 1u)) && cached->StoreId == prior && topology &&
                AuthoredTopologyKey(r, plan, node, HasTangents(meshes, prior)) == topology->Topology && topology->Selection == SelectionKey(ResolveSelection(r, plan, {}, {}, node)) && topology->Outputs == after(held)) topology_state = topology->State;
        }
        if (topology_state != store::Hash128{} && restore(topology_state, RefreshesRestore(r, prior, mesh_entity))) {
            restored_record = true;
            reuse_topology = TopologyReuse::Restored;
        }
        while (!restored_record && held && !holds(held)) {
            if (const auto *result = CookedOf<NodeResult>(r, entity_at(held - 1u)); result && result->StoreId == prior && result->State != store::Hash128{} && result->Outputs == after(held - 1u)) restored_record = restore(result->State, false);
            if (!restored_record) --held;
        }
        if (restored_record) {
            TakeMaterials(meshes, materials, record);
            kept = reuse_topology != TopologyReuse::Restored;
            if (kept) reuse_topology = TopologyReuse::Input;
            if (!restored_store) {
                replaced = InvalidOffset;
                rendered = meshes.Get(record).RenderTopologies != 0u;
            }
        } else if (held) {
            reuse_topology = TopologyReuse::Input;
        } else {
            // Batch generator roots and use the upstream graph result for dependent roots.
            const auto root = plan.Nodes[path.front()];
            const auto materialized = root.Kind == KindOf<Source> ? MaterializeSource(r, Authored(r, root).get<const SourceState>(root.Entity), round) :
                                                                    std::optional{InvalidOffset};
            if (!materialized) {
                Keep(r, entity_at(0u), NodeError{NodeFault::NoMesh});
                for (const auto node : path.subspan(resume)) Drop<NodeResult, NodeTopology, NodeHandle>(r, PathOf(plan, node));
                return std::nullopt;
            }
            record = *materialized;
            Drop<NodeError>(r, entity_at(0u));
            if (record != InvalidOffset) CarryMaterials(meshes, prior, record);
            rendered = false;
            held = 1u;
            keeps_input = resume == held && held < path.size() && invalid[path[held]];
        }
    }
    if (reuse_topology == TopologyReuse::Input && held && held < path.size()) {
        const auto *result = CookedOf<NodeResult>(r, entity_at(held));
        const auto *topology = CookedOf<NodeTopology>(r, entity_at(held));
        if ((result && !std::ranges::equal(result->Input, entity_at(held - 1u))) || (topology && topology->Outputs != after(held))) reuse_topology = TopologyReuse::None;
    }
    // Only a full restore eliminates dependencies on earlier cooks.
    if (!restored_store) r.Resources.get<CookPass>().DependsOnEarlierCooks = true;
    return PathRun{.Mesh = mesh_entity, .Plan = &plan, .Path = {path.begin(), path.end()}, .First = held, .Resume = resume, .Record = record, .Start = record, .Replaced = replaced, .Topology = record == InvalidOffset ? std::array<uint32_t, 4>{} : TopologyRevisions(meshes, record), .Rendered = rendered, .DrewRender = drawn, .RefreshPreview = refit && held == resume, .Reuse = reuse_topology, .Kept = kept, .KeepsInput = keeps_input, .Outputs = std::move(outputs), .Drawn = {.Entity = mesh_entity, .Restored = std::move(restored)}};
}

// Release the replaced record and remove hidden attributes before publication.
void FinishChain(state::Registry &r, const PathRun &run) {
    auto &meshes = r.Resources.get<MeshStore>();
    ReleasePrefixed(meshes, run.Record, OutputPrefix);
    if (run.Replaced != InvalidOffset && run.Replaced != run.Start && meshes.TryGet(run.Replaced)) ReleaseReplaced(r, run.Replaced);
    if (!run.RefreshPreview && !PublishPreview(r, run.Mesh)) {
        OwnMesh(r, run.Mesh, InvalidOffset);
        PublishPlacements(r, run.Mesh, state::Null, {});
    }
    // Cached states precede edit-domain derivation, so a restored state must derive its selection again.
    const bool restored = run.Kept || run.Reuse == TopologyReuse::Restored;
    PublishCooked(r, run.Mesh, run.Record, run.Faulted ? NodePath{} : NodePath{std::from_range, PathOf(*run.Plan, run.Path.back())}, run.Rendered, restored || run.Record != run.Start || TopologyRevisions(meshes, run.Record) != run.Topology);
}

// Graph supplies the chain's image inputs and, when Rooted, its initial record.
struct ChainCook {
    OpCook Ops;
    PathRun Run;
    std::unique_ptr<CookPlan> Graph;
    bool Rooted;
    std::vector<uint32_t> Prefix, Images;
};

// Build missing render data for a previously drawn mesh only at the changed node.
// Subsequent edits restore this input state.
void BuildInputRender(state::Registry &r, std::span<ChainCook> cooks) {
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<ChainCook *> built;
    std::vector<DrawnRecord> refreshed;
    for (auto &cook : cooks) {
        auto &run = cook.Run;
        if (!run.DrewRender || run.Rendered || !run.KeepsInput || run.First != run.Resume || run.First >= run.Path.size() || run.Reuse == TopologyReuse::Restored) continue;
        if (meshes.Get(run.Record).RenderTopologies != 0u) continue;
        refreshed.push_back({run.Record, &run.Drawn});
        built.push_back(&cook);
    }
    if (built.empty()) return;
    RefreshDrawn(r, refreshed, false);
    std::vector<MeshletBuildSource> sources;
    for (const auto *cook : built) AppendRecordSources(sources, meshes, cook->Run.Record);
    mtl::ComputeChain chain{meshes.BufferContext()};
    BuildGpuMeshlets(r, chain, sources);
    chain.Submit();
    for (auto *cook : built) {
        auto &run = cook->Run;
        run.Kept = false;
        run.Rendered = DrawnStoreId(r, run.Mesh) == run.Record;
        if (run.Rendered) ReleaseMeshEditWork(r, run.Mesh);
    }
}

// Sample cache points directly into the first stage. All surfaces at a level share one dispatch.
struct SurfaceBatch {
    MeshStore &Store;
    std::optional<mtl::ComputeChain> Chain;
    std::vector<std::vector<RefinePointsJob>> Levels;
    std::vector<PrimitivePointsJob> Primitives;
    bool RepositionPrimitive(state::Registry &r, state::Entity mesh, const CookPlan &plan, state::Entity generator) {
        const auto *live = r.try_get<const EvaluatedMesh>(mesh);
        if (!live || !Store.TryGet(live->StoreId) || plan.Order.empty() || !plan.Subgraphs.empty() || r.all_of<GraphPlacements>(mesh)) return false;
        const auto first = plan.Order.front();
        if (plan.Nodes[first].Entity != generator || !std::ranges::equal(live->Tip, PathOf(plan, plan.Order.back()))) return false;
        PrimitivePointsJob job{.Rotation = mat3{1}};
        const auto id = live->StoreId;
        const auto &vertices = Store.Arenas().Vertices;
        const auto set = Store.Get(id).Vertices;
        job.Slot = vertices.Buffer.Slot;
        job.Table = vertices.TableRef(set);
        job.Count = Mesh{Store, id}.VertexCount();
        const auto &kind = plan.Nodes[first].Kind;
        for (auto i : plan.Order) {
            if (i == first) continue;
            const auto &n = plan.Nodes[i];
            if (r.any_of<NodeBypassed, InlineSelection>(n.Entity)) return false;
            if (n.Kind == KindOf<TransformElements>) {
                const auto &p = r.get<const TransformElements>(n.Entity);
                if (p.Delta.P != vec3{0} || p.Delta.S != vec3{1} || p.Mirror != vec3{0} || p.Pivot != vec3{0} || p.Shape || p.Frame != Affine{}) return false;
                job.Rotation = ToMat3(p.Delta.R) * job.Rotation;
            } else if (n.Kind != KindOf<Shade>) return false;
            if (std::ranges::any_of(NodeLinks(plan, i).subspan(1), [](const auto &link) { return link.FromNode != NoNode || link.Constant; })) return false;
        }
        if (std::ranges::any_of(NodeLinks(plan, first), [](const auto &link) { return link.FromNode != NoNode || link.Constant; })) return false;
        if (kind == KindOf<primitive::UVSphere>) {
            const auto &s = r.get<const primitive::UVSphere>(generator);
            job.Form = PrimitiveForm::Sphere;
            job.Size.x = s.Radius;
            job.Slices = s.Slices;
            job.Rows = s.Stacks;
            if (job.Count != 2 + s.Slices * (s.Stacks - 1)) return false;
        } else if (kind == KindOf<primitive::Cube>) {
            job.Form = PrimitiveForm::Box;
            job.Size = r.get<const primitive::Cube>(generator).HalfExtents;
            if (job.Count != 8) return false;
        } else if (kind == KindOf<primitive::Plane>) {
            const auto &p = r.get<const primitive::Plane>(generator);
            job.Form = PrimitiveForm::Plane;
            job.Size = {p.HalfExtents.x, 0, p.HalfExtents.y};
            job.Slices = p.Subdivisions.x;
            job.Rows = p.Subdivisions.y;
            if (job.Count != (job.Slices + 1) * (job.Rows + 1)) return false;
        } else if (kind == KindOf<primitive::Cylinder>) {
            const auto &c = r.get<const primitive::Cylinder>(generator);
            job.Form = PrimitiveForm::Cylinder;
            job.Size = {c.Radius, c.Height, c.TopRadius.value_or(c.Radius)};
            job.Slices = c.Slices;
            if (c.Radius <= 0 || c.Cap == primitive::FillType::Fan || job.Count != c.Slices + (job.Size.z > 0 ? c.Slices : 1)) return false;
        } else if (kind == KindOf<primitive::Capsule>) {
            const auto &c = r.get<const primitive::Capsule>(generator);
            job.Form = PrimitiveForm::Capsule;
            job.Size = {c.Radius, c.Height, c.TopRadius.value_or(c.Radius)};
            job.Slices = c.Slices;
            job.Rows = c.Rings;
            if (job.Count != 2 + c.Slices * 2 * c.Rings || job.Size.x <= 0 || job.Size.z <= 0) return false;
        } else return false;
        if (!Chain) Chain.emplace(Store.BufferContext());
        vertices.Buffer.CaptureWriteElements(vertices.Entries(set), MeshElementBlockSize * sizeof(Vertex));
        Primitives.push_back(job);
        for (auto i : plan.Order) Drop<NodeResult, NodeTopology>(r, PathOf(plan, i));
        // Resizing these primitives preserves the triangulation of every ring and cap.
        Move(mesh, id, nullptr, {}, false);
        return true;
    }
    SlotOffset Cage;

    const graph::SurfaceMotion *Find(const graph::CookPass &pass, state::Entity mesh, uint32_t id) const {
        const auto it = pass.Motion.find(mesh);
        if (it == pass.Motion.end()) return nullptr;
        const auto &motion = it->second;
        if (motion.Source == state::Null || motion.Stages.empty() || motion.Stages.back().Count != Mesh{Store, id}.VertexCount() || !std::ranges::all_of(motion.Stages, &SubdivisionStencil::Count)) return nullptr;
        return &motion;
    }
    SlotOffset Temporary(uint32_t n) {
        if (!Chain) Chain.emplace(Store.BufferContext());
        auto &scratch = Chain->Scratch;
        const auto words = scratch.Allocate(n * 3);
        return {scratch.Buffer.Slot, words.Offset};
    }
    std::span<Vertex> Input(const graph::SurfaceMotion &motion) {
        if (motion.Control.Count) {
            const auto &first = motion.Stages.front();
            Cage = {first.Control.Positions.Slot, 3u * first.Control.Positions.Offset};
            return {reinterpret_cast<Vertex *>(first.Arena->GetMutable({Cage.Offset, 3u * motion.CageSize}).data()), motion.CageSize};
        }
        Cage = Temporary(motion.CageSize);
        return {reinterpret_cast<Vertex *>(Chain->Scratch.GetMutable({Cage.Offset, motion.CageSize * 3}).data()), motion.CageSize};
    }
    LimitSamples Refine(const graph::SurfaceMotion &motion, uint32_t id, uint32_t output, SlotOffset table = {}) {
        if (!Chain) Chain.emplace(Store.BufferContext());
        const auto &vertices = Store.Arenas().Vertices;
        const auto set = Store.Get(id).Vertices;
        if (output == vertices.Buffer.Slot) vertices.Buffer.CaptureWriteElements(vertices.Entries(set), MeshElementBlockSize * sizeof(Vertex));
        if (Levels.size() < motion.Stages.size()) Levels.resize(motion.Stages.size());
        auto input = Cage;
        for (size_t i = 0; i < motion.Stages.size(); ++i) {
            const auto &stage = motion.Stages[i];
            const bool last = i + 1 == motion.Stages.size();
            const auto out = last ? SlotOffset{output, 0} : Temporary(stage.Span);
            Levels[i].push_back({{stage.Arena->Buffer.Slot, stage.Headers}, input, out, last ? vertices.TableRef(set) : SlotOffset{}, i ? SlotOffset{} : table, stage.Span});
            input = out;
        }
        return motion.Limit ? LimitSamples{Levels[motion.Stages.size() - 1].back().Input} : LimitSamples{};
    }
    std::vector<MeshletBoundsRefitJob> Bounds;
    std::vector<std::vector<Range>> Ranges;
    std::vector<MeshVertexChanges> Changes;
    std::vector<state::Entity> Moved;

    void Move(state::Entity entity, uint32_t id, const SurfaceMotion *motion, SlotOffset table = {}, bool retessellate = true) {
        const auto &vertices = Store.Arenas().Vertices;
        const auto limit = motion ? Refine(*motion, id, vertices.Buffer.Slot, table) : LimitSamples{};
        const auto span = vertices.LiveBound(Store.Get(id).Vertices);
        auto &ranges = Ranges.emplace_back(Store.LiveVertexRanges(id, std::array{Range{0, span}}));
        if (ranges.empty()) return;
        Changes.push_back({entity, ranges, limit, retessellate});
        Moved.push_back(entity);
    }
    void Submit(state::Registry &r) {
        if (Levels.empty() && Bounds.empty() && Changes.empty()) return;
        if (!Chain) Chain.emplace(Store.BufferContext());
        if (!Primitives.empty()) mtl::GatherPass(*Chain, GetMeshPipelines(r)[MeshPass::PrimitivePoints], std::span{Primitives}, &PrimitivePointsJob::Count);
        for (auto &jobs : Levels) mtl::GatherPass(*Chain, GetMeshPipelines(r)[MeshPass::RefinePoints], std::span{jobs}, &RefinePointsJob::Count);
        RefitCanonicalMeshletBounds(r, *Chain, Bounds);
        auto repair = RefreshEditedPositions(r, *Chain, Changes);
        if (!Moved.empty()) PublishEditedPositions(r, *Chain, Moved);
        if (repair) Chain->AfterSubmit(std::move(repair));
        Chain->Submit();
    }
};

// Complete each path step across meshes before starting the next.
void CookChains(state::Registry &r, CookRound &round, std::span<ChainCook> cooks) {
    std::vector<MeshSource> sources;
    std::vector<PathRun *> generated;
    for (auto &cook : cooks) {
        if (cook.Run.Record != InvalidOffset) continue;
        sources.push_back(*GeneratedSourceOf(r, cook.Run.Mesh, *cook.Run.Plan, {}, cook.Run.Path.front()));
        generated.push_back(&cook.Run);
    }
    auto &meshes = r.Resources.get<MeshStore>();
    const auto created = CreateUnshaded(r, round, std::move(sources));
    for (size_t i = 0u; i < created.size(); ++i) {
        auto &run = *generated[i];
        run.Record = run.Start = created[i];
        WriteGeneratedOutputs(r, *run.Plan, {}, run.Path.front(), created[i]);
        CarryMaterials(meshes, run.Replaced, created[i]);
        run.Topology = TopologyRevisions(meshes, created[i]);
    }
    SubmitRound(r, round);
    if (cooks.empty()) return;
    BuildInputRender(r, cooks);
    std::vector<SingleWork> singles;
    for (auto &cook : cooks) singles.push_back(BeginPath(r, cook.Run, cook.Ops));
    EvaluateSingles(r, singles);
    std::vector<KeptNode> kept;
    Step step{meshes.BufferContext()};
    for (size_t s = 0u;; ++s) {
        // Refresh restored positions before reading a record with stale render data.
        std::vector<DrawnRecord> restored;
        for (auto &[ops, run, graph, rooted, prefix, images] : cooks) {
            if (run.First + s < run.Path.size() && !run.Rendered) restored.push_back({run.Record, &run.Drawn});
        }
        RefreshDrawn(r, restored, false);
        bool ran = false;
        for (auto &[ops, run, graph, rooted, prefix, images] : cooks) {
            const auto i = run.First + s;
            if (i >= run.Path.size()) continue;
            ran = true;
            RunPathNode(r, run, i, ops, round, step, kept);
            SubmitPastBudget(r, round);
        }
        RunStep(r, round, step);
        if (round.Pending) round.Pending->RecordLanes();
        if (!kept.empty()) KeepPathNodes(r, round, kept);
        kept.clear();
        if (!ran) break;
    }
    SubmitRound(r, round);
    EndPaths(r, cooks | std::views::transform([](ChainCook &cook) { return &cook.Run; }) | std::ranges::to<std::vector>());
    SurfaceBatch points{meshes};
    for (const auto &cook : cooks) {
        const auto &run = cook.Run;
        if (run.RefreshPreview) {
            const auto entity = r.get<const GraphOwnedMesh>(run.Mesh).MeshEntity;
            const auto &vertices = meshes.Arenas().Vertices;
            points.Cage = {vertices.Buffer.Slot, 0};
            const auto &motion = r.Resources.get<const CookPass>().Motion.at(run.Mesh);
            const auto &record = meshes.Get(run.Record);
            points.Move(entity, r.get<const MeshHandle>(entity).StoreId, &motion, vertices.TableRef(record.Vertices));
            if (const auto layer = motion.Stages.front().Control.PreviewLayer; layer != InvalidOffset)
                points.Levels.front().back().Shape = {meshes.Arenas().Morph.Ref(record.Morph), layer, record.MorphTargetCount};
        }
        FinishChain(r, run);
    }
    points.Submit(r);
}

// The display reads the final socket after every other node, so clone its record for other consumers.
struct GraphCook {
    state::Entity Mesh;
    const CookPlan *Plan;
    OpCook Ops;
    RunMode Mode;
    std::vector<bool> OnPath;
    uint32_t Prior;
    std::optional<uint16_t> ResultSocket;
    std::vector<uint32_t> Remaining; // Remaining consumers per socket
    std::vector<SocketValue> Values;
    std::vector<Single> Later;
    std::vector<uint32_t> Created;
    std::vector<OccurrenceImage> Transient;
    std::vector<int64_t> SourceIds;
    bool Stopped{}; // Handle evaluation stopped at the displayed node
    bool Root{}; // Supply the chain with a result and images without publishing
};

GraphCook StartGraph(state::Registry &r, state::Entity mesh_entity, const CookPlan &plan, OpCook ops, RunMode mode, std::vector<bool> on_path) {
    const auto display = plan.ResultNode;
    GraphCook cook{
        .Mesh = mesh_entity,
        .Plan = &plan,
        .Ops = std::move(ops),
        .Mode = mode,
        .OnPath = std::move(on_path),
        .Prior = r.all_of<EvaluatedMesh>(mesh_entity) ? r.get<const EvaluatedMesh>(mesh_entity).StoreId : InvalidOffset,
        .ResultSocket = display != NoNode ? ResultSocket(plan.Nodes[display].Kind) : std::optional<uint16_t>{},
        .Remaining = plan.Consumers,
        .Values = std::vector<SocketValue>(plan.SocketFirst.back()),
    };
    if (cook.ResultSocket) ++cook.Remaining[plan.SocketFirst[display] + *cook.ResultSocket];
    return cook;
}

uint32_t SlotOf(const CookPlan &plan, uint32_t node, uint32_t input) {
    const auto link = plan.Inputs[plan.InputFirst[node] + input];
    return plan.SocketFirst[link.FromNode] + link.FromSocket;
}
// Clone borrowed records for edits and shared records for additional consumers.
// Preserve the display path by cloning its producer and order edits after read-only uses.
// Extra multi-input links lack socket value entries.
// Submit before host reads of clones.
SocketValue Take(state::Registry &r, GraphCook &cook, CookRound &round, uint32_t node, uint32_t input) {
    const auto &plan = *cook.Plan;
    const auto kind = plan.Nodes[node].Kind;
    SocketValue further;
    auto &taken = input < InputCount[kind] ? cook.Values[plan.SocketFirst[node] + input] : further;
    if (plan.Inputs[plan.InputFirst[node] + input].FromNode == NoNode) return taken;
    const auto slot = SlotOf(plan, node, input);
    taken = cook.Values[slot];
    const bool last = --cook.Remaining[slot] == 0u;
    if (taken.Record == InvalidOffset || (!taken.Borrowed() && last)) return taken;
    const auto sockets = KindSockets(kind);
    const auto outputs_geometry = [&] { return std::ranges::any_of(sockets, [](const Socket &socket) { return socket.Direction == SocketDirection::Out && (socket.Types & (TypeBit(DataType::Geometry) | TypeBit(DataType::Instances))); }); };
    if (sockets[SlotSocket(kind, uint16_t(input))].Reads && (taken.Borrowed() || !outputs_geometry())) return taken;
    const auto clone = cook.Created.emplace_back(CloneOnRound(r, round, taken.Record));
    if (taken.Borrowed() || !cook.OnPath[node] || input) {
        taken.MeshEntity = state::Null;
        taken.Record = clone;
        return taken;
    }
    cook.Values[slot].Record = clone;
    return taken;
}
void Disown(GraphCook &cook, uint32_t record) { std::erase(cook.Created, record); }
void Fail(state::Registry &r, const GraphCook &cook, uint32_t node, NodeFault fault) {
    if (cook.Mode == RunMode::Publish) Keep(r, PathOf(*cook.Plan, node), NodeError{fault});
}
void Consume(MeshStore &meshes, GraphCook &cook, const SocketValue &value) {
    if (value.Borrowed()) return;
    meshes.Release(value.Record);
    Disown(cook, value.Record);
}

struct JoiningNode {
    GraphCook *Cook;
    uint32_t Node;
    std::vector<SocketValue> Sources;
};
void RunJoins(state::Registry &r, CookRound &round, std::vector<JoiningNode> &joining) {
    if (joining.empty()) return;
    SubmitRound(r, round);
    auto &meshes = r.Resources.get<MeshStore>();
    auto parts = joining | std::views::transform([](const JoiningNode &node) {
                     return node.Sources | std::views::transform([](const SocketValue &source) { return ConcatPart{source.Record}; }) | std::ranges::to<std::vector>();
                 }) |
        std::ranges::to<std::vector>();
    mtl::ComputeChain chain{meshes.BufferContext()};
    const auto joined = meshes.Concatenate(r, chain, parts);
    chain.Submit();
    // Release all owned sources together.
    std::vector<uint32_t> released;
    for (size_t k = 0; k < joining.size(); ++k) {
        const auto &[cook, node, sources] = joining[k];
        auto &output = cook->Values[cook->Plan->SocketFirst[node] + InputCount[KindOf<Join>]];
        auto consumed = std::span{sources};
        if (joined[k] == InvalidOffset) {
            Fail(r, *cook, node, NodeFault::Unavailable);
            output = sources.front();
            consumed = consumed.subspan(1);
        } else output.Record = cook->Created.emplace_back(joined[k]);
        for (const auto &source : consumed) {
            if (source.Borrowed()) continue;
            released.push_back(source.Record);
            Disown(*cook, source.Record);
        }
    }
    meshes.Release(released);
    joining.clear();
}

struct BooleanNode {
    struct Operand {
        uint32_t Record;
        mat4 ToFirst;
    };
    GraphCook *Cook;
    uint32_t Node;
    SocketValue In;
    BooleanOperation Operation;
    uint32_t Current;
    TopologyOutputs Outputs;
    std::vector<Operand> Operands{};
    bool Linked{};
    std::optional<NodeFault> Fault{};
};
// Apply operands in order and batch the same operand index across nodes.
void RunBooleans(state::Registry &r, CookRound &round, std::vector<BooleanNode> &booleans) {
    if (booleans.empty()) return;
    SubmitRound(r, round);
    auto &meshes = r.Resources.get<MeshStore>();
    const auto combine = [](BooleanNode &boolean, std::optional<uint32_t> combined) {
        if (!combined) {
            if (!boolean.Fault) boolean.Fault = NodeFault::Empty;
            return;
        }
        boolean.Cook->Created.push_back(*combined);
        boolean.Current = *combined;
    };
    for (size_t k = 0u; std::ranges::any_of(booleans, [k](const BooleanNode &boolean) { return k < boolean.Operands.size(); }); ++k) {
        std::vector<MeshTopologyTask> tasks;
        std::vector<BooleanNode *> tasked;
        for (auto &boolean : booleans) {
            if (k >= boolean.Operands.size()) continue;
            const auto [second, to_first] = boolean.Operands[k];
            if (boolean.Fault || boolean.In.Record == InvalidOffset || second == InvalidOffset) continue;
            boolean.Linked = true;
            const auto rotation = ToMat3(to_first);
            if (Determinant(rotation) <= 0.f) {
                boolean.Fault = NodeFault::Parameter;
                continue;
            }
            const Mesh first_mesh{meshes, boolean.Current}, second_mesh{meshes, second};
            if (auto task = BooleanTask(first_mesh, second_mesh, boolean.Operation, rotation, vec3(to_first[3]))) {
                task->NodeOutputs = boolean.Outputs;
                tasks.push_back(std::move(*task));
                tasked.push_back(&boolean);
            } else if (first_mesh.FaceCount() && second_mesh.FaceCount() && !first_mesh.HasClosedSurface() && !second_mesh.HasClosedSurface()) {
                // Combine open regions in the first operand's plane.
                const auto fill = boolean.Operation == BooleanOperation::Union ? RegionFill::Union : boolean.Operation == BooleanOperation::Difference ? RegionFill::Difference :
                                                                                                                                                         RegionFill::Intersection;
                const auto plane = *FacePlane(r, first_mesh);
                const auto loops = RegionLoops(r, std::array{RegionTask{plane, {RegionOperand{.Record = boolean.Current}, RegionOperand{.Record = second, .Rotation = rotation, .Translation = vec3(to_first[3])}}, fill}}).front();
                if (!loops) boolean.Fault = NodeFault::NotCoplanar;
                combine(boolean, loops && !loops->empty() ? std::optional{CreateShadedMesh(r, {.Data = RegionData(plane, *loops)})} : std::nullopt);
            } else {
                boolean.Fault = NodeFault::NotClosed;
            }
        }
        if (tasks.empty()) continue;
        for (uint32_t i = 0u; const auto combined : ExecuteGeometryBooleans(r, tasks)) combine(*tasked[i++], combined);
    }
    for (auto &boolean : booleans) {
        auto &output = boolean.Cook->Values[boolean.Cook->Plan->SocketFirst[boolean.Node] + InputCount[KindOf<Boolean>]];
        if (boolean.Linked && !boolean.Fault) {
            output.Record = boolean.Current;
        } else {
            if (boolean.Linked) Fail(r, *boolean.Cook, boolean.Node, *boolean.Fault);
            output = boolean.In;
        }
    }
    booleans.clear();
}

struct MinkowskiNode {
    GraphCook *Cook;
    uint32_t Node;
    SocketValue In;
    uint32_t Second;
    MinkowskiOperation Operation;
};
void RunMinkowskis(state::Registry &r, CookRound &round, std::vector<MinkowskiNode> &minkowskis) {
    if (minkowskis.empty()) return;
    SubmitRound(r, round);
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto linked = [](const MinkowskiNode &node) { return node.In.Record != InvalidOffset && node.Second != InvalidOffset; };
    // Sweep closed operands as solids and open operands as planar regions.
    const auto paired = minkowskis | std::views::transform([&](const MinkowskiNode &node) {
                            if (!linked(node)) return false;
                            const Mesh first{meshes, node.In.Record}, second{meshes, node.Second};
                            return first.FaceCount() && second.FaceCount() && first.HasClosedSurface() == second.HasClosedSurface();
                        }) |
        std::ranges::to<std::vector>();
    std::vector<MinkowskiTask> tasks;
    for (uint32_t i = 0u; i < minkowskis.size(); ++i) {
        if (paired[i]) tasks.push_back({minkowskis[i].In.Record, minkowskis[i].Second, minkowskis[i].Operation});
    }
    const auto swept = MinkowskiRecords(r, tasks);
    for (uint32_t i = 0u, k = 0u; i < minkowskis.size(); ++i) {
        auto &node = minkowskis[i];
        auto &output = node.Cook->Values[node.Cook->Plan->SocketFirst[node.Node] + InputCount[KindOf<Minkowski>]];
        const auto record = paired[i] ? swept[k++] : std::nullopt;
        if (record) {
            node.Cook->Created.push_back(*record);
            output.Record = *record;
        } else {
            if (linked(node)) Fail(r, *node.Cook, node.Node, paired[i] ? NodeFault::Empty : NodeFault::NotClosed);
            output = node.In;
        }
    }
    minkowskis.clear();
}

struct GeneratedNode {
    GraphCook *Cook;
    uint32_t Node;
    MeshSource Source;
    uint16_t Output{}; // Index of the record output that receives the mesh
};

ImageValue InputImage(const state::Registry &r, const GraphCook &cook, uint32_t node, uint32_t slot, const ImageRead &read = {}) {
    const auto &link = cook.Plan->Inputs[cook.Plan->InputFirst[node] + slot];
    return ImageOf(r, *cook.Plan, cook.Values, {link.FromNode, link.FromSocket, read});
}
ImageValue InputImage(const state::Registry &r, const GraphCook &cook, uint32_t node, const Op &op, std::string_view name) {
    const auto socket = InputSocket(*DefinitionOf(op.Node), name);
    const auto *read = ImageInputOf(r, op, name);
    return socket ? InputImage(r, cook, node, *socket, read ? *read : ImageRead{}) : NoImage;
}
// Four linear floats per texel, top row first, filled at the round's next submission.
// A recycled workspace clears only the used size, so set it to keep these floats from the buffer's next user.
mtl::Buffer RecordTexels(state::Registry &r, const GraphCook &cook, CookRound &round, const ImageValue &image, mtl::Extent2D grid) {
    const auto bytes = size_t(grid.Width) * grid.Height * 4u * sizeof(float);
    mtl::Buffer texels{round.Buffers, bytes, mtl::BufferLifetime::Workspace};
    texels.SetUsedSize(bytes);
    auto &drivers = ops::GetDrivers(r);
    const auto &compiled = ops::CompileShared(drivers, {.Nodes = {ImageLookup(mx::Type::Color4, 0u)}, .Outputs = {{0u, 0u}}}, ops::Domain::Uv);
    ops::LinkCompiled(drivers);
    ops::RecordGrid(ChainOf(round), drivers, compiled, {}, std::array{image.Texture}, {grid.Width, grid.Height, 0u}, {texels.Slot, 0u}, cook.Ops.Pass.Frame, cook.Ops.Pass.Time);
    return texels;
}
// Repeat the first of fewer than three components in place as gray.
std::span<const float> FloatsOf(const mtl::Buffer &texels, uint32_t components = 4u) {
    const auto floats = texels.GetMutableSpan<float>();
    for (size_t at = 0u; components < 3u && at < floats.size(); at += 4u) floats[at + 1u] = floats[at + 2u] = floats[at];
    return floats;
}

std::vector<std::byte> ShownBytes(std::span<const float> linear, bool opaque = true) {
    std::vector<std::byte> shown(linear.size());
    for (size_t i = 0u; i < shown.size(); ++i) shown[i] = std::byte(ChannelByte(opaque && i % 4u == 3u ? 1.f : linear[i], i % 4u != 3u));
    return shown;
}
mtl::Extent2D PictureExtent(const ImageValue &image) {
    constexpr uint32_t LongestSide{1024u};
    const float scale = std::min(1.f, float(LongestSide) / float(std::max(image.Width, image.Height)));
    return {std::max(1u, uint32_t(std::round(float(image.Width) * scale))), std::max(1u, uint32_t(std::round(float(image.Height) * scale)))};
}
std::vector<std::byte> PictureOf(state::Registry &r, const GraphCook &cook, CookRound &round, const ImageValue &image, mtl::Extent2D grid, bool opaque = true) {
    const auto read = RecordTexels(r, cook, round, image, grid);
    SubmitRound(r, round);
    return ShownBytes(FloatsOf(read, image.Components), opaque || image.Components < 4u);
}

// Empty while the op lacks an input or the result is pending
std::expected<std::filesystem::path, NodeFault> OpResultFile(state::Registry &r, const GraphCook &cook, uint32_t node, CookRound &round, const Op &op, const ImageValue &input) {
    const auto &plan = *cook.Plan;
    const auto requester = HolderOf(plan, node);
    DropModelRequest(r, requester);
    const auto &definition = *DefinitionOf(op.Node);
    const auto declaration = cook.Ops.Layout.Nodes[node].Declaration;
    if (!declaration) return {};
    std::string prompt;
    const auto &link = plan.Inputs[plan.InputFirst[node] + *InputSocket(definition, "prompt")];
    if (link.FromNode == NoNode) {
        const auto *own = link.Text ? &*link.Text : TextInputOf(r, op, "prompt");
        prompt = own ? std::string_view{*own} : TextOf(op, "prompt", *declaration);
    } else if (const auto &value = cook.Values[plan.SocketFirst[link.FromNode] + link.FromSocket]; value.Type == DataType::String) prompt = cook.Ops.Texts[value.Text];
    const auto seed_socket = InputSocket(definition, "seed");
    const auto seed_words = seed_socket ? SingleOf(r, plan, cook.Values, cook.Ops, node, *seed_socket) : AttributeValue{};
    const bool reads_image = InputSocket(definition, "in").has_value();
    if (prompt.empty() || !seed_words || (reads_image && !input.Texture.Texture)) return {};

    const auto seed = std::bit_cast<int32_t>((*seed_words)[0]);
    // An op named `{input}2{output}` runs the model of that name, and a verb op runs `image-{verb}`.
    const auto model = op.Node.contains('2') ? op.Node : std::format("image-{}", op.Node);
    const bool answers = op.Node.ends_with("2text"), masks = op.Node == "image2mask";
    const uint32_t side = masks ? ml::MaskImageSide : ml::TextImageSide;
    const auto grid = answers && reads_image ? PictureExtent(input) : mtl::Extent2D{side, side};
    auto picture = reads_image ? PictureOf(r, cook, round, input, grid) : std::vector<std::byte>{};
    ModelResults::Request request;
    if (answers) request = AnswerRequest(model, std::move(prompt), seed, std::move(picture), grid);
    else {
        const auto name = ModelResultName(model, IdentityOf(masks ? "" : std::format("{}\n", seed), prompt, reads_image ? "\n" : "", picture), ".png");
        request = {name, [model, prompt = std::move(prompt), seed, picture = std::move(picture), masks](const std::filesystem::path &file) {
            std::vector<std::byte> drawn;
            std::vector<float> mask(size_t(ml::MaskSide) * ml::MaskSide);
            if (!masks) drawn = ml::TextImage(model, prompt, seed, picture);
            else if (ml::ImageMask(prompt, picture, mask)) {
                for (const float value : mask) {
                    const std::byte gray{ChannelByte(value, false)};
                    drawn.insert(drawn.end(), {gray, gray, gray, std::byte{255}});
                }
            }
            const uint32_t made = masks ? ml::MaskSide : ml::TextImageSide;
            const auto encoded = drawn.empty() ? std::unexpected{std::string{}} : EncodeImagePngRgba8(drawn, made, made, model);
            return encoded && WriteValues(file, *encoded);
        }};
    }
    const auto held = HeldModelResult(r, requester, std::move(request), model);
    if (!held) return std::unexpected{NodeFault::Model};
    return *held;
}

SocketValue SocketValueOf(const ImageValue &image) { return image.Texture.Texture ? SocketValue{.Type = DataType::Image, .Image = image} : SocketValue{}; }
std::expected<SocketValue, NodeFault> ModelOpNode(state::Registry &r, GraphCook &cook, uint32_t node, CookRound &round) {
    const auto &record = cook.Plan->Nodes[node];
    const auto &op = Authored(r, record).get<const Op>(record.Entity);
    const auto holder = HolderOf(r, *cook.Plan, node, cook.Ops);
    const auto text_value = [&](const std::string &text) {
        cook.Ops.Texts.push_back(text);
        return SocketValue{.Type = DataType::String, .Text = uint32_t(cook.Ops.Texts.size() - 1u)};
    };
    if (const auto held = HeldImage(r, holder)) return SocketValueOf(*held);
    auto &images = CurrentImages(r).Images;
    if (const auto held = images.find(holder.Key); holder.Reuses && held != images.end() && held->second.Text) return text_value(*held->second.Text);
    HoldNone(r, holder);
    const auto store = [&](mtl::Extent2D size, uint32_t components, std::vector<float> texels, bool gray = false) {
        const size_t count = size_t(size.Width) * size.Height, stride = ops::TexelStride(components), held = texels.size() / count;
        for (size_t t = 1u; held > stride && t < count; ++t) std::copy_n(&texels[held * t], stride, &texels[stride * t]);
        const auto record_texels = [&](mtl::ComputeChain &, SlotOffset output) { round.TexelPages.back().Update(std::as_bytes(std::span{texels}.first(count * stride)), uint64_t(output.Offset) * sizeof(float)); };
        return SocketValueOf(StoreImage(r, round, holder, size.Width, size.Height, components, cook.Transient, record_texels, gray));
    };
    const auto input = InputImage(r, cook, node, op, "in");
    if (op.Node == "documentimage") return SocketValueOf(input);
    std::vector<float> mask;
    if (TakesModelResult(op.Node)) {
        const auto file = OpResultFile(r, cook, node, round, op, input);
        if (!file) return std::unexpected{file.error()};
        if (file->empty()) return SocketValue{};
        if (op.Node.ends_with("2text")) {
            const auto text = ::File::ReadAsString(*file);
            if (!text) return std::unexpected{NodeFault::Model};
            if (holder.Keeps) images[holder.Key].Text = *text;
            return text_value(*text);
        }
        const auto decoded = ::File::Read(*file).and_then([&](const auto &encoded) { return DecodeImageRgba8(encoded, op.Node); });
        if (!decoded) return std::unexpected{NodeFault::Model};
        const mtl::Extent2D size{decoded->Width, decoded->Height};
        if (op.Node != "image2mask") return store(size, 4u, LinearFloats(decoded->Pixels));
        for (size_t at = 0u; at < decoded->Pixels.size(); at += 4u) mask.push_back(float(decoded->Pixels[at]) / 255.f);
        mask = mtl::Resampled(mask, size, {input.Width, input.Height});
    }
    if (!input.Texture.Texture) return SocketValue{};

    const auto *estimator = std::ranges::find(ml::Estimators, op.Node, &ml::Estimator::Node);
    const bool estimates = estimator != std::end(ml::Estimators), denoises = op.Node == "denoise", enlarges = op.Node == "upscale";
    if (estimates && !ml::Installed(estimator->Model)) return std::unexpected{NodeFault::Model};
    uint32_t scale{1u};
    if (enlarges) {
        constexpr uint32_t LongestSide{8192u};
        const auto words = cook.Ops.Layout.Nodes[node].Declaration ? SingleOf(r, *cook.Plan, cook.Values, cook.Ops, node, *InputSocket(*DefinitionOf(op.Node), "scale")) : std::nullopt;
        if (!words) return SocketValue{};
        scale = uint32_t(std::clamp(std::bit_cast<int32_t>((*words)[0]), 2, 4));
        if (std::max(input.Width, input.Height) * scale > LongestSide) return std::unexpected{NodeFault::Parameter};
    }
    const mtl::Extent2D extent{input.Width, input.Height}, grid = estimates ? ml::NearestExtent(estimator->Extents, extent) : extent;
    const auto record_texels = [&](const ImageValue &image) { return image.Texture.Texture ? std::optional{RecordTexels(r, cook, round, image, grid)} : std::nullopt; };
    const auto read = record_texels(input), albedo = record_texels(InputImage(r, cook, node, op, "albedo")), normal = record_texels(InputImage(r, cook, node, op, "normal"));
    SubmitRound(r, round);
    auto components = input.Components;
    const auto linear = denoises || enlarges ? FloatsOf(*read) : FloatsOf(*read, std::exchange(components, 4u));
    const auto count = linear.size() / 4u;
    std::vector<float> texels(linear.size());
    bool made = true;
    if (estimates) {
        components = estimator->Components;
        texels.resize(count * components);
        made = ml::EstimateImage(op.Node, linear, grid, texels);
    } else if (denoises) {
        const auto guide = [](const std::optional<mtl::Buffer> &buffer) { return buffer ? FloatsOf(*buffer) : std::span<const float>{}; };
        made = ml::DenoiseImage(linear, grid, guide(albedo), guide(normal), texels);
    } else if (enlarges) {
        if constexpr (ml::ModelNodesBuilt) texels = mtl::Upscaled(r.Resources.get<mtl::LibraryCache>().Ctx, linear, grid, scale);
        made = ml::ModelNodesBuilt && !texels.empty();
    } else {
        if (mask.empty()) {
            mask.resize(count);
            made = ml::SubjectMask(ShownBytes(linear), grid, mask);
        }
        std::ranges::copy(linear, texels.begin());
        for (size_t t = 0u; t < count; ++t) texels[4u * t + 3u] = mask[t];
    }
    if (!made) return std::unexpected{NodeFault::Model};
    // The second component of a depth is its confidence, so show only the first.
    return store({grid.Width * scale, grid.Height * scale}, components, std::move(texels), estimates && components == 2u);
}

struct LevelSetNode {
    GraphCook *Cook;
    uint32_t Node;
    Lattice Grid;
};
// Evaluate fields on shaded lattices and march them in a separate topology batch.
void RunLevelSets(state::Registry &r, CookRound &round, std::vector<LevelSetNode> &levelsets, Step &step) {
    if (levelsets.empty()) return;
    const auto grids = CreateUnshaded(r, round, levelsets | std::views::transform([](const LevelSetNode &node) { return MeshSource{.Data = MeshData{node.Grid.Points()}}; }) | std::ranges::to<std::vector>());
    SubmitRound(r, round);
    for (uint32_t i = 0u; i < levelsets.size(); ++i) {
        auto &[cook, node, grid] = levelsets[i];
        cook->Created.push_back(grids[i]);
        RunNode(r, *cook->Plan, cook->Values, node, grids[i], cook->Ops, cook->Mode == RunMode::Publish ? RunMode::Publish : RunMode::Transient, round, step, [&r, cook, node, grid = grids[i]](const Outcome &marched) {
            if (!marched || *marched == grid) return Fail(r, *cook, node, marched ? NodeFault::Empty : marched.error());
            ReleasePrefixed(r.Resources.get<MeshStore>(), *marched, TemporaryPrefix);
            cook->Values[cook->Plan->SocketFirst[node] + InputCount[KindOf<LevelSet>]].Record = cook->Created.emplace_back(*marched);
        });
        SubmitPastBudget(r, round);
    }
    RunStep(r, round, step);
    levelsets.clear();
}

struct RealizingNode {
    GraphCook *Cook;
    uint32_t Node;
    SocketValue In;
};
void RunRealizes(state::Registry &r, CookRound &round, std::vector<RealizingNode> &realizing) {
    if (realizing.empty()) return;
    SubmitRound(r, round);
    auto &meshes = r.Resources.get<MeshStore>();
    const auto instanced = [](const RealizingNode &node) { return node.In.Record != InvalidOffset && node.In.Instance != InvalidOffset; };
    std::vector<Instancing> instancings;
    for (const auto &node : realizing) {
        if (instanced(node)) instancings.push_back({node.In.Record, node.In.Instance});
    }
    const auto realized = Realize(r, instancings);
    for (uint32_t k = 0u; auto &realize : realizing) {
        auto &[cook, node, in] = realize;
        const auto record = instanced(realize) ? realized[k++] : std::nullopt;
        if (record) {
            Consume(meshes, *cook, in);
            // Release the instance record after its last instance-list reader is removed.
            if (cook->Remaining[SlotOf(*cook->Plan, node, 0u)] == 0u) Consume(meshes, *cook, {.MeshEntity = in.MeshEntity, .Record = in.Instance});
            cook->Created.push_back(*record);
        }
        cook->Values[cook->Plan->SocketFirst[node] + 1u].Record = record.value_or(in.Record);
    }
    realizing.clear();
}

void RunGenerated(state::Registry &r, CookRound &round, std::vector<GeneratedNode> &generated) {
    const auto created = CreateUnshaded(r, round, generated | std::views::transform([](GeneratedNode &node) { return std::move(node.Source); }) | std::ranges::to<std::vector>());
    for (size_t i = 0u; i < created.size(); ++i) {
        auto &[cook, node, _, output] = generated[i];
        cook->Values[cook->Plan->SocketFirst[node] + InputCount[cook->Plan->Nodes[node].Kind] + output].Record = cook->Created.emplace_back(created[i]);
        if (output == 0u) WriteGeneratedOutputs(r, *cook->Plan, cook->Values, node, created[i], cook->Ops.Pass.SampleTime);
    }
    generated.clear();
}

struct StepWork {
    Step Nodes;
    std::vector<JoiningNode> Joins;
    std::vector<BooleanNode> Booleans;
    std::vector<MinkowskiNode> Minkowskis;
    std::vector<LevelSetNode> LevelSets;
    std::vector<RealizingNode> Realizes;
    std::vector<GeneratedNode> Generated;
};
// After round completion, batch record creation by kind in StepWork order.
void RunMaking(state::Registry &r, CookRound &round, StepWork &step) {
    RunJoins(r, round, step.Joins);
    RunBooleans(r, round, step.Booleans);
    RunMinkowskis(r, round, step.Minkowskis);
    RunLevelSets(r, round, step.LevelSets, step.Nodes);
    RunRealizes(r, round, step.Realizes);
    if (round.Pending) round.Pending->RecordLanes();
    RunGenerated(r, round, step.Generated);
}

// One camera per vertex, with the horizontal field of view unset.
std::expected<std::vector<ml::ImageCamera>, NodeFault> CamerasOf(state::Registry &r, CookRound &round, uint32_t record) {
    std::vector<ml::ImageCamera> cameras;
    if (record == InvalidOffset) return cameras;
    // Submit the record's edits before reading its vertices.
    SubmitRound(r, round);
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto turn = meshes.FindAttribute(record, CameraRotation), field = meshes.FindAttribute(record, CameraFov);
    const auto on_vertices = [&](uint32_t attribute, AttributeType type) { return attribute != InvalidOffset && meshes.GetAttribute(attribute).Domain == AttributeDomain::Vertex && meshes.GetAttribute(attribute).Type == type; };
    if (!on_vertices(turn, AttributeType::Vec4) || !on_vertices(field, AttributeType::Float)) return std::unexpected{NodeFault::Attribute};
    const Mesh mesh{meshes, record};
    const auto vertices = mesh.VertexValues();
    const auto turns = meshes.AttributeView<vec4>(turn);
    const auto fields = meshes.AttributeView<float>(field);
    for (const auto v : mesh.vertices()) cameras.push_back({vertices[*v].Position, quat{turns[*v]}, {fields[*v], 0.f}});
    return cameras;
}

// Record images, clones and Source copies on the round and defer new output records to the step's per-kind batches.
void RunGraphNode(state::Registry &r, GraphCook &cook, uint32_t node, CookRound &round, StepWork &step) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto &plan = *cook.Plan;
    auto &values = cook.Values;
    const bool publish = cook.Mode == RunMode::Publish;
    const auto &[entity, kind, parent, in_builtin_subgraph] = plan.Nodes[node];
    const auto &at = Authored(r, plan.Nodes[node]);
    const auto first = plan.SocketFirst[node];
    const auto &reached = plan.Demanded;
    if (kind == KindOf<Op> && reached[node] && IsFilterOp(r, plan, node)) {
        ResetFaults(r, cook.Ops, plan, std::array{node});
        const auto output = ImageSocket(r, plan, node);
        const auto made = at.get<const Op>(entity).Node == "blur" ? FilterNode(r, plan, values, node, cook.Ops, round, cook.Transient).transform(SocketValueOf) : ModelOpNode(r, cook, node, round);
        // Without a filter image, pass through the scalar or read the input field directly.
        if (made && made->Type != DataType::Geometry) values[first + output] = *made;
        else if (NodeSockets(plan, node)[output].Varies && NodeSockets(plan, node)[output].Types != TypeBit(DataType::String)) cook.Ops.Unheld.push_back(node);
        if (!made && publish) Keep(r, PathOf(plan, node), NodeError{made.error()});
    }
    if (kind == KindOf<Op>) return;
    const auto occurrence = PathOf(plan, node);
    const auto fail = [&r, &cook, node](NodeFault fault) { Fail(r, cook, node, fault); };
    if (!reached[node]) return;
    if (publish) Drop<NodeError>(r, occurrence);
    const auto take_input = [&] {
        const auto taken = Take(r, cook, round, node, 0u);
        if (ReadsEditorSelection(r, plan, node)) SubmitRound(r, round);
        return taken;
    };
    if (kind == KindOf<Bake>) {
        const auto in = take_input();
        auto &output = values[first + InputCount[kind]];
        output = {.Type = DataType::Image, .Image = NoImage};
        if (in.Record == InvalidOffset) return;
        if (const auto image = BakeNode(r, plan, values, node, in.Record, cook.Ops, round, cook.Transient)) output.Image = *image;
        else fail(image.error());
        return;
    }
    if (kind == KindOf<GeometryCache>) {
        if (!r.all_of<CacheLink>(entity)) return fail(NodeFault::NoMesh);
        auto &pass = cook.Ops.Pass;
        auto prepared = pass.Samples.extract(entity);
        auto result = prepared ? std::expected<CacheSample, std::string>{std::move(prepared.mapped())} :
                                 ReadCache(r, entity, pass.Frame, pass.Shutter ? std::optional{pass.Shutter->BaseFrame} : std::nullopt);
        if (!result) return fail(NodeFault::NoMesh);
        auto &sample = *result;
        cook.SourceIds = std::move(sample.Ids);
        step.Generated.push_back({&cook, node, std::move(sample.Source)});
        return;
    }
    if (kind == KindOf<Source>) {
        // Borrow the source record while its state is pending.
        const auto &source = at.get<const SourceState>(entity);
        if (source.State == store::Hash128{} && source.StoreId != InvalidOffset && meshes.TryGet(source.StoreId)) values[first] = {.MeshEntity = cook.Mesh, .Record = source.StoreId};
        else if (const auto materialized = MaterializeSource(r, source, round)) values[first].Record = cook.Created.emplace_back(*materialized);
        else fail(NodeFault::NoMesh);
        return;
    }
    if (kind == KindOf<ObjectInfo>) {
        const auto object = at.get<const ObjectInfo>(entity).Object;
        const auto *geometry = r.valid(object) ? r.try_get<const ObjectGeometry>(object) : nullptr;
        const auto read_mesh = geometry && geometry->Entity != cook.Mesh && DrawsMesh(r, geometry->Entity) ? geometry->Entity : state::Null;
        const auto &records = cook.Ops.Pass.Records;
        const auto held = records.find(read_mesh);
        if (read_mesh != state::Null) values[first] = {.MeshEntity = read_mesh, .Object = object, .Record = held != records.end() ? held->second : *DrawnStoreId(r, read_mesh)};
        else fail(NodeFault::NoMesh);
        return;
    }
    if (auto source = GeneratedSourceOf(r, cook.Mesh, plan, values, node, cook.Ops.Pass.SampleTime)) {
        step.Generated.push_back({&cook, node, std::move(*source)});
        return;
    }
    const auto requester = HolderOf(plan, node);
    if (KindSpecs[kind].Model) DropModelRequest(r, requester);
    if (kind == KindOf<MeshFromImage>) {
        const auto image = InputImage(r, cook, node, 0u);
        if (!image.Texture.Texture) return;
        // Keep a fourth component as opacity, which cuts out the object.
        const auto size = PictureExtent(image);
        auto picture = PictureOf(r, cook, round, image, size, false);
        const auto seed = Parameters<MeshFromImage>(r, plan, values, node).Seed;
        // File layout: the counts of vertices, indices and vertices with metallic and roughness, then positions, colors, indices, metallic and roughness.
        ModelResults::Request request{ModelResultName("image2mesh", IdentityOf(picture, std::format("\n{}x{}\n{}", size.Width, size.Height, seed)), ".mesh"), [picture = std::move(picture), size, seed](const std::filesystem::path &file) {
            const auto mesh = ml::ObjectMesh(picture, size, seed);
            if (!mesh) return false;
            const uint32_t counts[]{uint32_t(mesh->Positions.size() / 3u), uint32_t(mesh->Indices.size()), uint32_t(mesh->Metallic.size())};
            return WriteValues(file, IdentityOf(counts, mesh->Positions, mesh->Colors, mesh->Indices, mesh->Metallic, mesh->Roughness));
        }};
        const auto held = HeldModelResult(r, requester, std::move(request), "image2mesh");
        if (held && held->empty()) return;
        const auto bytes = held ? ::File::Read(*held).value_or({}) : std::vector<std::byte>{};
        std::array<uint32_t, 3> counts{};
        std::memcpy(counts.data(), bytes.data(), std::min(bytes.size(), sizeof counts));
        const auto [vertices, indices, surfaces] = counts;
        if (bytes.size() != sizeof counts + (6u * size_t(vertices) + indices + 2u * size_t(surfaces)) * sizeof(float) || (surfaces && surfaces != vertices)) return fail(NodeFault::Model);
        auto rest = std::span{bytes}.subspan(sizeof counts);
        auto source = ColoredSource({TakeValues<float>(rest, 3u * vertices), TakeValues<float>(rest, 3u * vertices), TakeValues<uint32_t>(rest, indices)});
        for (const auto *name : {"metallic", "roughness"}) {
            if (surfaces) AddValues(source, name, AttributeType::Float, TakeValues<float>(rest, surfaces));
        }
        step.Generated.push_back({&cook, node, std::move(source)});
        return;
    }
    if (kind == KindOf<SceneFromImages>) {
        std::vector<ImageValue> images;
        for (auto slot = MultiInput[kind]; slot < InputsOf(plan, node); slot = NextMultiSlot(kind, slot)) {
            if (const auto image = InputImage(r, cook, node, slot); image.Texture.Texture) images.push_back(image);
        }
        auto cameras = CamerasOf(r, round, Take(r, cook, round, node, 1u).Record);
        if (images.empty()) return;
        if (!cameras) return fail(cameras.error());
        // Known cameras must number one per image, and a scene in metres takes a single image.
        const bool metres = Parameters<SceneFromImages>(r, plan, values, node).Metres;
        const auto views = uint32_t(images.size());
        if (views > (metres ? 1u : ml::SceneViews) || (!cameras->empty() && cameras->size() != views)) return fail(NodeFault::Parameter);
        const auto grid = ml::NearestExtent(metres ? ml::NormalExtents : ml::DepthExtents, {images.front().Width, images.front().Height});
        std::vector<mtl::Buffer> read;
        for (const auto &image : images) read.push_back(RecordTexels(r, cook, round, image, grid));
        SubmitRound(r, round);
        auto pictures = std::make_shared<std::vector<float>>();
        for (uint32_t view = 0u; view < views; ++view) pictures->append_range(FloatsOf(read[view], images[view].Components));
        // The horizontal field of view follows the image's own aspect, which the grid may not keep.
        for (size_t view = 0u; view < cameras->size(); ++view) (*cameras)[view].Fov.y = ml::FovAcross((*cameras)[view].Fov.x, float(images[view].Width) / float(images[view].Height));
        auto known = ml::ModelCameras(*cameras);
        const auto floats = ml::SceneEstimateFloats(grid, views);
        ModelResults::Request request{ModelResultName("image2scene", IdentityOf(*pictures, known, std::format("\n{}x{}{}", grid.Width, grid.Height, metres ? "\nmetres" : "")), ".scene"), [pictures, grid, views, known = std::move(known), metres, floats](const std::filesystem::path &file) {
            std::vector<float> estimate(floats);
            return ml::SceneDepth(*pictures, grid, views, known, metres, estimate) && WriteValues(file, estimate);
        }};
        const auto held = HeldModelResult(r, requester, std::move(request), metres ? "image2normal" : "image2depth");
        if (held && held->empty()) return;
        const auto estimate = held ? ::File::Read(*held).value_or({}) : std::vector<std::byte>{};
        if (estimate.size() != floats * sizeof(float)) return fail(NodeFault::Model);
        // Known cameras are in scene space, and estimated cameras are in the frame of the first image's camera.
        auto made = ml::SceneSurfaces(*pictures, grid, {reinterpret_cast<const float *>(estimate.data()), floats}, *cameras);
        auto source = ColoredSource(made);
        source.Attrs.TexCoords0.emplace(std::move(made.Coordinates), AttributeDomain::Vertex);
        AddValues(source, "confidence", AttributeType::Float, made.Confidence);
        AddValues(source, "view", AttributeType::Int, made.View);
        step.Generated.push_back({&cook, node, std::move(source)});
        MeshSource points;
        std::vector<vec4> turns;
        std::vector<float> fields;
        for (const auto &[place, turn, fov] : *cameras) {
            points.Data.Positions.push_back(place);
            // Match the store's word order for rotations.
            turns.push_back(std::bit_cast<vec4>(turn));
            fields.push_back(fov.x);
        }
        AddValues(points, CameraRotation, AttributeType::Vec4, turns);
        AddValues(points, CameraFov, AttributeType::Float, fields);
        step.Generated.push_back({&cook, node, std::move(points), 1u});
        return;
    }
    const auto node_mode = publish || cook.Mode == RunMode::RebuildSurface ? cook.Mode : RunMode::Transient;
    if (kind == KindOf<LevelSet>) {
        const auto p = Parameters<LevelSet>(r, plan, values, node);
        const auto lattice = LatticeOver(p.Min, p.Max, p.EdgeLength);
        if (!lattice || lattice->Count() > (1u << 22u)) return fail(NodeFault::Parameter);
        step.LevelSets.push_back({&cook, node, *lattice});
        return;
    }
    const auto in = take_input();
    const auto input = in.Record;
    if (cook.Mode == RunMode::Handle && node == plan.ResultNode) {
        if (input != InvalidOffset) RunNode(r, plan, values, node, input, cook.Ops, RunMode::Handle, round, step.Nodes);
        cook.Stopped = true;
        return;
    }
    values[first + InputCount[kind]].Object = in.Object;
    if (KindSpecs[kind].Model) {
        const bool paints = kind == KindOf<Paint>, divides = kind == KindOf<Parts>;
        auto &output = values[first + InputCount[kind]];
        output = in;
        const auto image = paints ? InputImage(r, cook, node, 1u) : NoImage;
        if (input == InvalidOffset || (paints && !image.Texture.Texture)) return;
        if (meshes.Get(input).PointData.Count) return fail(NodeFault::NeedsMesh);
        SubmitRound(r, round);
        if (paints && !(meshes.Get(input).CornerAttributes & MeshAttributeBit_TexCoord0)) return fail(NodeFault::Attribute);
        auto faced = FacedMeshOf(Mesh{meshes, input}, paints);
        if (faced.Sizes.empty()) return;
        const auto size = PictureExtent(image);
        auto picture = paints ? PictureOf(r, cook, round, image, size, false) : std::vector<std::byte>{};
        const auto seed = paints ? Parameters<Paint>(r, plan, values, node).Seed : divides ? 0u : Parameters<QuadLayout>(r, plan, values, node).Seed;
        const auto identity = IdentityOf(faced, picture, paints ? std::format("\n{}x{}", size.Width, size.Height) : "", divides ? "" : std::format("\n{}", seed));
        // The edit of Parts reads its stored joins, and the action that stores a Paint result assigns the material.
        ModelResults::Request request{paints ? ModelResultName("mesh2texture", identity, ".glb") : divides ? ModelResultName("mesh2parts", identity, ".joins") : ModelResultName("mesh2quads", identity, ".ply"), [faced = std::move(faced), picture = std::move(picture), size, seed, paints, divides](const std::filesystem::path &file) {
            if (paints) return ml::WritePaintedMesh(faced, picture, size, seed, file);
            if (!divides) return ml::WriteMeshQuads(faced, seed, file);
            const auto joins = ml::MeshParts(faced);
            return joins && WriteValues(file, *joins);
        }};
        const auto held = HeldModelResult(r, requester, std::move(request), paints ? "image2mesh" : divides ? "mesh2parts" : "mesh2quads");
        if (!held) return fail(NodeFault::Model);
        if (kind == KindOf<QuadLayout>) {
            if (held->empty()) return;
            auto made = ReadMeshFile(*held);
            if (!made) return fail(NodeFault::Model);
            Consume(meshes, cook, in);
            output = {.Object = in.Object};
            step.Generated.push_back({&cook, node, {.Data = std::move(made->Mesh)}});
            return;
        }
        output = {.Object = in.Object};
    }
    if (kind == KindOf<Join>) {
        std::vector<SocketValue> sources;
        if (input != InvalidOffset) sources.push_back(in);
        for (uint16_t slot = InputCount[kind]; slot < InputsOf(plan, node); ++slot) {
            if (const auto next = Take(r, cook, round, node, slot); next.Record != InvalidOffset) sources.push_back(next);
        }
        if (sources.size() == 1u) values[first + InputCount[kind]] = sources.front();
        if (sources.size() > 1u) {
            values[first + InputCount[kind]].Object = sources.front().Object;
            step.Joins.push_back({&cook, node, std::move(sources)});
        }
        return;
    }
    if (kind == KindOf<Boolean>) {
        auto p = Parameters<Boolean>(r, plan, values, node);
        BooleanNode boolean{.Cook = &cook, .Node = node, .In = in, .Operation = p.Operation, .Current = input, .Outputs = OutputsOf(r, plan, values, node, Element::Face)};
        BooleanPlacement placement;
        for (auto slot = MultiInput[kind]; slot < InputsOf(plan, node); slot = NextMultiSlot(kind, slot)) {
            const auto second = Take(r, cook, round, node, slot);
            // Preserve the orientation of Mesh 2 when converting to Mesh 1 coordinates.
            const auto to_first = ToFirst(r, p.Space, second.Object);
            placement.Operands.push_back({second.Object, to_first});
            boolean.Operands.push_back({second.Record, to_first});
        }
        if (publish) Keep(r, occurrence, placement);
        step.Booleans.push_back(std::move(boolean));
        return;
    }
    if (kind == KindOf<Minkowski>) {
        step.Minkowskis.push_back({.Cook = &cook, .Node = node, .In = in, .Second = Take(r, cook, round, node, 1u).Record, .Operation = Parameters<Minkowski>(r, plan, values, node).Operation});
        return;
    }
    if (kind == KindOf<InstanceOnPoints>) {
        const auto instance = Take(r, cook, round, node, 1u);
        values[first + InputCount[kind]] = in;
        if (input == InvalidOffset) return;
        const auto subgraph = at.get<const InstanceOnPoints>(entity).Subgraph;
        if (subgraph != state::Null && !IsSceneSubgraph(r, subgraph)) return fail(NodeFault::Parameter);
        if (instance.Record == InvalidOffset && subgraph == state::Null) return fail(NodeFault::NoMesh);
        const auto place = [&output = values[first + InputCount[kind]], subgraph, instance, fail](const Outcome &placed) {
            if (!placed) return fail(placed.error());
            output.Type = DataType::Instances;
            output.Subgraph = subgraph;
            output.MeshEntity = instance.MeshEntity;
            output.Instance = instance.Record;
        };
        return RunNode(r, plan, values, node, input, cook.Ops, node_mode, round, step.Nodes, place);
    }
    if (kind == KindOf<RealizeInstances>) {
        if (in.Subgraph != state::Null) {
            fail(NodeFault::Parameter);
            values[first + 1u] = in;
            return;
        }
        step.Realizes.push_back({&cook, node, in});
        return;
    }
    values[first + InputCount[kind]].Record = input;
    if (input == InvalidOffset) return;
    RunNode(r, plan, values, node, input, cook.Ops, node_mode, round, step.Nodes, [&cook, output = first + InputCount[kind], input, fail](const Outcome &edited) {
        cook.Values[output].Record = edited.value_or(input);
        if (!edited) fail(edited.error());
        else if (*edited != input) cook.Created.push_back(*edited);
    });
}

struct GraphResult {
    uint32_t Record{InvalidOffset};
    std::optional<SocketValue> Published;
};
GraphResult ResultOf(state::Registry &r, GraphCook &cook, CookRound &round) {
    const auto &plan = *cook.Plan;
    if (cook.Mode == RunMode::Handle || !cook.ResultSocket) return {};
    const auto &value = cook.Values[plan.SocketFirst[plan.ResultNode] + *cook.ResultSocket];
    if (value.Record == InvalidOffset) return {};
    return {value.Borrowed() ? cook.Created.emplace_back(CloneOnRound(r, round, value.Record)) : value.Record, value.Type == DataType::Instances ? std::optional{value} : std::nullopt};
}
// Return results without publication for preview evaluations.
// Release unused new records before releasing replaced records.
std::vector<uint32_t> FinishGraphs(state::Registry &r, std::span<GraphCook> cooks, std::vector<GraphResult> results, std::vector<std::vector<Transform>> transforms) {
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<bool> owns(cooks.size());
    std::vector<uint32_t> released;
    const auto publishes = [](const GraphCook &cook) { return cook.Mode == RunMode::Publish && !cook.Root; };
    for (uint32_t i = 0u; i < cooks.size(); ++i) {
        auto &cook = cooks[i];
        auto &[result, published] = results[i];
        // New record IDs depend on earlier allocations.
        if (cook.Mode == RunMode::Publish) r.Resources.get<CookPass>().DependsOnEarlierCooks = true;
        // A frame read can request the generated prototype alongside its placement points.
        if (cook.Mode == RunMode::Transient && published) {
            const auto *owned = r.try_get<const GraphOwnedMesh>(cook.Mesh);
            auto &records = cook.Ops.Pass.Records;
            if (auto it = owned ? records.find(owned->MeshEntity) : records.end(); it != records.end()) {
                it->second = published->Instance;
                Disown(cook, published->Instance);
            }
        }
        if (publishes(cook)) {
            // Clone pending geometry for instances because the mesh draws the points.
            if (!transforms[i].empty() && published->MeshEntity == cook.Mesh) {
                published->MeshEntity = state::Null;
                published->Instance = CloneRecord(r, published->Instance);
            }
            owns[i] = !transforms[i].empty() && published->Subgraph == state::Null && published->MeshEntity == state::Null;
            if (owns[i]) Disown(cook, published->Instance);
            if (result == InvalidOffset) result = CreateShadedMesh(r, {});
            ReleasePrefixed(meshes, result, OutputPrefix);
        }
        Disown(cook, result);
        released.append_range(cook.Created);
    }
    meshes.Release(released);
    released.clear();
    for (uint32_t i = 0u; i < cooks.size(); ++i) {
        const auto &cook = cooks[i];
        const auto result = results[i].Record;
        if (!publishes(cook)) continue;
        CarryMaterials(meshes, cook.Prior, result);
        if (cook.Prior != InvalidOffset && cook.Prior != result && meshes.TryGet(cook.Prior)) {
            FinishPendingSourceStates(r, cook.Prior);
            released.push_back(cook.Prior);
        }
    }
    meshes.Release(released);
    for (uint32_t i = 0u; i < cooks.size(); ++i) {
        auto &cook = cooks[i];
        const auto &[result, published] = results[i];
        if (!publishes(cook)) continue;
        if (!PublishPreview(r, cook.Mesh)) {
            const auto owned = OwnMesh(r, cook.Mesh, owns[i] ? published->Instance : InvalidOffset);
            PublishPlacements(r, cook.Mesh, owns[i] ? owned : published ? published->MeshEntity :
                                                                          state::Null,
                              std::move(transforms[i]), published ? published->Subgraph : state::Null, std::move(cook.SourceIds));
        }
        PublishCooked(r, cook.Mesh, result, {}, false, true);
    }
    return results | std::views::transform(&GraphResult::Record) | std::ranges::to<std::vector>();
}

// Execute one node per graph per step and submit each round together.
std::vector<uint32_t> CookGraphs(state::Registry &r, CookRound &round, std::span<GraphCook> cooks) {
    std::vector<SingleWork> singles;
    for (auto &cook : cooks) {
        const auto &plan = *cook.Plan;
        auto [start, later, mismatched] = SinglesOf(r, plan, cook.Ops);
        cook.Later = std::move(later);
        singles.push_back({&plan, &cook.Values, &cook.Ops, std::move(start), std::move(mismatched)});
    }
    EvaluateSingles(r, singles);
    StepWork work{.Nodes{round.Buffers}};
    for (size_t step = 0u;; ++step) {
        // Evaluate deferred uniform values together after writing their input images.
        std::vector<SingleWork> later;
        for (auto &cook : cooks) {
            if (cook.Stopped || cook.Later.empty() || step >= cook.Plan->Order.size()) continue;
            const auto &plan = *cook.Plan;
            const auto node = plan.Order[step];
            if (plan.Demanded[node] && (plan.Nodes[node].Kind != KindOf<Op> || IsFilterOp(r, plan, node))) TakeLater(plan, cook.Values, cook.Ops, cook.Later, node, later);
        }
        if (!later.empty()) {
            SubmitRound(r, round);
            EvaluateSingles(r, later);
        }
        bool ran = false;
        for (auto &cook : cooks) {
            if (cook.Stopped || step >= cook.Plan->Order.size()) continue;
            ran = true;
            RunGraphNode(r, cook, cook.Plan->Order[step], round, work);
            SubmitPastBudget(r, round);
        }
        RunStep(r, round, work.Nodes);
        RunMaking(r, round, work);
        if (round.Unshaded || !round.Reset.empty()) SubmitRound(r, round);
        if (!ran) break;
    }
    auto results = cooks | std::views::transform([&](GraphCook &cook) { return ResultOf(r, cook, round); }) | std::ranges::to<std::vector>();
    SubmitRound(r, round);
    // Read placement transforms and source IDs in the same live order as their named attributes.
    const auto &store = r.Resources.get<const MeshStore>();
    std::vector<std::vector<Transform>> transforms(cooks.size());
    std::vector<uint32_t> points;
    for (uint32_t i = 0u; i < cooks.size(); ++i) {
        auto &cook = cooks[i];
        const auto id = results[i].Record;
        if (id == InvalidOffset) continue;
        if (auto *shutter = cook.Ops.Pass.Shutter; !cook.SourceIds.empty() && (shutter || (cook.Mode == RunMode::Publish && results[i].Published))) {
            const auto rows = store.VertexAttribute<int32_t>(id, CacheRow);
            auto source = std::exchange(cook.SourceIds, {});
            auto &ids = shutter ? shutter->Ids[cook.Mesh] : cook.SourceIds;
            if (!rows.Values.empty()) {
                const Mesh mesh{store, id};
                ids.reserve(mesh.VertexCount());
                for (auto v : mesh.vertices()) {
                    const auto row = uint32_t(rows[*v]) - 1u;
                    if (row >= source.size()) {
                        ids.clear();
                        break;
                    }
                    ids.push_back(source[row]);
                }
            }
        }
        if (cook.Mode != RunMode::Publish || !results[i].Published) continue;
        points.push_back(id);
        transforms[i] = ReadPlacements(Mesh{store, id});
    }
    FinishPlacementPoints(r, points);
    return FinishGraphs(r, cooks, std::move(results), std::move(transforms));
}

struct ChainBatch {
    explicit ChainBatch(mtl::BufferContext &buffers) : Round(buffers) {}
    CookRound Round;
    std::vector<ChainCook> Cooks;
    std::vector<GraphCook> Graphs;
};

// Publish the upstream result even when the chain changes its topology.
// Skip the path for an empty root.
void TakeRoot(state::Registry &r, PathRun &run, uint32_t record) {
    if (record == InvalidOffset) {
        record = CreateShadedMesh(r, {});
        // Keep the root fault and discard any previous input's result.
        Drop<NodeResult, NodeTopology, NodeHandle>(r, PathOf(*run.Plan, run.Path.front()));
        for (const auto node : std::span{run.Path}.subspan(1u)) Drop<NodeError, NodeResult, NodeTopology, NodeHandle>(r, PathOf(*run.Plan, node));
        run.First = run.Path.size();
        run.Faulted = true;
    }
    CarryMaterials(r.Resources.get<MeshStore>(), run.Replaced, record);
    run.Record = record;
    run.Start = InvalidOffset;
}

void TakeImages(const state::Registry &r, ChainCook &cook, const GraphCook &graph) {
    const auto &plan = *graph.Plan;
    auto &values = cook.Run.Values;
    values.resize(plan.SocketFirst.back());
    for (const auto node : cook.Images) {
        const auto socket = plan.SocketFirst[node] + ImageSocket(r, plan, node);
        values[socket] = graph.Values[socket];
    }
    for (const auto node : graph.Ops.Unheld) {
        if (std::ranges::contains(cook.Images, node)) cook.Ops.Unheld.push_back(node);
    }
}

void CookBatch(state::Registry &r, ChainBatch &batch) {
    const auto graphs = batch.Graphs.size();
    for (auto &cook : batch.Cooks) {
        if (!cook.Graph) continue;
        std::vector<bool> on_path(cook.Graph->Nodes.size());
        for (const auto node : cook.Prefix) on_path[node] = true;
        auto &graph = batch.Graphs.emplace_back(StartGraph(r, cook.Run.Mesh, *cook.Graph, cook.Ops, RunMode::Publish, std::move(on_path)));
        graph.Root = true;
    }
    const auto results = batch.Graphs.empty() ? std::vector<uint32_t>{} : CookGraphs(r, batch.Round, batch.Graphs);
    for (auto k = graphs; auto &cook : batch.Cooks) {
        if (!cook.Graph) continue;
        if (cook.Rooted) TakeRoot(r, cook.Run, results[k]);
        TakeImages(r, cook, batch.Graphs[k++]);
    }
    batch.Graphs.clear();
    CookChains(r, batch.Round, batch.Cooks);
    batch.Cooks.clear();
}

// Edit chained display paths in place and evaluate other graphs into new records.
// Return an empty record without a display result and clear unused faults and placements.
// Finish the batch before cooking a mesh that reads other meshes.
uint32_t Evaluate(state::Registry &r, state::Entity mesh_entity, const CookPlan &plan, OpPass &pass, const std::vector<bool> &changed, RunMode mode = RunMode::Publish, ChainBatch *batch = nullptr) {
    auto &meshes = r.Resources.get<MeshStore>();
    const bool publish = mode == RunMode::Publish;
    const auto op_cook = [&] {
        const auto *block = r.try_get<const OpValueBlock>(mesh_entity);
        const auto shape = HasOps(plan) ? ShapeIn(pass, r, mesh_entity, plan) : NoNode;
        return OpCook{pass, mesh_entity, shape, LayoutIn(pass, r, mesh_entity, plan), {r.Resources.get<const GpuBuffers>().OpValues.Buffer.Slot, block ? block->Block.Offset : 0u}, publish, publish || mode == RunMode::Display};
    };
    const auto display = plan.ResultNode;
    std::vector<bool> on_path(plan.Nodes.size());
    std::vector<uint32_t> path;
    for (auto node = display; node != NoNode && !on_path[node];) {
        on_path[node] = true;
        path.push_back(node);
        const auto kind = plan.Nodes[node].Kind;
        if (!InputCount[kind] || KindSockets(kind).front().Types != TypeBit(DataType::Geometry)) break;
        // A secondary record output, such as Scene From Images cameras, is read like any other input.
        const auto &link = plan.Inputs[plan.InputFirst[node]];
        const auto result = link.FromNode != NoNode ? ResultSocket(plan.Nodes[link.FromNode].Kind) : std::nullopt;
        node = result && link.FromSocket != *result && (KindSockets(plan.Nodes[link.FromNode].Kind)[link.FromSocket].Types & ResultTypes) ? NoNode : link.FromNode;
    }
    std::ranges::reverse(path);
    std::optional<size_t> root;
    std::vector<uint32_t> images;
    for (size_t i = 0u; batch && publish && !root && i < path.size(); ++i) {
        if (auto read = ChainImages(r, plan, path, i)) {
            root = i;
            images = std::move(*read);
        }
    }
    const auto chain = root ? std::span{path}.subspan(*root) : std::span<const uint32_t>{};
    std::vector<bool> chained(plan.Nodes.size());
    for (const auto node : chain) chained[node] = true;
    // Clear stale results outside the chain and placements of unevaluated Boolean nodes.
    for (uint32_t node = 0u; node < plan.Nodes.size(); ++node) {
        if (!publish) continue;
        const auto occurrence = PathOf(plan, node);
        if (!plan.Demanded[node]) Drop<NodeError, BooleanPlacement>(r, occurrence);
        if (!chained[node]) Drop<NodeResult, NodeTopology, NodeHandle>(r, occurrence);
        if (chained[node] && node != chain.front()) Drop<BooleanPlacement>(r, occurrence);
    }
    const bool reads_objects = std::ranges::any_of(plan.Nodes, [](const NodeRecord &node) { return node.Kind == KindOf<ObjectInfo>; });
    if (root) {
        if (reads_objects) CookBatch(r, *batch);
        auto started = StartChain(r, mesh_entity, plan, chain, changed, batch->Round);
        if (!started) return InvalidOffset;
        auto ops = op_cook();
        // Evaluate dependent roots with the batch and generate only missing Bake images.
        const bool rooted = started->Record == InvalidOffset && !MakesRoot(plan, chain.front());
        const bool kept = std::ranges::all_of(images, [&](uint32_t node) { return plan.Nodes[node].Kind == KindOf<Bake> && CurrentImages(r).Images.contains(HolderOf(r, plan, node, ops).Key); });
        if (kept) {
            auto &values = started->Values;
            values.resize(plan.SocketFirst.back());
            for (const auto node : images) {
                const auto &image = CurrentImages(r).Images.at(HolderOf(r, plan, node, ops).Key);
                values[plan.SocketFirst[node] + ImageSocket(r, plan, node)] = {.Type = DataType::Image, .Image = image.Views ? ValueOf(image) : NoImage};
            }
            images.clear();
        }
        auto demanded = images;
        if (rooted) demanded.push_back(chain.front());
        auto graph = demanded.empty() ? nullptr : std::make_unique<CookPlan>(plan);
        if (graph) {
            graph->ResultNode = rooted ? chain.front() : NoNode;
            Demand(*graph, demanded);
            for (uint32_t n = 0u; n < plan.Nodes.size(); ++n) {
                for (uint16_t socket = 0u; socket < plan.SocketFirst[n + 1u] - plan.SocketFirst[n]; ++socket) {
                    if (HiddenOutput(plan, n, socket)) graph->Consumers[plan.SocketFirst[n] + socket] = plan.Consumers[plan.SocketFirst[n] + socket];
                }
            }
        }
        batch->Cooks.push_back({std::move(ops), std::move(*started), std::move(graph), rooted, {path.begin(), path.begin() + *root + 1}, std::move(images)});
        return InvalidOffset;
    }
    if (batch && !reads_objects) {
        batch->Graphs.push_back(StartGraph(r, mesh_entity, plan, op_cook(), mode, std::move(on_path)));
        return InvalidOffset;
    }
    if (batch) CookBatch(r, *batch);
    CookRound round{meshes.BufferContext()};
    GraphCook one{StartGraph(r, mesh_entity, plan, op_cook(), mode, std::move(on_path))};
    return CookGraphs(r, round, std::span{&one, 1u}).front();
}

uint32_t EvaluateTarget(state::Registry &r, state::Entity mesh, NodePath path, state::Entity node, std::optional<uint16_t> port, RunMode mode) {
    auto target = r.get<const GeometryGraph>(mesh);
    target.DisplayNode = node;
    target.DisplayPort = port;
    target.DisplayPath = std::move(path);
    auto plan = Compile(r, mesh);
    BindDisplay(r, target, plan);
    auto pass = PassAt(r, r.get<const TimelinePlayback>(state::Document).CurrentFrame);
    LayoutOpValues(r, mesh, plan, LayoutIn(pass, r, mesh, plan));
    return Evaluate(r, mesh, plan, pass, {}, mode);
}

// Graph nodes may outlive their mesh during destruction.
void QueueNodeRemovals(state::Registry &r, state::Entity mesh_entity) {
    if (r.Restoring) return;
    auto &dependents = r.Resources.emplace<PendingObjectRemovals>().Dependents;
    dependents.append_range(NodesOf(r, mesh_entity));
}
void QueueOwnedMeshRemoval(state::Registry &r, state::Entity mesh_entity) {
    if (r.Restoring) return;
    r.Resources.emplace<PendingObjectRemovals>().Dependents.push_back(r.get<const GraphOwnedMesh>(mesh_entity).MeshEntity);
}
} // namespace

void SetMeshSelection(state::Registry &r, state::Entity mesh_entity, const InlineSelection *selection) {
    std::optional<MaskArenas> arena;
    auto &meshes = r.Resources.get<MeshStore>();
    const auto *live = r.try_get<const EvaluatedMesh>(mesh_entity);
    if (!live || !meshes.TryGet(live->StoreId)) return;
    if (!selection || selection->All) {
        ApplyEditSelectionCommand(r, std::array{ElementRange{mesh_entity, 0u}}, selection ? selection->Domain : Element::Vertex, EditSelectionOperation::Fill);
    } else {
        mtl::ComputeChain chain{meshes.BufferContext()};
        const auto masks = *UploadSelection(r, arena, live->StoreId, selection, chain);
        chain.Submit();
        meshes.SelectMasks(r, chain, live->StoreId, masks);
        chain.Submit();
    }
    RefreshElementSelectionSummaries(r, std::array{mesh_entity}, selection ? selection->Domain : r.get<const EditMode>(state::Document).Value);
    const auto *active = r.try_get<const MeshActiveElement>(mesh_entity);
    const auto handle = active && selection && selection->Domain != Element::None && meshes.GetSelectedElements(live->StoreId, selection->Domain).Contains(active->Handle) ? active->Handle : InvalidOffset;
    meshes.WriteSelectionSummary(live->StoreId).ActiveHandle = handle;
    if (handle != InvalidOffset) r.emplace_or_replace<MeshActiveElement>(mesh_entity, handle);
    else r.remove<MeshActiveElement>(mesh_entity);
}

Element NaturalDomainOf(const state::Registry &r, state::Entity node) {
    auto domain = Element::Vertex;
    VisitKind(r.get<const GraphNode>(node).Kind, [&]<typename K> { domain = NaturalDomain(r.get<const K>(node)); });
    return domain;
}

bool PrepareOperationHandle(state::Registry &r, state::Entity mesh_entity, std::span<const state::Entity> path, state::Entity node) {
    NodePath occurrence{path.begin(), path.end()};
    occurrence.push_back(node);
    if (CookedOf<NodeHandle>(r, occurrence)) return true;
    EvaluateTarget(r, mesh_entity, {path.begin(), path.end()}, node, std::nullopt, RunMode::Handle);
    return CookedOf<NodeHandle>(r, occurrence);
}

struct CookChanges {
    state::DirtySet HandleInputs;
    state::DirtySet References;
    state::DirtySet Objects;
    uint64_t ReferencesEpoch{};
    std::vector<std::pair<state::Entity, state::Entity>> Readers;
    std::vector<std::pair<state::Entity, state::Entity>> PlacementReaders;
    state::DirtySet Graph; // Graph structure changed on a mesh or node
    state::DirtySet Inputs; // Parameters, selection, geometry, objects or instance parent changed
    state::DirtySet Created; // New nodes also appear in the input changes
    state::DirtySet Moved; // Local transform, pose, parent or published world transform changed
    state::DirtySet Textures; // Image or texture read by op nodes changed
    state::DirtySet States; // References to cached states changed since history capture
};
using StateHolders = TypeList<SourceState, NodeResult, NodeTopology, NodeResults, NodeTopologies>;

uint32_t SelectionInput(state::Registry &r, state::Entity mesh_entity, std::span<const state::Entity> path, state::Entity node, uint16_t slot) {
    const auto input = ResolveSocket(r, {path.begin(), path.end()}, InputOf(r, node, slot), true);
    return input.Source.FromNode == state::Null ? InvalidOffset : EvaluateTarget(r, mesh_entity, input.Path, input.Source.FromNode, input.Source.FromSocket, RunMode::Transient);
}

state::Entity CreateNode(state::Registry &r, uint16_t kind) {
    const auto entity = r.create();
    VisitKind(kind, [&]<typename K> { r.emplace<K>(entity); });
    return entity;
}

void RootGraph(state::Registry &r, state::Entity mesh_entity, state::Entity root, uint16_t kind) {
    r.emplace<GraphNode>(root, mesh_entity, state::Null, kind);
    r.emplace<NodeInputs>(root, std::vector<SocketLink>(InputCountOf(r, root)));
    r.emplace_or_replace<GeometryGraph>(mesh_entity, root);
    r.emplace_or_replace<GraphNodes>(mesh_entity, root, root);
    r.emplace_or_replace<GraphActive>(mesh_entity, root, std::vector{root});
}
} // namespace graph

void RegisterGraphHandlers(state::Registry &r) {
    using namespace graph;
    r.Resources.emplace<CookCount>();
    r.Resources.emplace<CacheReaders>();
    // Composed readers follow the binding through edits, variant changes and history restores.
    constexpr auto invalidate = [](state::Registry &r, state::Entity owner) {
        std::erase_if(r.Resources.get<CacheReaders>().Open, [&](const auto &reader) { return std::ranges::contains(reader.ClipOwners, owner); });
    };
    r.on_update<usd::ValueClips, invalidate>();
    r.on_destroy<usd::ValueClips, invalidate>();
    r.Resources.emplace<ModelResults>();
    auto &changes = r.Resources.emplace<CookChanges>();
    changes.Graph.bind(r).on<InstanceOnPoints>(On::Update).on<Op>(On::Update).on<GeometryGraph>(On::Create | On::Update | On::Destroy).on<GraphNode>(On::Create | On::Update).on<NodeInputs>(On::Update).on<NodeBypassed>(On::Create | On::Destroy).on<SubgraphInterface>(On::Create | On::Update | On::Destroy).on<SubgraphNode>(On::Create | On::Update | On::Destroy).on<GraphNodes>(On::Create | On::Update);
    changes.HandleInputs.bind(r).on<InlineSelection>(On::Create | On::Update | On::Destroy);
    changes.Created.bind(r).on<GraphNode>(On::Create);
    changes.Objects.bind(r, state::Clearing::Explicit).on<ObjectGeometry>(On::Create | On::Update | On::Destroy);
    changes.References.bind(r, state::Clearing::Explicit)
        .on<ObjectInfo>(On::Create | On::Update | On::Destroy)
        .on<graph::Boolean>(On::Create | On::Update | On::Destroy)
        .on<ObjectGeometry>(On::Create | On::Update | On::Destroy)
        .on<SceneParent>(On::Create | On::Update | On::Destroy);
    r.on_destroy<GeometryGraph, &QueueNodeRemovals>();
    r.on_destroy<GraphOwnedMesh, &QueueOwnedMeshRemoval>();
    // History restores the allocator directly.
    r.on_destroy<OpValueBlock, [](state::Registry &r, state::Entity e) {
        if (!r.Restoring) r.Resources.get<GpuBuffers>().OpValues.Release(r.get<const OpValueBlock>(e).Block);
    }>();
    r.Resources.emplace<CookPass>();
    r.Resources.emplace<CookTime>();
    changes.Textures.bind(r).on<Image>(On::Create | On::Update | On::Destroy).on<Udim>(On::Create | On::Update | On::Destroy);
    r.Resources.emplace<OccurrenceImages>();
    r.Resources.emplace<TimeCooks>();
    r.Resources.emplace<PendingSources>().Changed.bind(r, state::Clearing::Explicit).on<SourceState>(On::Create | On::Update);
    [&]<typename... Ts>(TypeList<Ts...>) { (changes.States.bind(r, state::Clearing::Explicit).on<Ts>(On::Create | On::Update), ...); }(StateHolders{});
    auto &inputs = changes.Inputs.bind(r);
    inputs.on<MeshGeometryDirty>(On::Create).on<MeshPositionsChanged>(On::Create);
    inputs.on<CacheLink>(On::Create | On::Update | On::Destroy);
    inputs.on<InlineSelection>(On::Create | On::Update | On::Destroy);
    inputs.on<ObjectGeometry>(On::Create | On::Update).on<SceneParent>(On::Destroy);
    changes.Moved.bind(r, state::Clearing::Explicit).on<Transform>(On::Update).on<StackPose>(On::Create | On::Update | On::Destroy).on<ResetTransform>(On::Create | On::Destroy).on<PosedLocal>(On::Create | On::Update | On::Destroy).on<SceneParent>(On::Create | On::Destroy);
    ForEachKind([&]<typename K> { inputs.on<K>(On::Update); });
}

namespace graph {
namespace {
void AddStates(const auto &held, std::vector<store::Hash128> &states) {
    if constexpr (requires { held.Values; }) {
        for (const auto &[path, value] : held.Values) AddStates(value, states);
    } else if (held.State != store::Hash128{}) {
        states.push_back(held.State);
    }
}
void SortStates(std::vector<store::Hash128> &states) {
    std::ranges::sort(states, {}, [](const store::Hash128 &state) { return std::pair{state.A, state.B}; });
    states.erase(std::ranges::unique(states).begin(), states.end());
}

// Match by occurrence first and then by node if unique in both plans.
std::vector<uint32_t> Matches(const CookPlan &previous, const CookPlan &compiled) {
    using Key = std::tuple<bool, state::Entity, uint32_t>;
    const auto keys = [](const CookPlan &plan) {
        std::vector<Key> keys;
        for (uint32_t n = 0; n < plan.Nodes.size(); ++n) keys.emplace_back(plan.Nodes[n].InBuiltinSubgraph, plan.Nodes[n].Entity, n);
        std::ranges::sort(keys);
        return keys;
    };
    const auto before = keys(previous), after = keys(compiled);
    const auto only = [](const std::vector<Key> &keys, const NodeRecord &node) {
        const auto [first, last] = std::ranges::equal_range(keys, std::pair{node.InBuiltinSubgraph, node.Entity}, {}, [](const Key &key) { return std::pair{std::get<0>(key), std::get<1>(key)}; });
        return last - first == 1 ? std::get<2>(*first) : NoNode;
    };
    std::vector<uint32_t> matches(compiled.Nodes.size(), NoNode);
    for (uint32_t n = 0; n < compiled.Nodes.size(); ++n) {
        const auto &node = compiled.Nodes[n];
        if (const auto same = IndexOf(previous, PathOf(compiled, n)); same != NoNode && previous.Nodes[same].InBuiltinSubgraph == node.InBuiltinSubgraph) matches[n] = same;
        else if (only(after, node) != NoNode) matches[n] = only(before, node);
    }
    return matches;
}
// Compare links, constants and parameters with the previous plan.
// Treat new nodes as unchanged.
std::vector<bool> Rewired(const state::Registry &r, const CookPlan &previous, const CookPlan &compiled, std::span<const uint32_t> matches, const state::DirtySet &created) {
    const auto mapped = [&](uint32_t node) { return node == NoNode ? NoNode : matches[node]; };
    std::vector<bool> rewired(compiled.Nodes.size());
    for (uint32_t n = 0; n < compiled.Nodes.size(); ++n) {
        const auto before = matches[n];
        if (before == NoNode) {
            rewired[n] = compiled.Nodes[n].InBuiltinSubgraph || !created.contains(compiled.Nodes[n].Entity);
            continue;
        }
        const auto &at = Authored(r, compiled.Nodes[n]);
        const auto entity = compiled.Nodes[n].Entity;
        bool changed = InputsOf(compiled, n) != InputsOf(previous, before);
        for (uint16_t i = 0; !changed && i < InputsOf(compiled, n); ++i) {
            const auto &a = compiled.Inputs[compiled.InputFirst[n] + i], &b = previous.Inputs[previous.InputFirst[before] + i];
            const bool same_constant = a.Constant == b.Constant ||
                (a.FromNode == NoNode && a.Constant.has_value() != b.Constant.has_value() && ParameterDefault(at, entity, SlotSocketOf(at, entity, i)) == (a.Constant ? a.Constant : b.Constant));
            changed = mapped(a.FromNode) != b.FromNode || a.FromSocket != b.FromSocket || !same_constant || mapped(a.SelectionUse) != b.SelectionUse || a.SelectionPort != b.SelectionPort;
        }
        rewired[n] = changed;
    }
    return rewired;
}
void DropReaderImages(state::Registry &r, state::Entity mesh, const std::vector<bool> &reread) {
    const auto &plan = r.get<const CookPlan>(mesh);
    const auto invalid = Downstream(plan, reread);
    for (const auto n : plan.Order) {
        if (invalid[n] && HoldsImage(r, plan, n)) CurrentImages(r).Images.erase({mesh, NodePath{std::from_range, PathOf(plan, n)}});
    }
}
// Track required timeline reads only because off-path results expire at the next cook.
void SetTimeReads(state::Registry &r, state::Entity mesh) {
    const auto &plan = r.get<const CookPlan>(mesh);
    TimeReads reads;
    for (const auto n : plan.Order) {
        if (!plan.Demanded[n]) continue;
        if (plan.Nodes[n].Kind == KindOf<GeometryCache>) reads.Time.push_back(n);
        if (plan.Nodes[n].Kind != KindOf<Op>) continue;
        const auto *definition = DefinitionOf(Authored(r, plan.Nodes[n]).get<const Op>(plan.Nodes[n].Entity).Node);
        if (definition && definition->ReadsFrame) reads.Frame.push_back(n);
        if (definition && definition->ReadsTime) reads.Time.push_back(n);
    }
    if (reads.Frame.empty() && reads.Time.empty()) r.remove<TimeReads>(mesh);
    else r.emplace_or_replace<TimeReads>(mesh, std::move(reads));
}
auto ActiveTimeReads(const state::Registry &r, const CookPlan &plan, const TimeReads &reads) {
    return reads.Time | std::views::filter([&](uint32_t n) {
               const auto &node = plan.Nodes[n];
               return node.Kind != KindOf<GeometryCache> || CacheReadsTime(r, node.Entity);
           });
}
std::vector<state::Entity> ReadOrder(std::span<const state::Entity> meshes, std::span<const std::pair<state::Entity, state::Entity>> readers) {
    const auto index_of = [&](state::Entity entity) {
        const auto at = std::ranges::lower_bound(meshes, entity);
        return at != meshes.end() && *at == entity ? uint32_t(at - meshes.begin()) : NoNode;
    };
    const auto order = DependencyOrder(uint32_t(meshes.size()), [&](auto visit) {
        for (const auto [source, reader] : readers) {
            const auto from = index_of(source), to = index_of(reader);
            if (from != NoNode && to != NoNode) visit(from, to);
        }
    });
    return order | std::views::transform([&](uint32_t n) { return meshes[n]; }) | std::ranges::to<std::vector>();
}
// Transient reads may allocate records or edit their inputs. Undo both before the next cook.
struct TransientMeshes {
    state::Registry &R;
    MeshStore &Store{R.Resources.get<MeshStore>()};
    state::DirtySet &Inputs{R.Resources.get<CookChanges>().Inputs};
    decltype(Inputs.Masks) Changed{Inputs.Masks};
    MeshStore::Version Pin;
    std::vector<std::span<uint32_t>> Sampled;
    std::vector<uint32_t> Saved;
    void Sample(const AnimationChannel &channel, double seconds, uint32_t *words) {
        Saved.append_range(Sampled.emplace_back(words, channel.Target.Count));
        animation::SampleField(channel, seconds, words);
    }
    void SampleInputs(OpPass &pass, state::Entity mesh, const CookPlan &plan, double seconds) {
        const auto *block = R.try_get<const OpValueBlock>(mesh);
        if (!block) return;
        auto &arena = R.Resources.get<GpuBuffers>().OpValues;
        for (const auto &slot : LayoutIn(pass, R, mesh, plan).Slots) {
            if (const auto *channel = InputChannel(R, slot.Source(R, plan)))
                Sample(*channel, seconds, arena.GetMutable({block->Block.Offset + slot.Offset, channel->Target.Count}).data());
        }
    }
    explicit TransientMeshes(state::Registry &r) : R(r) {
        WaitForRender(R);
        Pin = Store.Pin();
    }
    ~TransientMeshes() {
        WaitForRender(R);
        auto saved = Saved.begin();
        for (auto words : Sampled) saved = std::ranges::copy_n(saved, words.size(), words.begin()).in;
        Store.Restore(Pin);
        Store.Release(Pin);
        ReconcileRestoredStore(R, state::Null);
        for (uint32_t page = 0; page < Inputs.Masks.size(); ++page) Inputs.Unmark(page, page < Changed.size() ? ~Changed[page] : ~0u);
    }
};

void EvaluateAndRestore(state::Registry &r, std::span<const std::pair<state::Entity, const CookPlan *>> plans, double frame, RunMode mode, auto &&read, ShutterSample *shutter = nullptr, std::span<const state::Entity> prototypes = {}, std::span<const std::pair<const AnimationChannel *, uint32_t *>> ports = {}) {
    TransientMeshes guard{r};
    CacheReadBatch batch{r.Resources.get<CacheReaders>()};
    auto pass = PassAt(r, frame);
    pass.Shutter = shutter;
    for (auto e : prototypes) pass.Records.emplace(e, InvalidOffset);
    const auto seconds = animation::FrameSeconds(r, frame);
    if (mode == RunMode::Transient && !r.Resources.get<const AnimationChanges>().GraphInputs.empty()) pass.SampleTime = seconds;
    for (const auto &[channel, words] : ports) guard.Sample(*channel, seconds, words);
    for (const auto [mesh, plan] : plans) {
        if (pass.SampleTime) guard.SampleInputs(pass, mesh, *plan, seconds);
        PrepareOpPrograms(r, pass, mesh, *plan);
    }
    if (!pass.Programs.empty()) ops::LinkCompiled(ops::GetDrivers(r));
    for (const auto [mesh, plan] : plans) pass.Records.emplace(mesh, Evaluate(r, mesh, *plan, pass, {}, mode));
    read(std::as_const(pass.Records));
}
} // namespace
} // namespace graph

namespace {
// Also check the UV writers of the drawn meshes, whose records a previous cook in this pass published.
// Return the cooked meshes whose UV writers no longer match their drawn records.
std::vector<state::Entity> SettleChanges(state::Registry &r, EventPass pass, std::span<const state::Entity> drawn = {}) {
    using namespace graph;
    const bool sampling = pass == EventPass::SampleGeometry;
    const bool cook = sampling || pass == EventPass::Frame || pass == EventPass::Settle;
    auto &changes = r.Resources.get<CookChanges>();
    auto &surfaces = r.Resources.get<CookPass>();
    const auto *frame = r.Resources.find<FrameState>();
    const bool capture = frame && (frame->Capturing || frame->RenderingStill);
    const auto nodes = r.view<const SubdivisionSurface>();
    std::set<state::Entity> editing;
    if (!nodes.empty() && r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit) {
        for (const auto object : r.view<const Selected>()) {
            const auto *geometry = r.try_get<const ObjectGeometry>(object);
            if (geometry && r.all_of<GeometryGraph>(geometry->Entity)) editing.insert(geometry->Entity);
        }
    }
    const auto shape_cage = r.get<const ShapeTarget>(state::Document);
    if (shape_cage != surfaces.ShapeCage) {
        for (auto e : {surfaces.ShapeCage.Mesh, shape_cage.Mesh})
            if (r.valid(e))
                if (const auto node = TerminalSurface(r, e); node != state::Null && r.valid(node)) changes.Inputs.emplace(node);
        surfaces.ShapeCage = shape_cage;
    }
    if (editing != surfaces.Cages) {
        const auto changed = [&](state::Entity mesh) {
            if (const auto *plan = r.valid(mesh) ? r.try_get<const CookPlan>(mesh) : nullptr)
                if (const auto node = TerminalSurface(*plan); node != state::Null && r.valid(node) && r.all_of<SubdivisionSurface>(node) && r.get<const SubdivisionSurface>(node).EditCage) changes.Inputs.emplace(node);
        };
        for (auto e : surfaces.Cages)
            if (!editing.contains(e)) changed(e);
        for (auto e : editing)
            if (!surfaces.Cages.contains(e)) changed(e);
        surfaces.Cages = std::move(editing);
    }
    const uint32_t share = std::bit_ceil(std::max(1u, uint32_t(nodes.size())));
    if (capture != surfaces.Capture || share != surfaces.SurfaceShare) {
        for (const auto [e, p] : nodes.each())
            if (p.Levels == SubdivisionSurface::Auto || (capture != surfaces.Capture && p.RenderLevels != SubdivisionSurface::Auto && p.RenderLevels != p.Levels)) changes.Inputs.emplace(e);
        surfaces.Capture = capture;
        surfaces.SurfaceShare = share;
    }
    const auto graph_of = [&](state::Entity e) {
        const auto *node = r.valid(e) ? r.try_get<const GraphNode>(e) : nullptr;
        return node ? node->Graph : e;
    };
    const auto using_any = [&](std::vector<state::Entity> subgraphs) {
        SortUnique(subgraphs);
        std::vector<state::Entity> meshes;
        if (subgraphs.empty()) return meshes;
        for (const auto [mesh, plan] : r.view<const CookPlan>().each())
            if (std::ranges::any_of(plan.Subgraphs, [&](state::Entity d) { return std::ranges::binary_search(subgraphs, d); })) meshes.push_back(mesh);
        return meshes;
    };
    std::vector<state::Entity> planned, rewired, subgraphs;
    // Include the graph itself for changes to the graph entity.
    std::map<state::Entity, std::vector<state::Entity>> changed_nodes;
    if (!changes.Graph.empty()) ++r.Resources.get<GraphChanges>().GraphRevision;
    for (const auto e : changes.Graph) {
        if (!r.valid(e) || !r.all_of<GeometryGraph>(e)) surfaces.Forget(e);
        // Discard stale plans for identities restored without their graph.
        if (r.valid(e) && !r.all_of<GeometryGraph>(e)) r.remove<CookPlan, TimeReads, TexcoordWriters>(e);
        const auto graph = graph_of(e);
        if (!r.valid(graph)) continue;
        if (r.all_of<GeometryGraph>(graph)) {
            planned.push_back(graph);
            if (e != graph) rewired.push_back(graph);
            changed_nodes[graph].push_back(e);
        } else if (r.all_of<Subgraph, GraphNodes>(graph)) subgraphs.push_back(graph);
    }
    const auto replanned = using_any(std::move(subgraphs));
    planned.append_range(replanned);
    rewired.append_range(replanned);
    SortUnique(planned);
    SortUnique(rewired);
    std::vector<state::Entity> cooked;
    std::map<state::Entity, std::vector<bool>> rewired_nodes;
    for (const auto e : planned) {
        const auto &graph = r.get<const GeometryGraph>(e);
        const auto &ends = r.get<const GraphNodes>(e);
        const auto *previous_plan = r.try_get<const CookPlan>(e);
        const auto previous = previous_plan ? TerminalSurface(*previous_plan) : state::Null;
        const auto bind_surface = [&] {
            const auto node = TerminalSurface(r.get<const CookPlan>(e));
            if (node == previous) return;
            surfaces.Forget(e);
            // A cached result from a different display path has no preview or deformation stencils.
            if (cook && node != state::Null) changes.Inputs.emplace(node);
        };
        if (previous_plan && !std::ranges::binary_search(rewired, e) &&
            (previous_plan->Nodes.empty() ? ends.First == state::Null : previous_plan->Nodes.front().Entity == ends.First && IndexOf(*previous_plan, ends.Last) != NoNode)) {
            const auto result = previous_plan->ResultNode;
            r.patch<CookPlan>(e, [&](auto &plan) { BindDisplay(r, graph, plan); ++plan.Revision; });
            bind_surface();
            SetTimeReads(r, e);
            if (cook && result != r.get<const CookPlan>(e).ResultNode) cooked.push_back(e);
            continue;
        }
        // Reuse the plan when only input port values changed.
        const auto &nodes_changed = changed_nodes[e];
        const bool own = !nodes_changed.empty() && !std::ranges::contains(nodes_changed, e) && !std::ranges::contains(replanned, e);
        auto revalued = previous_plan && own ? Revalued(r, *previous_plan, nodes_changed) : std::nullopt;
        auto compiled = revalued ? std::move(*revalued) : Compile(r, e);
        compiled.Revision = previous_plan ? previous_plan->Revision + 1 : 1;
        if (cook && previous_plan) {
            const auto matches = Matches(*previous_plan, compiled);
            auto nodes = Rewired(r, *previous_plan, compiled, matches, changes.Created);
            const auto result = compiled.ResultNode == NoNode ? NoNode : matches[compiled.ResultNode];
            // Reuse a copied display result when its occurrence already matches.
            const auto *evaluated = r.try_get<const EvaluatedMesh>(e);
            const bool holds = evaluated && !evaluated->Tip.empty() && compiled.ResultNode != NoNode && std::ranges::equal(evaluated->Tip, PathOf(compiled, compiled.ResultNode));
            if (!holds && (result != previous_plan->ResultNode || (compiled.ResultNode != NoNode) != (previous_plan->ResultNode != NoNode))) cooked.push_back(e);
            rewired_nodes.emplace(e, std::move(nodes));
        } else if (cook) cooked.push_back(e);
        r.emplace_or_replace<CookPlan>(e, std::move(compiled));
        bind_surface();
        SetTimeReads(r, e);
        if (!cook) continue;
        // Remove obsolete occurrences outside Apply because their membership derives from the plan.
        const auto &plan = r.get<const CookPlan>(e);
        for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
            if (plan.Nodes[n].Parent != NoNode || plan.Nodes[n].Kind != KindOf<SubgraphNode>) continue;
            const auto use = plan.Nodes[n].Entity;
            const auto gone = [&](const auto &entry) {
                auto at = n;
                for (const auto entity : entry.first) at = at == NoNode ? NoNode : IndexOf(plan, at, entity);
                return at == NoNode;
            };
            const auto prune = [&]<typename T> {
                const auto *held = r.try_get<const Inner<T>>(use);
                if (!held || std::ranges::none_of(held->Values, gone)) return;
                r.patch<Inner<T>>(use, [&](auto &kept) { std::erase_if(kept.Values, gone); });
                if (r.get<const Inner<T>>(use).Values.empty()) r.remove<Inner<T>>(use);
            };
            [&]<typename... T>(TypeList<T...>) { (prune.template operator()<T>(), ...); }(OccurrenceStates{});
        }
    }
    // Release cached images when their occurrences or meshes disappear.
    if (!changes.Graph.empty()) {
        const auto occurs = [&](state::Entity mesh, std::span<const state::Entity> path) {
            const auto *plan = r.valid(mesh) ? r.try_get<const CookPlan>(mesh) : nullptr;
            const auto n = plan ? IndexOf(*plan, path) : NoNode;
            return n != NoNode && HoldsImage(r, *plan, n);
        };
        std::erase_if(CurrentImages(r).Images, [&](const auto &entry) { return !occurs(entry.first.first, entry.first.second); });
    }
    const auto rewired_of = [&](state::Entity mesh) -> std::vector<bool> & { return rewired_nodes.try_emplace(mesh, r.get<const CookPlan>(mesh).Nodes.size()).first->second; };
    const bool references = changes.ReferencesEpoch != r.Epoch || !changes.References.empty() || !planned.empty();
    if (references) {
        changes.Readers.clear();
        changes.PlacementReaders.clear();
        const auto placement = [&](state::Entity graph, state::Entity object) {
            for (auto e = r.valid(object) ? object : state::Null; e != state::Null; e = ParentOrNull(r, e)) changes.PlacementReaders.emplace_back(e, graph);
        };
        const auto read = [&](state::Entity mesh, uint32_t n, state::Entity node) {
            if (const auto *info = r.try_get<const ObjectInfo>(node)) {
                const auto object = info->Object;
                if (cook && changes.Objects.contains(object)) {
                    rewired_of(mesh)[n] = true;
                    cooked.push_back(mesh);
                }
                if (const auto *geometry = r.try_get<const ObjectGeometry>(object); geometry && geometry->Entity != mesh) changes.Readers.emplace_back(geometry->Entity, mesh);
                placement(mesh, object);
            } else {
                placement(mesh, r.get<const graph::Boolean>(node).Space);
            }
        };
        // Scan each plan once for all subgraph occurrences.
        std::vector<state::Entity> inner, held;
        const auto visit = [&](state::Entity node) {
            if (!r.all_of<GraphNode>(node)) return;
            const auto graph = GraphOf(r, node);
            if (!r.all_of<GeometryGraph>(graph)) {
                inner.push_back(node);
                held.push_back(graph);
                return;
            }
            const auto &plan = r.get<const CookPlan>(graph);
            if (const auto n = IndexOf(plan, node); n != NoNode && plan.Demanded[n]) read(graph, n, node);
        };
        for (const auto node : std::as_const(r).view<const ObjectInfo>()) visit(node);
        for (const auto node : std::as_const(r).view<const graph::Boolean>()) visit(node);
        if (!inner.empty()) {
            SortUnique(inner);
            for (const auto graph : using_any(std::move(held))) {
                const auto &plan = r.get<const CookPlan>(graph);
                for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
                    if (!plan.Nodes[n].InBuiltinSubgraph && plan.Demanded[n] && std::ranges::binary_search(inner, plan.Nodes[n].Entity)) read(graph, n, plan.Nodes[n].Entity);
                }
            }
        }
        SortUnique(changes.Readers);
        SortUnique(changes.PlacementReaders);
        changes.References.clear();
        changes.Objects.clear();
        changes.ReferencesEpoch = r.Epoch;
    }
    if (cook && !changes.Textures.empty()) {
        for (const auto [mesh, plan] : std::as_const(r).view<const CookPlan>().each()) {
            for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
                if (plan.Nodes[n].Kind != KindOf<Op> || !plan.Demanded[n]) continue;
                const auto &images = Authored(r, plan.Nodes[n]).get<const Op>(plan.Nodes[n].Entity).Images;
                if (std::ranges::any_of(images, [&](const auto &image) { return changes.Textures.contains(image.second.ImageEntity); })) rewired_of(mesh)[n] = true;
            }
        }
    }
    auto &cooked_time = r.Resources.get<CookTime>();
    const double displayed = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const CookTime now{sampling ? r.get<const PlaybackFrame>(state::Document).Value : displayed, r.get<const TimelineRange>(state::Document).Fps};
    auto ops = PassAt(r, now.Frame);
    // Recompute derived UV writers outside Apply on restore, replan or changes to graph reads or materials.
    // Rerun generators whose UV output changed.
    const auto &render_changes = r.Resources.get<const RenderChanges>();
    const bool refresh = pass == EventPass::Restore || references || AnyChanged(render_changes.Materials, render_changes.ActiveMaterialVariant, render_changes.ObjectMaterials, r.Resources.get<const MeshChanges>().Material);
    std::optional<std::vector<state::Entity>> material_coordinate_readers;
    const auto reads_texcoords = [&](state::Entity mesh) {
        if (TexcoordsRead(r, mesh, changes.Readers)) return true;
        if (!material_coordinate_readers) {
            material_coordinate_readers.emplace();
            for (const auto [_, materials] : r.view<const ObjectMaterialVariants>().each()) {
                ForEachMaterialBinding(materials, [&](const MaterialBindingSlot &slot, state::Entity material) {
                    if (!(MaterialAttributes(r, MaterialIndexOf(r, material), 0u, false) & MeshAttributeBit_TexCoord0)) return;
                    if (const auto *geometry = r.try_get<const ObjectGeometry>(slot.Object)) material_coordinate_readers->push_back(geometry->Entity);
                });
            }
            SortUnique(*material_coordinate_readers);
        }
        return std::ranges::binary_search(*material_coordinate_readers, mesh);
    };
    auto checked = refresh ? SortedEntities(r.view<const CookPlan>()) : planned;
    if (!refresh) {
        checked.append_range(drawn);
        SortUnique(checked);
    }
    for (const auto mesh : checked) {
        const auto *held = r.try_get<const TexcoordWriters>(mesh);
        const bool replanned = std::ranges::binary_search(planned, mesh);
        if (!held && !replanned) continue;
        const bool all = reads_texcoords(mesh);
        if (!replanned && held->All == all) continue;
        const auto &plan = r.get<const CookPlan>(mesh);
        std::vector<uint32_t> generators;
        for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
            if (GeneratorKind[plan.Nodes[n].Kind]) generators.push_back(n);
        }
        if (generators.empty()) {
            if (held) r.remove<TexcoordWriters>(mesh);
            continue;
        }
        TexcoordWriters writers{.All = all, .Occurrences = all ? std::vector<NodePath>{} : ReadGenerators(r, ops, mesh, plan, generators)};
        for (const auto n : generators) {
            if (cook && Writes(held, PathOf(plan, n)) != Writes(&writers, PathOf(plan, n))) rewired_of(mesh)[n] = true;
        }
        r.emplace_or_replace<TexcoordWriters>(mesh, std::move(writers));
    }
    if (pass == EventPass::Restore) {
        cooked_time = now;
        // The document restores the result mesh. Regenerate the deformation stencils without publishing geometry.
        std::vector<state::Entity> rebuild;
        auto &store = r.Resources.get<MeshStore>();
        for (const auto [mesh, live, plan] : r.view<const EvaluatedMesh, const CookPlan>().each()) {
            const auto node = TerminalSurface(plan);
            if (node == state::Null) continue;
            surfaces.Forget(mesh);
            const auto &record = store.Get(live.StoreId);
            if (!record.SubdivisionLevel) continue;
            const auto input = SurfaceInput(plan);
            if (record.SkinGroups || record.MorphTargetCount || (input != NoNode && plan.Nodes[input].Kind == KindOf<GeometryCache>)) rebuild.push_back(mesh);
        }
        if (!rebuild.empty()) {
            TransientMeshes guard{r};
            ChainBatch batch{store.BufferContext()};
            for (auto mesh : rebuild) PrepareOpPrograms(r, ops, mesh, r.get<const CookPlan>(mesh));
            if (!ops.Programs.empty()) ops::LinkCompiled(ops::GetDrivers(r));
            for (auto mesh : rebuild) Evaluate(r, mesh, r.get<const CookPlan>(mesh), ops, {}, RunMode::RebuildSurface, &batch);
            CookBatch(r, batch);
        }
    }
    if (!cook) return {};
    std::map<state::Entity, std::vector<bool>> timed;
    if (now.Frame != cooked_time.Frame || now.Fps != cooked_time.Fps) {
        const bool frame = now.Frame != cooked_time.Frame;
        cooked_time = now;
        for (const auto [mesh, reads, plan] : r.view<const TimeReads, const CookPlan>().each()) {
            std::vector<bool> nodes(plan.Nodes.size());
            for (const auto n : ActiveTimeReads(r, plan, reads)) nodes[n] = true;
            if (frame)
                for (const auto n : reads.Frame) nodes[n] = true;
            if (std::ranges::contains(nodes, true)) timed.emplace(mesh, std::move(nodes));
        }
    }
    std::vector<state::Entity> affected = planned, inputs;
    subgraphs.clear();
    for (const auto [node, link] : r.view<const CacheLink>().each()) {
        if (link.Controller != state::Null && changes.Inputs.contains(link.Controller)) changes.Inputs.emplace(node);
    }
    for (const auto e : changes.Inputs) {
        const auto graph = graph_of(e);
        if (r.valid(graph) && r.all_of<GeometryGraph>(graph)) affected.push_back(graph);
        else if (r.valid(graph) && r.all_of<Subgraph, GraphNodes>(graph)) subgraphs.push_back(graph);
        else if (!(r.valid(e) && (r.all_of<GraphNode>(e) || r.all_of<Subgraph, GraphNodes>(e)))) inputs.push_back(e);
    }
    affected.append_range(using_any(std::move(subgraphs)));
    for (const auto &[mesh, nodes] : rewired_nodes) affected.push_back(mesh);
    for (const auto &[mesh, nodes] : timed) affected.push_back(mesh);
    SortUnique(affected);
    std::map<state::Entity, std::vector<bool>> changed;
    std::vector<state::Entity> authored = planned;
    for (const auto owner : affected) {
        const auto &plan = r.get<const CookPlan>(owner);
        LayoutOpValues(r, owner, plan, LayoutIn(ops, r, owner, plan));
        const auto rewired_at = rewired_nodes.find(owner), timed_at = timed.find(owner);
        const auto *nodes = rewired_at != rewired_nodes.end() ? &rewired_at->second : nullptr;
        const auto *times = timed_at != timed.end() ? &timed_at->second : nullptr;
        std::vector<bool> own;
        std::vector<bool> invalid(plan.Nodes.size());
        const bool owner_changed = changes.Inputs.contains(owner);
        bool demanded = owner_changed;
        if (demanded) authored.push_back(owner);
        for (const auto n : plan.Order) {
            const auto &node = plan.Nodes[n];
            // A node in a built-in subgraph changes with the enclosing document subgraph node, which stores its model results.
            const auto source = node.InBuiltinSubgraph ? HolderOf(plan, n).Node : node.Entity;
            const bool edit = (nodes && (*nodes)[n]) || (changes.Inputs.contains(source) && !changes.Created.contains(source));
            const bool own_change = edit || (times && (*times)[n]);
            if (edit) authored.push_back(owner);
            if (own_change) {
                if (own.empty()) own.resize(plan.Nodes.size());
                own[n] = true;
            }
            bool upstream = owner_changed;
            for (const auto &link : NodeLinks(plan, n))
                if (link.FromNode != NoNode) upstream = upstream || invalid[link.FromNode];
            invalid[n] = upstream || own_change;
            demanded = demanded || (plan.Demanded[n] && own_change);
            if (invalid[n] && HoldsImage(r, plan, n)) CurrentImages(r).Images.erase({owner, NodePath{std::from_range, PathOf(plan, n)}});
            if (!invalid[n]) continue;
            const auto path = PathOf(plan, n);
            // Reuse handles only for parameter changes because they depend on input geometry and selection.
            if (upstream || (!node.InBuiltinSubgraph && (changes.HandleInputs.contains(node.Entity) || changes.Graph.contains(node.Entity)))) Drop<NodeHandle>(r, path);
            if (!plan.Demanded[n]) Drop<NodeResult, NodeTopology>(r, path);
        }
        if (demanded) cooked.push_back(owner);
        if (!own.empty()) changed.emplace(owner, std::move(own));
    }
    const bool handle_dirty = !affected.empty() || !changes.Moved.empty();
    const auto handle = [&] {
        if (!handle_dirty) return;
        const auto *active = r.try_get<const OperationHandle>(state::Document);
        const auto *object = active && r.all_of<GraphNode>(active->Node) ? r.try_get<const ObjectGeometry>(active->Object) : nullptr;
        if (object && r.all_of<GeometryGraph>(object->Entity)) PrepareOperationHandle(r, object->Entity, active->Path, active->Node);
    };
    SortUnique(cooked);
    if (cooked.empty() && inputs.empty() && changes.Moved.empty()) {
        handle();
        return {};
    }
    SortUnique(inputs);
    const auto readers_of = [](const auto &readers, state::Entity source) {
        const auto [first, last] = std::ranges::equal_range(readers, source, {}, &std::pair<state::Entity, state::Entity>::first);
        return std::ranges::subrange(first, last);
    };
    // Compare relative Boolean placements to avoid reevaluating a graph after publishing its own transform.
    std::vector<state::Entity> moved;
    for (const auto source : changes.Moved.Documents()) {
        for (const auto [_, reader] : readers_of(changes.PlacementReaders, source)) moved.push_back(reader);
    }
    changes.Moved.clear();
    SortUnique(moved);
    const auto changed_of = [&](state::Entity mesh) -> std::vector<bool> & { return changed.try_emplace(mesh, r.get<const CookPlan>(mesh).Nodes.size()).first->second; };
    // Invalidate Boolean placements and Object Info reads of changed meshes, including cached images of downstream readers.
    std::vector<state::Entity> rereaders;
    const auto &kept = CurrentImages(r).Images;
    const auto reread = [&](state::Entity mesh, uint32_t node) {
        changed_of(mesh)[node] = true;
        const auto first = kept.lower_bound({mesh, NodePath{}});
        if (first != kept.end() && first->first.first == mesh) rereaders.push_back(mesh);
    };
    for (const auto graph : moved) {
        const auto &plan = r.get<const CookPlan>(graph);
        for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
            const auto *placement = plan.Nodes[n].Kind == KindOf<graph::Boolean> ? CookedOf<BooleanPlacement>(r, PathOf(plan, n)) : nullptr;
            const auto space = placement ? Authored(r, plan.Nodes[n]).get<const graph::Boolean>(plan.Nodes[n].Entity).Space : state::Null;
            if (placement && std::ranges::any_of(placement->Operands, [&](const auto &operand) { return ToFirst(r, space, operand.Operand) != operand.ToFirst; })) {
                cooked.push_back(graph);
                authored.push_back(graph);
                reread(graph, n);
            }
        }
    }
    SortUnique(cooked);
    SortUnique(authored);
    std::vector<state::Entity> queue = cooked;
    queue.append_range(inputs);
    for (size_t i = 0; i < queue.size(); ++i) {
        const bool edit = i >= cooked.size() || std::ranges::binary_search(authored, queue[i]);
        for (const auto [_, reader] : readers_of(changes.Readers, queue[i])) {
            if (edit && !std::ranges::binary_search(authored, reader)) authored.insert(std::ranges::lower_bound(authored, reader), reader);
            const auto &plan = r.get<const CookPlan>(reader);
            for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
                if (plan.Nodes[n].Kind != KindOf<ObjectInfo>) continue;
                const auto *geometry = r.try_get<const ObjectGeometry>(Authored(r, plan.Nodes[n]).get<const ObjectInfo>(plan.Nodes[n].Entity).Object);
                if (geometry && geometry->Entity == queue[i]) reread(reader, n);
            }
            const auto at = std::ranges::lower_bound(cooked, reader);
            if (at != cooked.end() && *at == reader) continue;
            cooked.insert(at, reader);
            queue.push_back(reader);
        }
    }
    SortUnique(rereaders);
    for (const auto mesh : rereaders) DropReaderImages(r, mesh, changed_of(mesh));
    const auto order = ReadOrder(cooked, changes.Readers);
    assert(order.size() == cooked.size());
    // Classify a cook as time-only when neither the graph nor its dependencies changed independently.
    auto &time_cooks = r.Resources.get<TimeCooks>().Meshes;
    std::ranges::set_difference(cooked, authored, std::back_inserter(time_cooks));
    SortUnique(time_cooks);
    if (order.empty()) {
        handle();
        return {};
    }
    auto &cook_pass = r.Resources.get<CookPass>();
    const auto mesh = order.size() == 1u ? order.front() : state::Null;
    if (!(cook_pass.End && mesh != state::Null && mesh == cook_pass.Mesh && r.Resources.get<MeshStore>().StateHash() == *cook_pass.End)) cook_pass.Exact.clear();
    cook_pass.Mesh = mesh;
    cook_pass.End.reset();
    // Derive new-mesh shading before cooking dependent graphs.
    ShadeNewMeshes(r);
    for (const auto e : order) PrepareOpPrograms(r, ops, e, r.get<const CookPlan>(e));
    if (!ops.Programs.empty()) ops::LinkCompiled(ops::GetDrivers(r));
    auto &store = r.Resources.get<MeshStore>();
    auto &errors = r.Resources.get<CacheReaders>().Errors;
    std::vector<std::pair<state::Entity, bool>> refreshed;
    std::set<state::Entity> skip;
    std::map<state::Entity, state::Entity> groups;
    const bool selecting = !r.view<const PlacementSelection>().empty();
    SurfaceBatch batch_points{store};
    auto &dimensions = r.Resources.get<AnimationChanges>().Dimensions;
    SortUnique(dimensions);
    // Only a time change on an unmodified source may reuse the live connectivity.
    // Submit all refreshed bounds and normals before a dependent graph reads the mesh.
    for (const auto e : order) {
        const auto &plan = r.get<const CookPlan>(e);
        if (!dimensions.empty() && !plan.Order.empty() && !std::ranges::binary_search(planned, e) && !changes.Inputs.contains(e)) {
            const auto root = plan.Nodes[plan.Order.front()].Entity;
            auto it = changed.find(e);
            if (std::ranges::binary_search(dimensions, root) && it != changed.end() && std::ranges::count(it->second, true) == 1 &&
                batch_points.RepositionPrimitive(r, e, plan, root)) {
                skip.insert(e);
                refreshed.emplace_back(e, true);
                continue;
            }
        }
        const auto *reads = r.try_get<const TimeReads>(e);
        if (!reads) continue;
        for (const auto node : CacheNodes(*reads, plan)) {
            const auto *link = r.try_get<const CacheLink>(node);
            if (!link) continue;
            const auto *live = r.try_get<const EvaluatedMesh>(e);
            const bool reuse = timed.contains(e) && !std::ranges::binary_search(authored, e) && live && store.TryGet(live->StoreId);
            const auto input = SurfaceInput(plan);
            const bool direct = input != NoNode && plan.Nodes[input].Entity == node;
            const bool update = reuse && (plan.Nodes.size() == 1 || (direct && SurfaceLevel(r, e) == 0 && !r.all_of<GraphPlacements>(e)));
            const auto *motion = reuse && direct ? batch_points.Find(surfaces, e, live->StoreId) : nullptr;
            if (motion && motion->Source != node) motion = nullptr;
            const auto cage = motion ? batch_points.Input(*motion) : std::span<Vertex>{};
            // Decode before publishing. A failed sample must leave the last pose intact.
            auto sample = ReadCache(r, node, now.Frame, sampling ? std::optional{displayed} : std::nullopt, update ? live->StoreId : InvalidOffset, cage);
            if (!sample) {
                errors[node] = std::format("{} {} at frame {}: {}. Showing the last pose.", link->File, link->Prim, now.Frame, sample.error());
                skip.insert(e);
                break;
            }
            errors.erase(node);
            if (selecting && link->Slot != UINT32_MAX) groups[e] = CacheController(r, node);
            if (!sample->Refreshed) {
                ops.Samples.emplace(node, std::move(*sample));
                continue;
            }
            // In-place playback leaves the saved cage at an older frame.
            if (direct) Drop<NodeResult>(r, PathOf(plan, input));
            skip.insert(e);
            refreshed.emplace_back(e, !sample->Refreshed->RenderChanged);
            if (sample->Refreshed->BoundsOnly) batch_points.Bounds.push_back({&store.Get(live->StoreId), nullptr, {}});
            if (sample->Refreshed->Moved) batch_points.Move(e, live->StoreId, motion);
        }
    }
    batch_points.Submit(r);
    for (const auto &[e, rendered] : refreshed) {
        const auto &live = r.get<const EvaluatedMesh>(e);
        PublishCooked(r, e, live.StoreId, live.Tip, rendered, false);
    }
    // Prototype groups can exchange rows. Capture selected source IDs before the
    // first group publishes, then translate them into the new visible ordering.
    struct SelectedRow {
        bool Selected{}, Active{};
        state::Entity Mesh{state::Null};
        uint32_t Index{InvalidOffset};
    };
    std::map<state::Entity, std::map<int64_t, SelectedRow>> selected;
    for (const auto [object, selection, geometry] : r.view<const PlacementSelection, const ObjectGeometry>().each()) {
        const auto group = groups.find(geometry.Entity);
        const auto *old = r.try_get<const GraphPlacements>(geometry.Entity);
        if (group == groups.end() || !old || old->SourceIds.empty()) continue;
        auto &rows = selected[group->second];
        for (auto i : selection.Placements)
            if (i < old->SourceIds.size()) rows[old->SourceIds[i]].Selected = true;
        if (selection.Active < old->SourceIds.size()) rows[old->SourceIds[selection.Active]].Active = true;
    }
    ChainBatch batch{store.BufferContext()};
    for (const auto e : order) {
        if (skip.contains(e)) continue;
        static const std::vector<bool> unchanged;
        const auto at = changed.find(e);
        const auto &own = at != changed.end() ? at->second : unchanged;
        Evaluate(r, e, r.get<const CookPlan>(e), ops, own, RunMode::Publish, &batch);
    }
    CookBatch(r, batch);
    if (!selected.empty()) {
        for (const auto &[mesh, owner] : groups) {
            const auto *placed = r.try_get<const GraphPlacements>(mesh);
            if (!placed || !selected.contains(owner)) continue;
            auto &rows = selected.at(owner);
            for (uint32_t i = 0; i < placed->SourceIds.size(); ++i) {
                const auto it = rows.find(placed->SourceIds[i]);
                if (it == rows.end()) continue;
                auto &row = it->second;
                // Duplicate IDs cannot identify a unique destination.
                row.Index = row.Mesh == state::Null ? i : InvalidOffset;
                row.Mesh = mesh;
            }
        }
        std::map<state::Entity, PlacementSelection> remapped;
        for (const auto &[owner, rows] : selected) {
            for (const auto &[id, row] : rows) {
                if (row.Index == InvalidOffset) continue;
                if (row.Selected) remapped[row.Mesh].Placements.insert(row.Index);
                if (row.Active) {
                    auto &active = remapped[row.Mesh].Active;
                    if (active == InvalidOffset || active < row.Index) active = row.Index;
                }
            }
        }
        for (const auto [object, geometry] : r.view<const ObjectGeometry>().each()) {
            const auto group = groups.find(geometry.Entity);
            if (group == groups.end() || !selected.contains(group->second)) continue;
            const auto &selection = remapped[geometry.Entity];
            if (selection.Placements.empty() && selection.Active == InvalidOffset) r.remove<PlacementSelection>(object);
            else r.emplace_or_replace<PlacementSelection>(object, selection);
        }
    }
    r.Resources.get<CookCount>().Value += order.size();
    handle();
    // A cook can change the drawn primitive materials that decide whether generators write UV set 0.
    std::vector<state::Entity> stale;
    for (const auto e : order) {
        if (const auto *held = r.try_get<const TexcoordWriters>(e); held && held->All != reads_texcoords(e)) stale.push_back(e);
    }
    return stale;
}
} // namespace

void SettleGeometryGraphs(state::Registry &r, EventPass pass) {
    graph::CacheReadBatch batch{r.Resources.get<graph::CacheReaders>()};
    r.Resources.get<TimeCooks>().Meshes.clear();
    auto &changes = r.Resources.get<graph::CookChanges>();
    // Defer later writes in the same event pass until the next evaluation.
    const auto settle = [&](std::span<const state::Entity> drawn) {
        auto stale = SettleChanges(r, pass, drawn);
        for (auto *changed : {&changes.Graph, &changes.Inputs, &changes.HandleInputs, &changes.Created}) changed->clear();
        r.Resources.get<AnimationChanges>().Dimensions.clear();
        return stale;
    };
    // Cook the meshes whose UV writers changed with their drawn materials again, so no step holds writers that its records do not match.
    // One more cook settles the writers unless the primitive materials of a result depend on its UV set 0.
    if (const auto stale = settle({}); !stale.empty()) settle(stale);
}

std::vector<state::Entity> TimeDependentMeshes(const state::Registry &r) {
    using namespace graph;
    std::vector<state::Entity> meshes;
    for (const auto [mesh, reads, plan] : r.view<const TimeReads, const CookPlan>().each()) {
        if (!reads.Frame.empty() || !ActiveTimeReads(r, plan, reads).empty()) meshes.push_back(mesh);
    }
    std::vector<state::Entity> definitions;
    const auto add = [&](state::Entity e) {
        const auto graph = r.all_of<GraphNode>(e) ? GraphOf(r, e) : e;
        if (r.all_of<GeometryGraph>(graph)) meshes.push_back(graph);
        else if (r.all_of<Subgraph, GraphNodes>(graph)) definitions.push_back(graph);
    };
    for (const auto e : r.Resources.get<const AnimationChanges>().GraphInputs) add(e);
    const auto &textures = r.Resources.get<const TextureStore>();
    for (auto it : textures.Animated) add(it->first.Owner);
    if (!definitions.empty()) {
        SortUnique(definitions);
        for (const auto [mesh, plan] : r.view<const CookPlan>().each())
            if (std::ranges::any_of(plan.Subgraphs, [&](state::Entity d) { return std::ranges::binary_search(definitions, d); })) meshes.push_back(mesh);
    }
    if (!textures.Animated.empty() || !r.Resources.get<const AnimationChanges>().GraphInputs.empty()) SortUnique(meshes);
    const auto &readers = r.Resources.get<const CookChanges>().Readers;
    for (size_t i = 0; i < meshes.size(); ++i) {
        const auto [first, last] = std::ranges::equal_range(readers, meshes[i], {}, &std::pair<state::Entity, state::Entity>::first);
        for (const auto &[_, reader] : std::ranges::subrange(first, last)) {
            if (!std::ranges::contains(meshes, reader)) meshes.push_back(reader);
        }
    }
    std::ranges::sort(meshes);
    return meshes;
}

PlacementTransforms::PlacementTransforms(const Mesh &mesh)
    : Positions(mesh.VertexValues()),
      Rotations(mesh.GetStore().VertexAttribute<vec4>(mesh.GetStoreId(), graph::InstanceRotation)),
      Scales(mesh.GetStore().VertexAttribute<vec3>(mesh.GetStoreId(), graph::InstanceScale)) {}
std::vector<Transform> ReadPlacements(const Mesh &mesh) {
    const PlacementTransforms poses{mesh};
    std::vector<Transform> result;
    result.reserve(mesh.VertexCount());
    for (auto v : mesh.vertices()) result.push_back(poses[*v]);
    return result;
}
state::Entity graph::TerminalSurface(const state::Registry &r, state::Entity mesh) {
    const auto *plan = r.try_get<const CookPlan>(mesh);
    return plan ? TerminalSurface(*plan) : state::Null;
}

FrameReader::~FrameReader() = default;
FrameReader::FrameReader(state::Registry &r, std::span<const state::Entity> meshes, std::span<const state::Entity> cages) : R(r), Meshes(meshes) {
    using namespace graph;
    const auto dependent = TimeDependentMeshes(r);
    const auto &readers = r.Resources.get<const CookChanges>().Readers;
    std::vector<state::Entity> evaluated{meshes.begin(), meshes.end()};
    if (!readers.empty()) {
        std::vector<std::pair<state::Entity, state::Entity>> inputs;
        for (const auto &[source, reader] : readers)
            if (std::ranges::binary_search(dependent, source)) inputs.emplace_back(reader, source);
        std::ranges::sort(inputs);
        std::set<state::Entity> seen{meshes.begin(), meshes.end()};
        for (size_t i = 0; i < evaluated.size(); ++i)
            for (const auto &[reader, source] : std::ranges::equal_range(inputs, evaluated[i], {}, &decltype(inputs)::value_type::first))
                if (seen.insert(source).second) evaluated.push_back(source);
    }
    SortUnique(evaluated);
    Plans.reserve(evaluated.size());
    Targets.reserve(cages.size());
    const bool animated = !r.Resources.get<const AnimationChanges>().GraphInputs.empty();
    for (const auto e : ReadOrder(evaluated, readers)) {
        if (r.all_of<MeshHandle>(e)) {
            Prototypes.push_back(e);
            continue;
        }
        const auto &plan = r.get<const CookPlan>(e);
        CookPlan *target = nullptr;
        if (std::ranges::binary_search(cages, e)) {
            target = &Targets.emplace_back(plan);
            target->ResultNode = SurfaceInput(plan);
            Demand(*target, std::array{target->ResultNode});
        }
        Plans.emplace_back(e, target ? target : &plan);
        if (!animated) continue;
        for (const auto &input : plan.PortReads) {
            if (!plan.Inputs[input.Input].Constant) continue;
            if (const auto *channel = InputChannel(r, PortSource(r, plan, input))) {
                if (!target) target = &r.edit<CookPlan>(e);
                Ports.emplace_back(channel, target->Inputs[input.Input].Constant->Words.data());
            }
        }
    }
}
void FrameReader::Read(double frame, const std::function<void(std::span<const uint32_t>)> &read, ShutterSample *shutter) const {
    using namespace graph;
    // Shutter evaluations already have their binding table from ProcessComponentEvents.
    const bool sampled = !shutter && SyncImageFrames(R, frame, false, false, true);
    EvaluateAndRestore(R, Plans, frame, RunMode::Transient, [&](const auto &records) { read(Meshes | std::views::transform([&](state::Entity e) { return records.at(e); }) | std::ranges::to<std::vector>()); }, shutter, Prototypes, Ports);
    if (sampled) SyncImageFrames(R, R.get<const TimelinePlayback>(state::Document).CurrentFrame, false, false, true);
}

state::Entity SurfaceMesh(const state::Registry &r, state::Entity mesh) {
    const auto *preview = r.try_get<const graph::GraphPlacements>(mesh);
    return preview && preview->SurfacePreview ? preview->MeshEntity : mesh;
}

bool MatchesSurface(const state::Registry &r, state::Entity mesh, uint32_t id) {
    if (id == InvalidOffset) return false;
    const auto &store = r.Resources.get<const MeshStore>();
    const auto &before = RecordOf(r, mesh), &after = store.Get(id);
    return after.StoredTargets() == before.MorphTargetCount && after.StoredSkinGroups() == before.SkinGroups &&
        Mesh{store, id}.VertexCount() == GetMesh(r, SurfaceMesh(r, mesh)).VertexCount();
}

// Freezing turns the displayed surface into a polygon source, which needs its own vertex layers.
bool MaterializeSurface(state::Registry &r, state::Entity mesh) {
    using namespace graph;
    auto &store = r.Resources.get<MeshStore>();
    const auto prior = r.get<const EvaluatedMesh>(mesh).StoreId;
    const bool preview = SurfaceMesh(r, mesh) != mesh;
    if (!preview && !store.Get(prior).CageDeform) return true;
    auto ops = PassAt(r, r.get<const TimelinePlayback>(state::Document).CurrentFrame);
    const auto &plan = r.get<const CookPlan>(mesh);
    PrepareOpPrograms(r, ops, mesh, plan);
    if (!ops.Programs.empty()) ops::LinkCompiled(ops::GetDrivers(r));
    const auto id = Evaluate(r, mesh, plan, ops, {}, RunMode::Transient);
    if (!MatchesSurface(r, mesh, id)) {
        if (id != InvalidOffset && id != prior) store.Release(id);
        return false;
    }
    CarryMaterials(store, prior, id);
    if (preview) r.remove<GraphPlacements, GraphOwnedMesh>(mesh);
    r.Resources.get<CookPass>().Forget(mesh);
    PublishCooked(r, mesh, id, {}, false, true);
    if (prior != id) store.Release(prior);
    return true;
}

bool SurfacePoseOf(const state::Registry &r, state::Entity mesh, SurfacePose &pose) {
    const auto &surfaces = r.Resources.get<const graph::CookPass>().Motion;
    auto it = surfaces.find(mesh);
    if (it == surfaces.end() || !it->second.Control.Count) return false;
    const auto &stages = it->second.Stages;
    pose.Limit = it->second.Limit;
    pose.Control = stages.front().Control;
    pose.Steps = uint32_t(stages.size());
    pose.Stride = pose.Control.Span;
    for (uint32_t i = 0; i < pose.Steps; ++i) {
        pose.Headers[i] = stages[i].Headers;
        pose.Spans[i] = stages[i].Span;
        if (i + 1 < pose.Steps) pose.Stride = std::max(pose.Stride, stages[i].Span);
    }
    return true;
}

bool SampleSurfacePoints(state::Registry &r, std::span<const state::Entity> meshes, double frame, double base, uint32_t slot) {
    using namespace graph;
    const auto &pass = r.Resources.get<const CookPass>();
    if (meshes.empty() || pass.Motion.size() < meshes.size()) return false;
    SurfaceBatch batch{r.Resources.get<MeshStore>()};
    CacheReadBatch reads{r.Resources.get<CacheReaders>()};
    for (const auto mesh : meshes) {
        const auto *live = r.try_get<const EvaluatedMesh>(mesh);
        const auto *motion = live ? batch.Find(pass, mesh, live->StoreId) : nullptr;
        if (!motion) return false;
        const auto sample = ReadCache(r, motion->Source, frame, base, InvalidOffset, batch.Input(*motion));
        if (!sample || !sample->Refreshed) return false;
        batch.Refine(*motion, live->StoreId, slot);
    }
    batch.Submit(r);
    return true;
}

std::optional<uint32_t> SurfaceLevel(const state::Registry &r, state::Entity mesh) {
    const auto *plan = r.try_get<const graph::CookPlan>(mesh);
    const auto *live = r.try_get<const EvaluatedMesh>(mesh);
    if (plan && graph::TerminalSurface(*plan) != state::Null && live)
        if (const auto *record = r.Resources.get<const MeshStore>().TryGet(live->StoreId)) return record->SubdivisionLevel;
    return {};
}

void ReadSurfaceInputs(state::Registry &r, const std::function<void(SurfaceInputs)> &read) {
    using namespace graph;
    SurfaceInputs records;
    std::optional<TransientMeshes> guard;
    MeshStore::StateReaders readers;
    const auto resolve = [&](const auto &held) {
        if (held.State == store::Hash128{} || held.StoreId == InvalidOffset) return held.StoreId;
        if (!guard) guard.emplace(r);
        return guard->Store.CloneStored(held.State, held.StoreId, readers).value_or(InvalidOffset);
    };
    std::vector<state::Entity> missing;
    for (const auto [mesh, plan] : r.view<const CookPlan>().each()) {
        const auto input = SurfaceInput(plan);
        if (input == NoNode) continue;
        auto &id = records.emplace(mesh, InvalidOffset).first->second;
        // A frozen cache has no animation pass to supply its sampled rules at export.
        const auto cache = r.get<const SubdivisionSurface>(TerminalSurface(plan)).CacheRules ? SurfaceCache(plan, plan.ResultNode) : state::Null;
        if (cache == state::Null || CacheReadsTime(r, cache)) {
            const auto path = PathOf(plan, input);
            if (SurfaceLevel(r, mesh) == 0) id = r.get<const EvaluatedMesh>(mesh).StoreId;
            else if (const auto *source = Authored(r, plan.Nodes[input]).try_get<const SourceState>(path.back())) id = resolve(*source);
            else if (const auto *result = CookedOf<NodeResult>(r, path)) id = resolve(*result);
        }
        if (id == InvalidOffset) missing.push_back(mesh);
    }
    if (missing.empty()) return read(std::move(records));
    std::ranges::sort(missing);
    FrameReader{r, missing, missing}.Read(r.get<const TimelinePlayback>(state::Document).CurrentFrame, [&](std::span<const uint32_t> evaluated) {
        for (const auto &[mesh, id] : std::views::zip(missing, evaluated)) records[mesh] = id;
        read(std::move(records));
    });
}

void RecordWorldTransformChanges(state::Registry &r) {
    auto &moved = r.Resources.get<graph::CookChanges>().Moved;
    r.Resources.get<const SceneChanges>().WorldTransform.ForEachPage(state::DocumentPages, [&](uint32_t page, uint32_t mask) { moved.Mark(page, mask); });
}

void FinishCookPass(state::Registry &r) {
    auto &pass = r.Resources.get<graph::CookPass>();
    if (pass.End || pass.Mesh == state::Null) return;
    pass.End = r.Resources.get<MeshStore>().StateHash();
}

void FinishSourceStates(state::Registry &r) { graph::FinishPendingSourceStates(r, InvalidOffset); }

std::vector<store::Hash128> DocumentStates(const state::Registry &r) {
    using namespace graph;
    std::vector<store::Hash128> states;
    [&]<typename... Ts>(TypeList<Ts...>) { (..., [&] { for (const auto [_, held] : r.view<const Ts>().each()) AddStates(held, states); }()); }(StateHolders{});
    SortStates(states);
    return states;
}

void RecordMeshStates(state::Registry &r, std::span<const store::Hash128> states) {
    using namespace graph;
    auto &changed = r.Resources.get<CookChanges>().States;
    std::vector<store::Hash128> referenced{states.begin(), states.end()};
    for (const auto entity : changed) {
        if (!r.valid(entity)) continue;
        [&]<typename... Ts>(TypeList<Ts...>) { (..., [&] { if (const auto *held = r.try_get<const Ts>(entity)) AddStates(*held, referenced); }()); }(StateHolders{});
    }
    SortStates(referenced);
    if (r.Resources.get<MeshStore>().RecordKeptStates(referenced)) changed.clear();
}

void ReopenSourceState(state::Registry &r, state::Entity mesh_entity) {
    using namespace graph;
    const auto *evaluated = r.try_get<const EvaluatedMesh>(mesh_entity);
    const auto tip = evaluated && evaluated->Tip.size() == 1u && r.valid(evaluated->Tip.front()) ? evaluated->Tip.front() : state::Null;
    const auto *source = tip != state::Null ? r.try_get<const SourceState>(tip) : nullptr;
    if (source && source->StoreId == evaluated->StoreId && source->State != store::Hash128{}) r.replace<SourceState>(tip, store::Hash128{}, source->StoreId);
}

void NoteImageTextures(state::Registry &r, std::span<const state::Entity> images) {
    auto &textures = r.Resources.get<graph::CookChanges>().Textures;
    for (const auto image : images) textures.emplace(image);
}
void InvalidatePorts(state::Registry &r, state::Entity owner) { r.Resources.get<graph::CookChanges>().Graph.emplace(owner); }
void InvalidateNode(state::Registry &r, state::Entity node) { r.Resources.get<graph::CookChanges>().Inputs.emplace(node); }

bool CooksDependOnEarlierCooks(const state::Registry &r) { return r.Resources.get<const graph::CookPass>().DependsOnEarlierCooks; }
void ClearCookDependence(state::Registry &r) { r.Resources.get<graph::CookPass>().DependsOnEarlierCooks = false; }

void EndCookStep(state::Registry &r) {
    r.clear<graph::StagedNode>();
    r.Resources.get<graph::CookPass>().Exact.clear();
}

namespace graph {
namespace {
const OccurrenceImage *HeldBy(state::Registry &r, state::Entity mesh, std::span<const state::Entity> path) {
    const std::pair key{mesh, NodePath{path.begin(), path.end()}};
    if (!CurrentImages(r).Images.contains(key)) {
        // Evaluate dependencies at the cook frame and restore mesh storage afterward.
        const auto *compiled = r.try_get<const CookPlan>(mesh);
        const auto node = compiled ? IndexOf(*compiled, path) : NoNode;
        if (node == NoNode || !HoldsImage(r, *compiled, node)) return {};
        auto plan = *compiled;
        plan.ResultNode = NoNode;
        Demand(plan, std::array{node});
        EvaluateAndRestore(r, std::array{std::pair<state::Entity, const CookPlan *>{mesh, &plan}}, r.Resources.get<const CookTime>().Frame, RunMode::Display, [](const auto &) {});
        CurrentImages(r).Images.try_emplace(key);
    }
    return &CurrentImages(r).Images.at(key);
}
} // namespace

std::optional<ImageTextures> OccurrenceImageOf(state::Registry &r, state::Entity mesh, std::span<const state::Entity> path) {
    const auto *held = HeldBy(r, mesh, path);
    if (!held || !held->Views) return {};
    const auto &views = *held->Views;
    return ImageTextures{*views.Texture, *views.Shown, views.Texture.Extent.Width, views.Texture.Extent.Height, held->Views};
}
std::optional<std::string> OccurrenceTextOf(state::Registry &r, state::Entity mesh, std::span<const state::Entity> path) {
    const auto *held = HeldBy(r, mesh, path);
    return held ? held->Text : std::nullopt;
}
} // namespace graph
