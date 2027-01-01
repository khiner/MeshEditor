#include "render/RayTracingScene.h"
#include "Profile.h"
#include "TransformMath.h"
#include "armature/ArmatureComponents.h"
#include "gpu/RayTracingRecord.h"
#include "metal/MetalCpp.h"
#include "render/GpuBufferOps.h"
#include "render/ObjectGeometry.h"
#include "render/Pipelines.h"
#include "state/Registry.h"
#include "viewport/SurfaceFrame.h"
#include <Metal/MTL4AccelerationStructure.hpp>

namespace {
using Heap = mtl::Resident<MTL::Heap>;
struct Structure {
    std::shared_ptr<Heap> Owner;
    NS::SharedPtr<MTL::AccelerationStructure> Handle;
    uint64_t BuildBytes{}, RefitBytes{};
    uint64_t ScratchBytes(bool refit) const { return refit ? RefitBytes : BuildBytes; }
};

struct StructurePool {
    std::vector<std::weak_ptr<Heap>> Heaps;
    uint64_t SlabBytes{256u << 10};

    Structure Allocate(const mtl::Context &ctx, MTL::AccelerationStructureSizes sizes) {
        const auto bytes = sizes.accelerationStructureSize;
        const auto allocate = [&](std::shared_ptr<Heap> heap) -> Structure {
            auto handle = NS::TransferPtr((*heap)->newAccelerationStructure(bytes));
            return {std::move(heap), std::move(handle), sizes.buildScratchBufferSize, sizes.refitScratchBufferSize};
        };
        // Metal rejects a request larger than the heap, even for a trial allocation.
        if (auto heap = Heaps.empty() ? nullptr : Heaps.back().lock(); heap && bytes <= (*heap)->size()) {
            if (auto result = allocate(std::move(heap)); result.Handle) return result;
        }
        std::erase_if(Heaps, [](const auto &h) { return h.expired(); });
        const auto required = ctx.Device->heapAccelerationStructureSizeAndAlign(bytes);
        for (auto &candidate : Heaps) {
            auto heap = candidate.lock();
            if ((*heap)->maxAvailableSize(required.align) < required.size) continue;
            if (auto result = allocate(std::move(heap)); result.Handle) {
                std::swap(candidate, Heaps.back());
                return result;
            }
        }
        const auto desc = NS::TransferPtr(MTL::HeapDescriptor::alloc()->init());
        desc->setStorageMode(MTL::StorageModePrivate);
        desc->setSize(std::max<uint64_t>(SlabBytes, required.size));
        auto native = NS::TransferPtr(ctx.Device->newHeap(desc.get()));
        if (!native) throw std::runtime_error("Could not allocate ray tracing heap");
        auto result = allocate(std::make_shared<Heap>(ctx, std::move(native)));
        if (!result.Handle) throw std::runtime_error("Could not allocate ray tracing acceleration structure");
        Heaps.push_back(result.Owner);
        SlabBytes = std::min<uint64_t>(SlabBytes * 4, 1u << 20);
        return result;
    }
};

// Concurrent builds need disjoint scratch. Reuse it only after the preceding batch completes.
struct BuildBatch {
    mtl::PassChain &Chain;
    mtl::BufferContext &Context;
    mtl::ComputeEncoder Encoder{};
    std::optional<mtl::Buffer> Scratch;
    uint64_t Used{}, Total{}, Largest{};

    void Plan(uint64_t bytes) {
        Total += (bytes + 255u) & ~uint64_t(255u);
        Largest = std::max(Largest, bytes);
    }
    void Build(const Structure &target, MTL4::AccelerationStructureDescriptor *desc, bool refit, bool top = false) {
        if (!Encoder) Encoder = Chain.BeginAccelerationStructure(MTL::StageDispatch | MTL::StageFragment | MTL::StageAccelerationStructure);
        const auto bytes = target.ScratchBytes(refit);
        if (top || (Scratch && Used + bytes > Scratch->Contents().size())) {
            Encoder->barrierAfterEncoderStages(MTL::StageAccelerationStructure, MTL::StageAccelerationStructure, MTL4::VisibilityOptionDevice);
            Used = 0;
        }
        if (!Scratch || bytes > Scratch->Contents().size()) Scratch.emplace(Context, std::max({bytes, Largest, std::min<uint64_t>(Total, 32u << 20)}), mtl::BufferLifetime::Workspace);
        const MTL4::BufferRange range{(**Scratch)->gpuAddress() + Used, bytes};
        Scratch->UsedSize = std::max(Scratch->UsedSize, Used + bytes);
        Used += (bytes + 255u) & ~uint64_t(255u);
        auto *as = target.Handle.get();
        if (refit) Encoder->refitAccelerationStructure(as, desc, as, range);
        else Encoder->buildAccelerationStructure(as, desc, range);
    }
};
} // namespace
struct RayGeometryCache {
    explicit RayGeometryCache(mtl::BufferContext &ctx) : Data(ctx) {}
    using Key = uint64_t;
    // The triangles or points of one mesh, by vertex handle and shared by its poses.
    struct Primitives {
        // One range contains the triangle handles followed by the packed indices.
        Range Data;
        uint64_t DirectIndices{};
        uint32_t Triangles{};
        uint64_t IndexBytes() const { return size_t(Triangles) * 3u * (IndexType == MTL::IndexTypeUInt16 ? 2 : 4); }
        uint32_t VertexBase{}, VertexCount{};
        MTL::IndexType IndexType{MTL::IndexTypeUInt32};
        std::tuple<uint64_t, uint64_t, uint32_t, uint32_t> Revision{};
        uint64_t Version{}; // Increments when the indices change
        uint32_t Users{};
    };
    struct Geometry {
        Structure Acceleration;
        uint64_t VertexBuffer{};
        decltype(Primitives::Revision) Revision{};
        uint64_t PrimitiveVersion{}, PositionRevision{};
        // Increment the version on build or refit and the history version only on temporal invalidation.
        uint64_t Version{}, HistoryVersion{};
        uint32_t Users{};
    };
    StructurePool Pool;
    BufferArena<uint32_t> Data;
    std::unordered_map<Key, Geometry> Entries;
    std::unordered_map<uint32_t, Primitives> Meshes;
    uint64_t PositionRevision{};
    // Mesh store IDs are dense. All instances of a mesh share its last position update.
    std::vector<uint64_t> PositionUpdates;

    void Release(const Key &key) {
        if (const auto entry = Entries.find(key); entry != Entries.end() && --entry->second.Users == 0u) {
            const auto primitives = Meshes.find(uint32_t(key >> 32));
            if (--primitives->second.Users == 0u) {
                Data.Release(primitives->second.Data);
                Meshes.erase(primitives);
            }
            Entries.erase(entry);
        }
    }
};
std::shared_ptr<RayGeometryCache> MakeRayGeometryCache(mtl::BufferContext &ctx) { return std::make_shared<RayGeometryCache>(ctx); }
uint64_t PositionRevision(const RayGeometryCache &cache) { return cache.PositionRevision; }
void InvalidateRayPositions(RayGeometryCache &cache, uint32_t mesh, bool canonical_geometry) {
    if (mesh == InvalidOffset) return;
    ++cache.PositionRevision;
    if (cache.Entries.empty()) return;
    if (cache.PositionUpdates.size() <= mesh) cache.PositionUpdates.resize(size_t(mesh) + 1u);
    cache.PositionUpdates[mesh] = cache.PositionRevision;
    if (canonical_geometry) {
        const auto it = cache.Entries.find(uint64_t(mesh) << 32 | InvalidOffset);
        if (it != cache.Entries.end()) ++it->second.HistoryVersion;
    }
}

struct RayTracingScene::Storage {
    Storage(const mtl::Context &ctx, std::shared_ptr<RayGeometryCache> cache)
        : Context(ctx), Cache(std::move(cache)), PositionRevision(Cache->PositionRevision),
          Environment(ctx, 2u * sizeof(RayMediumState)) {}
    ~Storage() {
        for (const auto &[key, _] : Versions) Cache->Release(key);
        if (Cache->Entries.empty()) {
            Cache->Data.Reset();
            Cache->PositionUpdates.clear();
        }
    }
    // Keep an immutable empty state for shutter samples with no volumes.
    uint64_t MediumOffset() const { return Volumes ? sizeof(RayMediumState) : 0u; }
    RayMediumState &CameraMedia() { return *reinterpret_cast<RayMediumState *>(Environment.Contents().data() + MediumOffset()); }
    const mtl::Context &Context;
    std::shared_ptr<RayGeometryCache> Cache;
    struct GeometryUse {
        uint64_t Version{}, HistoryVersion{}, Visit{};
    };
    std::unordered_map<RayGeometryCache::Key, GeometryUse> Versions;
    uint64_t Visit{};
    // A camera-dependent cut can only share acceleration structures within this viewport.
    struct Direct {
        RayGeometryCache::Geometry Bounds;
        RayGeometryCache::Primitives Primitives;
        uint64_t Visit{}, Version{};
    };
    std::unordered_map<uint64_t, Direct> DirectMeshes;
    std::weak_ptr<SurfaceFrame> Samples;
    uint64_t SampleVersion{};
    uint64_t Epoch{}, PositionRevision;
    uint64_t Revision{}, GeometryRevision{};
    bool PoseSnapshotValid{}, CapturePose{}, DeformationHistory{};
    mtl::ResidentBuffer PreviousPositions;
    std::vector<uint32_t> PositionBlocks;
    bool PositionLayoutDirty{};
    Structure Top;
    uint64_t LayoutRevision{}, TriangleData{};
    uint32_t SceneSlot{InvalidSlot};
    uint32_t Volumes{};
    std::optional<vec3> MediumOrigin;
    std::vector<uint32_t> InstanceIndex, DirtyTransforms, Moving;
    uint64_t Triangles{}, IndexBytes{}, Compact{};
    void Counters(uint32_t builds, uint32_t refits, bool top) const {
        profile::RecordCounter("RayBlasBuilds", builds);
        profile::RecordCounter("RayBlasRefits", refits);
        profile::RecordCounter("RayTriangles", Triangles);
        profile::RecordCounter("RayTriangleMapBytes", Triangles * sizeof(uint32_t));
        profile::RecordCounter("RayIndexBytes", IndexBytes);
        profile::RecordCounter("RayCompactGeometries", Compact);
        profile::RecordCounter("RayTlasBuilds", top);
    }
    mtl::ResidentBuffer Instances, HitInstances, Environment, Motion, PointBoxes;
};
RayTracingScene::RayTracingScene(const mtl::Context &ctx, std::shared_ptr<RayGeometryCache> cache) : Data(std::make_unique<Storage>(ctx, std::move(cache))) {}
RayTracingScene::~RayTracingScene() = default;
bool RayTracingScene::HasDeformationHistory() const { return Data->DeformationHistory; }
void RayTracingScene::BindPreviousPositions(mtl::Command &cmd) const { cmd.SetBuffer(*Data->PreviousPositions, 0, 12); }
void RayTracingScene::CapturePositions(mtl::PassChain &chain, const GpuBuffers &buffers) {
    auto &out = *Data;
    if (!out.CapturePose) return;
    const auto &source = buffers.PosedPositions.Buffer;
    // One address per source block precedes tightly packed 256-position blocks.
    const size_t map_bytes = (size_t(out.PositionBlocks.back()) + 1u) * sizeof(uint32_t);
    const size_t payload = (map_bytes + sizeof(vec3) - 1u) / sizeof(vec3) * sizeof(vec3);
    const size_t block_bytes = 256u * sizeof(vec3);
    const size_t bytes = payload + out.PositionBlocks.size() * block_bytes;
    if (bytes / sizeof(vec3) > InvalidOffset) throw std::length_error("Ray position history exceeds its address space.");
    if (!out.PreviousPositions || out.PreviousPositions.Length() != bytes) {
        out.PreviousPositions = {out.Context, bytes};
        out.PositionLayoutDirty = true;
    }
    if (out.PositionLayoutDirty) {
        auto *map = reinterpret_cast<uint32_t *>(out.PreviousPositions.Contents().data());
        std::fill_n(map, map_bytes / sizeof(uint32_t), InvalidOffset);
        for (size_t i = 0; i < out.PositionBlocks.size(); ++i)
            map[out.PositionBlocks[i]] = uint32_t(payload / sizeof(vec3) + i * 256u);
        out.PositionLayoutDirty = false;
    }
    const auto copy = chain.BeginBlit(MTL::StageDispatch | MTL::StageAccelerationStructure);
    ForEachIndexRun(out.PositionBlocks, [&](size_t first, size_t count) {
        copy->copyFromBuffer(*source, size_t(out.PositionBlocks[first]) * block_bytes, *out.PreviousPositions, payload + first * block_bytes, count * block_bytes);
    });
    out.PoseSnapshotValid = true;
    out.CapturePose = false;
    profile::RecordCounter("RayPreviousPositionBytes", bytes);
    profile::RecordCounter("RayPreviousPositionCopiedBytes", out.PositionBlocks.size() * block_bytes);
}
void RayTracingScene::TransformChanged(uint32_t slot) {
    if (slot < Data->InstanceIndex.size() && Data->InstanceIndex[slot] != InvalidOffset) Data->DirtyTransforms.push_back(slot);
}
uint32_t RayTracingScene::UpdateCameraMedia(const SceneViewUBO &view, bool shading_changed) {
    auto &out = *Data;
    if (!out.Volumes || (!shading_changed && out.MediumOrigin == view.CameraPosition)) return 0;
    out.MediumOrigin = view.CameraPosition;
    return (out.Volumes + 31u) / 32u;
}
bool RayTracingScene::PreviousCameraInsideMedium() const { return Data->CameraMedia().Count != 0u; }
uint32_t RayTracingScene::InstanceCount() const { return Data->Top.Handle && Data->Instances ? uint32_t(Data->Instances.Length() / sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor)) : 0u; }
MTL::ResourceID RayTracingScene::StructureOf(uint32_t slot) const {
    const auto index = slot < Data->InstanceIndex.size() ? Data->InstanceIndex[slot] : InvalidOffset;
    return index < InstanceCount() ? reinterpret_cast<const MTL::IndirectAccelerationStructureInstanceDescriptor *>(Data->Instances.Contents().data())[index].accelerationStructureID : MTL::ResourceID{};
}
uint64_t RayTracingScene::Revision() const { return Data->Revision; }
uint64_t RayTracingScene::GeometryRevision() const { return Data->GeometryRevision; }

void RayTracingScene::Bind(mtl::Command &cmd, uint64_t hit_instances) const {
    cmd.Arguments()->setResource(Data->Top.Handle->gpuResourceID(), 5);
    cmd.FragmentArguments()->setResource(Data->Top.Handle->gpuResourceID(), 5);
    cmd.SetAddress(hit_instances, 6);
    cmd.SetBuffer(*Data->Environment, Data->MediumOffset(), 8);
    cmd.SetAddress(Data->Motion ? Data->Motion.Address() : 0u, 10);
}
uint64_t RayTracingScene::Build(mtl::PassChain &chain, const MeshStore &meshes, const GpuBuffers &buffers, const SceneViewUBO &view, std::span<const PBRMaterial> materials, std::span<const uint8_t> states, const state::Registry &registry, const MainPipeline &pipelines, const std::shared_ptr<SurfaceFrame> &surfaces) {
    const profile::CpuScope scope{"BuildRayTracingScene"};
    // Frame submissions complete before the next frame mutates the shared scene arenas.
    auto &out = *Data;
    auto &cache = *out.Cache;
    const auto &ctx = out.Context;
    // History can restore the same mesh handles. Reconcile placements and abandon
    // temporal history, but retain the geometry whose store records did not change.
    const bool restored = std::exchange(out.Epoch, registry.Epoch) != registry.Epoch;
    if (restored) out.PoseSnapshotValid = false;
    const bool positions_changed = std::exchange(out.PositionRevision, cache.PositionRevision) != cache.PositionRevision;
    uint32_t builds{}, refits{};
    bool geometry_updated{}, history_invalid = restored, has_pose{};
    out.DeformationHistory = out.CapturePose = false;
    const auto instances = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>();
    const auto *pose = buffers.RenderPoseFor(view);
    const auto samples = surfaces && !pose && surfaces->Trace && surfaces->Records.Slot() == view.SurfaceMeshes && !surfaces->Published.empty() ? surfaces : nullptr;
    const auto version = samples ? samples->Version : 0;
    if (out.SampleVersion != version || out.Samples.lock() != samples) {
        if (out.Samples.lock() != samples) out.DirectMeshes.clear();
        out.Samples = samples;
        out.SampleVersion = version;
        geometry_updated = history_invalid = true;
    }
    const auto transforms = (pose ? *pose->Transforms : buffers.Instances.TransformBuffer).GetSpan<Affine>();
    BuildBatch batch{chain, buffers.Ctx};
    const auto build_top = [&](uint64_t instances, uint64_t bytes, uint64_t count, bool resize) {
        const auto desc = NS::TransferPtr(MTL4::InstanceAccelerationStructureDescriptor::alloc()->init());
        desc->setInstanceDescriptorType(MTL::AccelerationStructureInstanceDescriptorTypeIndirect);
        desc->setInstanceDescriptorStride(sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor));
        desc->setInstanceDescriptorBuffer({instances, bytes});
        desc->setInstanceCount(count);
        if (resize) {
            const profile::CpuScope alloc{"RayTopAllocate"};
            const auto sizes = ctx.Device->accelerationStructureSizes(desc.get());
            // An earlier shutter sample can still reference the previous allocation in this command.
            if (!out.Top.Handle || out.Top.Handle->size() < sizes.accelerationStructureSize) {
                if (pose && out.Top.Handle) chain.Cmd.Keep(std::make_shared<Structure>(std::move(out.Top)));
                out.Top = cache.Pool.Allocate(ctx, sizes);
            } else out.Top.BuildBytes = sizes.buildScratchBufferSize;
        }
        // Encoding the top-level build also flushes queued bottom-level builds on Metal.
        const profile::CpuScope encode{"EncodeRayTop"};
        batch.Build(out.Top, desc.get(), false, true);
    };
    using Descriptor = MTL::IndirectAccelerationStructureInstanceDescriptor;
    const auto motion_of = [&](uint32_t slot, uint32_t identity, const Descriptor &old, bool deformed) {
        const auto previous = std::bit_cast<Affine>(old.transformationMatrix);
        const auto delta = previous == transforms[slot] ? mat4{1} : ToMatrix(previous) * numeric::Inverse(ToMatrix(transforms[slot]));
        if (deformed || previous != transforms[slot]) out.Moving.push_back(slot);
        return RayMotionTransform{delta, numeric::Transpose(numeric::Inverse(ToMat3(delta))), deformed ? RayMotionDeformed : RayMotionRigid, identity};
    };

    // Only a singular transform can add or remove an instance without a layout change.
    constexpr uint32_t singular = InvalidOffset - 1;
    const auto data = [&] { return *cache.Data.Buffer ? (*cache.Data.Buffer)->gpuAddress() : 0u; };
    if (!geometry_updated && !pose && !restored && !positions_changed && out.Top.Handle && out.TriangleData == data() && out.SceneSlot == view.InstanceStateSlot && out.LayoutRevision == buffers.RayLayoutRevision &&
        !std::ranges::any_of(out.DirtyTransforms, [&](uint32_t slot) { return out.InstanceIndex[slot] == singular || !Invertible(transforms[slot]); })) {
        bool changed = false;
        if (!out.DirtyTransforms.empty() || !out.Moving.empty()) {
            SortUnique(out.DirtyTransforms);
            auto *motion = reinterpret_cast<RayMotionTransform *>(out.Motion.Contents().data());
            auto *descriptors = reinterpret_cast<Descriptor *>(out.Instances.Contents().data());
            for (const auto slot : out.Moving) motion[slot] = {.Valid = RayMotionRigid, .Identity = motion[slot].Identity};
            out.Moving.clear();
            for (const auto slot : out.DirtyTransforms) {
                auto &descriptor = descriptors[out.InstanceIndex[slot]];
                if (std::bit_cast<Affine>(descriptor.transformationMatrix) == transforms[slot]) continue;
                motion[slot] = motion_of(slot, motion[slot].Identity, descriptor, false);
                descriptor.transformationMatrix = std::bit_cast<decltype(descriptor.transformationMatrix)>(transforms[slot]);
                if (descriptor.mask & 2u) out.MediumOrigin.reset();
                changed = true;
            }
            out.DirtyTransforms.clear();
            if (changed) {
                build_top(out.Instances.Address(), out.Instances.Length(), InstanceCount(), false);
                ++out.Revision;
            }
        }
        out.Counters(0, 0, changed);
        return out.Instances ? out.HitInstances.Address() : 0u;
    }
    out.SceneSlot = pose ? InvalidSlot : view.InstanceStateSlot;
    out.LayoutRevision = buffers.RayLayoutRevision;
    out.InstanceIndex.assign(instances.size(), InvalidOffset);
    // Raster visibility can still include a flattened instance that has no invertible ray placement.
    const auto motion_bytes = instances.size() * sizeof(RayMotionTransform);
    if (motion_bytes && (!out.Motion || out.Motion.Length() != motion_bytes)) {
        out.Motion = {ctx, motion_bytes};
        history_invalid = true;
    }
    auto *motion = motion_bytes ? reinterpret_cast<RayMotionTransform *>(out.Motion.Contents().data()) : nullptr;
    out.Moving.clear();
    out.DirtyTransforms.clear();
    out.MediumOrigin.reset();
    out.Volumes = 0u;
    // Share BLAS for identical deformation inputs but preserve per-instance transforms, hit identities and position history.
    std::map<uint32_t, uint32_t> armature_counts;
    for (const auto [_, armature] : registry.view<const ArmaturePoseState>().each()) {
        for (const auto &[dual, ranges] : std::views::enumerate(armature.Palettes))
            for (const auto range : ranges)
                if (range.Count) armature_counts.emplace(range.Offset | (dual ? DualQuaternionBit : 0u), range.Count);
    }
    const auto armature_values = (pose ? *pose->ArmatureDeform : buffers.ArmatureDeformBuffer.Buffer).GetSpan<mat4>();
    const auto morph_values = (pose ? *pose->MorphWeights : buffers.ActiveShapes).GetSpan<uint32_t>();
    struct Inputs {
        uint32_t Mesh, Method;
        std::span<const std::byte> Skin, Morph;
        bool operator<(const Inputs &b) const {
            if (Mesh != b.Mesh) return Mesh < b.Mesh;
            if (Method != b.Method) return Method < b.Method;
            if (const auto cmp = std::lexicographical_compare_three_way(Skin.begin(), Skin.end(), b.Skin.begin(), b.Skin.end()); cmp != 0) return cmp < 0;
            return std::ranges::lexicographical_compare(Morph, b.Morph);
        }
    };
    std::map<Inputs, uint32_t> pose_equivalents;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> position_roots;
    std::vector<uint32_t> position_blocks;

    if (pose) out.PoseSnapshotValid = false;
    const auto slots = states.empty() ? std::span<const uint32_t>{} : buffers.GpuInstanceSlots.GetSpan<uint32_t>();
    std::vector<Descriptor> native;
    std::vector<RayTracingInstance> mappings;
    // Keep one entry per geometry across layout changes and shutter samples.
    ++out.Visit;
    // For opaque instances match RayHitAccepted with hardware back-face culling.
    struct InstanceOptions {
        bool Surface, Volume, Opaque, Cull;
    };
    MeshMaterialCache<InstanceOptions> instance_options{meshes};
    out.Triangles = out.IndexBytes = out.Compact = 0;
    struct PendingBuild {
        RayGeometryCache::Geometry *Target;
        const RayGeometryCache::Primitives *Primitives;
        uint32_t FirstPoint;
        bool Refit;
    };
    std::vector<PendingBuild> pending;
    std::vector<std::pair<const RayGeometryCache::Geometry *, const RayGeometryCache::Primitives *>> placed;
    std::vector<RayPointJob> point_jobs;
    std::vector<uint32_t> words;
    uint32_t point_count{};
    native.reserve(slots.size());
    mappings.reserve(slots.size());
    placed.reserve(slots.size());
    for (const auto slot : slots) {
        const auto &instance = instances[slot];
        if (instance.Mesh == InvalidOffset || (states[slot] & InstanceStateHidden)) continue;
        const auto *record = meshes.TryGet(instance.Mesh);
        if (!record || !Traceable(meshes, *record)) continue;
        const auto *sampled = samples ? samples->Sampled(samples->DrawId(slot, instance.Mesh)) : nullptr;
        const auto root = sampled ? InvalidOffset : instance.FirstPosition;
        uint32_t geometry_root = root;
        if (root != InvalidOffset) {
            auto [entry, inserted] = position_roots.try_emplace({instance.Mesh, root}, root);
            if (!inserted) geometry_root = entry->second;
            else {
                const auto matrix_count = armature_counts.find(instance.ArmatureDeformOffset);
                Inputs inputs{instance.Mesh, instance.ArmatureDeformOffset & DualQuaternionBit, {}, {}};
                if (matrix_count != armature_counts.end()) inputs.Skin = std::as_bytes(armature_values.subspan(instance.ArmatureDeformOffset & ~DualQuaternionBit, matrix_count->second));
                const auto weights = instance.MorphWeightsOffset;
                if (weights != InvalidOffset) inputs.Morph = std::as_bytes(morph_values.subspan(weights, 1 + 2 * morph_values[weights]));
                const auto display = meshes.Render().MeshRecords.Get({instance.Mesh, 1u})[0].Display.Flags;
                if (!(display & uint32_t(MeshletInstanceFlag::Displaced)) && (!inputs.Skin.empty() || !inputs.Morph.empty())) geometry_root = pose_equivalents.try_emplace(inputs, root).first->second;
                entry->second = geometry_root;
                const auto block = root / MeshElementBlockSize;
                position_blocks.append_range(std::views::iota(block, block + record->Vertices.Blocks.Values.Count));
            }
        }
        const auto points = record->PointData.Count ? record->Vertices.Count : 0u;
        decltype(placed)::value_type placement;
        if (sampled) {
            // Compatible instances share a layout even when the mesh record or the packed offsets change.
            const auto range = sampled->Triangles;
            auto &draw = out.DirectMeshes[sampled->Layout];
            auto &p = draw.Primitives;
            auto &g = draw.Bounds;
            if (draw.Visit != out.Visit) {
                draw.Visit = out.Visit;
                // A hidden placement may have missed several resamples of this cut.
                if (!g.Acceleration.Handle || draw.Version != sampled->GeometryVersion) {
                    const bool refit = bool(g.Acceleration.Handle);
                    draw.Version = sampled->GeometryVersion;
                    const auto &s = samples->Output;
                    p.DirectIndices = (*s.RayIndices)->gpuAddress() + size_t(range.Offset) * sizeof(uvec3);
                    p.Triangles = range.Count;
                    p.VertexCount = s.Positions.Count<vec3>();
                    g.VertexBuffer = (*s.Positions)->gpuAddress();
                    pending.push_back({&g, &p, 0, refit});
                    if (refit) ++refits;
                    else ++builds;
                    geometry_updated = history_invalid = true;
                }
                out.Triangles += p.Triangles;
                out.IndexBytes += p.IndexBytes();
            }
            placement = {&g, &p};
        } else {
            const auto key = uint64_t(instance.Mesh) << 32 | geometry_root;
            const auto [entry, added] = cache.Entries.try_emplace(key);
            auto &cached = entry->second;
            auto &primitives = cache.Meshes[instance.Mesh];
            primitives.Users += added;
            auto &used = out.Versions[key];
            if (used.Visit != out.Visit) {
                const bool posed = geometry_root != InvalidOffset;
                const auto &vertices = posed ? buffers.PosedPositions.Buffer : meshes.Arenas().Vertices.Buffer;
                const auto first_vertex = posed ? geometry_root : meshes.Arenas().Vertices.Base(record->Vertices);
                const auto revision = std::tuple{record->MeshletRevision, meshes.GetDerived(instance.Mesh).NormalRevision, record->TriangleData.Revision, record->Vertices.Revision};
                const bool same_geometry = cached.Acceleration.Handle && cached.Revision == revision;
                has_pose |= posed;
                history_invalid |= posed && !out.PoseSnapshotValid;
                if (primitives.Version && primitives.Revision == revision) {
                    // Another pose or view stored this mesh's primitives.
                } else if (points) {
                    if (primitives.VertexCount != points || primitives.Triangles) ++primitives.Version;
                    cache.Data.Release(primitives.Data);
                    primitives.Data = {};
                    primitives.Triangles = 0;
                    primitives.VertexCount = points;
                } else {
                    const TriangleVertexView triangles{meshes.GetTriangleCorners(instance.Mesh), meshes.GetHandleValues(instance.Mesh, MeshStore::ElementDomain::Halfedge, meshes.Arenas().FaceCorners)};
                    const auto count = record->TriangleData.Count;
                    words.clear();
                    words.reserve(std::bit_ceil(4ull * count));
                    words.resize(count);
                    uint32_t next = 0;
                    meshes.Arenas().Triangles.ForEach(record->TriangleData, [&](ElementHandle h, uint32_t) {
                        words[next++] = h.Value;
                        for (const auto vertex : triangles.TriangleAtHandle(h.Value)) words.push_back(vertex);
                    });
                    const auto indices = std::span{words}.subspan(count);
                    const auto [first, last] = std::ranges::minmax(indices);
                    const bool compact = last - first <= UINT16_MAX;
                    const uint32_t base = compact ? first : 0u;
                    const auto type = compact ? MTL::IndexTypeUInt16 : MTL::IndexTypeUInt32;
                    if (compact) {
                        // Pack pairs in place, padding the last word for an odd triangle count.
                        for (size_t i = 0; i < indices.size(); i += 2) {
                            const auto high = i + 1 < indices.size() ? indices[i + 1] - base : 0u;
                            indices[i / 2] = (indices[i] - base) | (high << 16);
                        }
                        words.resize(count + (indices.size() + 1) / 2);
                    }
                    const bool same_indices = primitives.Triangles == count && primitives.IndexType == type && primitives.VertexBase == base &&
                        std::ranges::equal(cache.Data.Get(primitives.Data).subspan(count), std::span{words}.subspan(count));
                    if (same_indices) std::copy_n(words.begin(), count, cache.Data.GetMutable(primitives.Data).begin());
                    else {
                        cache.Data.Update(primitives.Data, words);
                        ++primitives.Version;
                    }
                    primitives.IndexType = type;
                    primitives.VertexBase = base;
                    primitives.VertexCount = last - base + 1u;
                    primitives.Triangles = count;
                }
                primitives.Revision = revision;
                out.Triangles += primitives.Triangles;
                out.IndexBytes += primitives.IndexBytes();
                out.Compact += primitives.IndexType == MTL::IndexTypeUInt16;
                const auto update = instance.Mesh < cache.PositionUpdates.size() ? cache.PositionUpdates[instance.Mesh] : 0u;
                // The pose prepass rewrites the same positions for each shutter sample.
                // Its last contents must also be refitted when returning to the live frame.
                const bool sampled = pose && posed;
                if (!same_geometry || sampled || cached.PositionRevision != update) {
                    const bool refit = cached.PrimitiveVersion == primitives.Version && cached.Acceleration.Handle;
                    pending.push_back({&cached, &primitives, point_count, refit});
                    if (points) {
                        point_jobs.push_back({slot, point_count, points});
                        point_count += points;
                    }
                    if (refit) ++refits;
                    else ++builds;
                    cached.VertexBuffer = (*vertices)->gpuAddress() + uint64_t(first_vertex) * sizeof(vec3);
                    cached.Revision = revision;
                    cached.PrimitiveVersion = primitives.Version;
                    cached.PositionRevision = sampled ? UINT64_MAX : update;
                    ++cached.Version;
                    if (!same_geometry) ++cached.HistoryVersion;
                }
                if (!used.Version) ++cached.Users;
                geometry_updated |= used.Version != cached.Version;
                history_invalid |= !used.Version || used.HistoryVersion != cached.HistoryVersion;
                used = {cached.Version, cached.HistoryVersion, out.Visit};
            }
            placement = {&cached, &primitives};
        }
        const auto &transform = transforms[slot];
        if (!Invertible(transform)) {
            out.InstanceIndex[slot] = singular;
            motion[slot] = {};
            continue;
        }
        out.InstanceIndex[slot] = uint32_t(native.size());
        auto &descriptor = native.emplace_back();
        descriptor.transformationMatrix = std::bit_cast<decltype(descriptor.transformationMatrix)>(transform);
        const auto [surface, volume, opaque, cull] = instance_options.Get(instance, [&] {
            if (points && meshes.HasSplats(instance.Mesh)) return InstanceOptions{.Surface = true};
            bool surface = false, volume = false;
            // Edit-mode hidden faces need `RayHitAccepted` to reject them.
            // Opaque instances require uniform sidedness for hardware culling.
            bool opaque = !points && view.InteractionMode != InteractionMode::Edit, cull = !points, double_sided = true;
            ForEachTriangleMaterial(meshes, buffers, *record, instance.MaterialOffset, [&](uint32_t index) {
                const auto &material = materials[index];
                const bool transmissive = Transmissive(material);
                surface |= HasSurface(material);
                opaque &= material.AlphaMode == MaterialAlphaMode::Opaque && !transmissive && HasSurface(material);
                volume |= !points && SolidMedium(material);
                cull &= !material.DoubleSided && !volume;
                double_sided &= material.DoubleSided;
            });
            return InstanceOptions{surface, volume, opaque && (cull || double_sided), cull};
        });
        // Rays pass a mesh without a surface, whose structure still bounds its volume.
        descriptor.mask = surface ? 1u | (volume ? 2u : 0u) : 0u;
        descriptor.options = (opaque ? MTL::AccelerationStructureInstanceOptionOpaque : MTL::AccelerationStructureInstanceOptionNonOpaque) |
            (cull ? MTL::AccelerationStructureInstanceOptionNone : MTL::AccelerationStructureInstanceOptionDisableTriangleCulling);
        placed.push_back(placement);
        mappings.push_back({0u, slot, volume ? out.Volumes++ : InvalidOffset});
    }
    // Other viewports also share the BLAS just refitted to the shutter pose.
    if (pose && has_pose) ++cache.PositionRevision;
    if (point_count) {
        if (!out.PointBoxes || out.PointBoxes.Length() < point_count * sizeof(AABB)) {
            if (pose && out.PointBoxes) chain.Cmd.Keep(std::make_shared<mtl::ResidentBuffer>(std::move(out.PointBoxes)));
            out.PointBoxes = {ctx, point_count * sizeof(AABB)};
        }
        const auto compute = chain.BeginCompute("RayPointBounds", MTL::StageDispatch | MTL::StageAccelerationStructure);
        pipelines.RayPointBounds.Bind(compute);
        chain.Cmd.SetBuffer(buffers.Ctx.Slots.Table(), 0, 0);
        chain.Cmd.SetBytes(uint32_t(point_jobs.size()), 1);
        chain.Cmd.SetBytes(view, 2);
        chain.Cmd.SetBytes(std::as_bytes(std::span{point_jobs}), 3);
        chain.Cmd.SetBuffer(*out.PointBoxes, 0, 4);
        compute->dispatchThreads({point_count, 1, 1}, {128, 1, 1});
    }
    out.TriangleData = data();
    if (!pending.empty()) {
        const auto geometry = NS::TransferPtr(MTL4::AccelerationStructureTriangleGeometryDescriptor::alloc()->init());
        geometry->setVertexStride(sizeof(vec3));
        geometry->setVertexFormat(MTL::AttributeFormatFloat3);
        geometry->setOpaque(true);
        // Invoke the intersection function once per triangle per ray to avoid multiplying blended shadows twice.
        geometry->setAllowDuplicateIntersectionFunctionInvocation(false);
        const auto boxes = NS::TransferPtr(MTL4::AccelerationStructureBoundingBoxGeometryDescriptor::alloc()->init());
        boxes->setBoundingBoxStride(sizeof(AABB));
        boxes->setIntersectionFunctionTableOffset(1);
        boxes->setAllowDuplicateIntersectionFunctionInvocation(false);
        const auto descriptor = [](const NS::Object *object) {
            auto desc = NS::TransferPtr(MTL4::PrimitiveAccelerationStructureDescriptor::alloc()->init());
            desc->setGeometryDescriptors(NS::TransferPtr(NS::Array::alloc()->init(&object, 1)).get());
            desc->setUsage(MTL::AccelerationStructureUsageRefit);
            return desc;
        };
        const auto triangles = descriptor(geometry.get()), points = descriptor(boxes.get());
        const auto configure = [&](const PendingBuild &build) {
            const auto &g = *build.Primitives;
            if (!g.Triangles) {
                boxes->setBoundingBoxBuffer({out.PointBoxes.Address() + build.FirstPoint * sizeof(AABB), g.VertexCount * sizeof(AABB)});
                boxes->setBoundingBoxCount(g.VertexCount);
                return points.get();
            }
            geometry->setVertexBuffer({build.Target->VertexBuffer + size_t(g.VertexBase) * sizeof(vec3), size_t(g.VertexCount) * sizeof(vec3)});
            geometry->setIndexBuffer({g.DirectIndices ? g.DirectIndices : out.TriangleData + size_t(g.Data.Offset + g.Triangles) * sizeof(uint32_t), g.IndexBytes()});
            geometry->setIndexType(g.IndexType);
            geometry->setTriangleCount(g.Triangles);
            return triangles.get();
        };
        std::tuple<uint32_t, uint32_t, MTL::IndexType> previous{};
        MTL::AccelerationStructureSizes sizes{};
        {
            const profile::CpuScope alloc{"AllocateRayStructures"};
            for (const auto &build : pending) {
                auto &g = *build.Target;
                if (!build.Refit) {
                    const auto &p = *build.Primitives;
                    const auto layout = std::tuple{p.Triangles, p.VertexCount, p.IndexType};
                    if (layout != previous) sizes = ctx.Device->accelerationStructureSizes(configure(build));
                    previous = layout;
                    g.Acceleration = cache.Pool.Allocate(ctx, sizes);
                }
                batch.Plan(g.Acceleration.ScratchBytes(build.Refit));
            }
        }
        const profile::CpuScope encode{"EncodeRayStructures"};
        for (const auto &build : pending) batch.Build(build.Target->Acceleration, configure(build), build.Refit);
    }
    for (size_t i = 0; i < placed.size(); ++i) {
        const auto [geometry, primitives] = placed[i];
        native[i].accelerationStructureID = geometry->Acceleration.Handle->gpuResourceID();
        if (primitives->Triangles && !primitives->DirectIndices) mappings[i].Triangles = out.TriangleData + size_t(primitives->Data.Offset) * sizeof(uint32_t);
    }
    if (!pose) std::erase_if(out.DirectMeshes, [&](const auto &entry) { return entry.second.Visit != out.Visit; });
    // Poses can split or merge deformation groups. Keep their geometry and triangle
    // ranges through the shutter, then release unused groups on the next live frame.
    if (!pose) std::erase_if(out.Versions, [&](const auto &entry) {
        if (entry.second.Visit == out.Visit) return false;
        cache.Release(entry.first);
        history_invalid = true;
        return true;
    });
    SortUnique(position_blocks);
    if (out.PositionBlocks != position_blocks) {
        out.PositionBlocks = std::move(position_blocks);
        out.PositionLayoutDirty = true;
        history_invalid = true;
    }
    profile::RecordCounter("RayPositionNamespaces", position_roots.size());
    profile::RecordCounter("RayDistinctPoseInputs", pose_equivalents.size());
    if (native.empty()) {
        // Use an empty structure for misses when retaining the previous frame's features.
        // Supply a valid unused buffer because Metal rejects null instance buffers.
        if (!out.Top.Handle || out.Instances) {
            out.Instances = {};
            build_top(out.Environment.Address(), out.Environment.Length(), 0u, true);
            ++out.Revision;
            ++out.GeometryRevision;
        }
        out.PreviousPositions = {};
        out.PoseSnapshotValid = false;
        return {};
    }
    const auto upload = [&](mtl::ResidentBuffer &buffer, std::span<const std::byte> bytes) {
        if (!buffer || buffer.Length() != bytes.size()) buffer = {ctx, bytes.size()};
        else if (std::ranges::equal(buffer.Contents(), bytes)) return false;
        std::memcpy(buffer.Contents().data(), bytes.data(), bytes.size());
        return true;
    };
    const auto native_bytes = BytesOf(native);
    const auto hit_bytes = BytesOf(mappings);
    const bool mappings_changed = upload(out.HitInstances, hit_bytes);
    const bool resize_top = InstanceCount() != native.size();
    bool identity_changed = false;
    // Identify placed entities by owner object, node base and offset because Derived generations wrap.
    const state::Block *block = nullptr;
    const auto identity = [&](state::Entity owner) {
        if (!state::IsDerived(owner)) return state::Integral(owner);
        if (!block || state::EntitySlot(owner) - block->First >= block->Size()) block = registry.BlockOf(owner);
        if (!block) return state::Integral(owner);
        const auto offset = state::EntitySlot(owner) - block->First;
        return state::Integral(block->Owner) ^ state::Integral(block->Bases[offset / block->Count]) * 0x85ebca6bu ^ (offset + 1u) * 0x9e3779b1u;
    };
    const bool reproject = !pose && !history_invalid && !mappings_changed && out.Instances;
    const auto *previous = reproject ? reinterpret_cast<const Descriptor *>(out.Instances.Contents().data()) : nullptr;
    for (size_t i = 0; i < mappings.size(); ++i) {
        const auto slot = mappings[i].InstanceSlot;
        const auto id = identity(buffers.Instances.Owners[slot]);
        identity_changed |= motion[slot].Identity != id;
        const bool deformed = previous && instances[slot].FirstPosition != InvalidOffset;
        motion[slot] = previous ? motion_of(slot, id, previous[i], deformed) : RayMotionTransform{.Valid = RayMotionRigid, .Identity = id};
        out.DeformationHistory |= deformed;
    }
    out.CapturePose = has_pose && !pose && (!out.PoseSnapshotValid || positions_changed || history_invalid);
    if (!has_pose) {
        out.PreviousPositions = {};
        out.PositionBlocks.clear();
        out.PoseSnapshotValid = false;
    }
    const bool instances_changed = upload(out.Instances, native_bytes);
    const uint64_t hit_instances = pose ? chain.Cmd.Upload(hit_bytes) : out.HitInstances.Address();
    const bool update_top = !out.Top.Handle || instances_changed || geometry_updated;
    if (update_top || mappings_changed) ++out.Revision;
    if (history_invalid || mappings_changed || identity_changed) ++out.GeometryRevision;
    out.Counters(builds, refits, update_top);
    if (!update_top) return hit_instances;
    // CPU encoding continues through every shutter sample before this command executes.
    build_top(pose ? chain.Cmd.Upload(native_bytes) : out.Instances.Address(), native_bytes.size(), native.size(), resize_top);
    return hit_instances;
}
