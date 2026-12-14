#include "render/RayTracingScene.h"
#include "Profile.h"
#include "armature/ArmatureComponents.h"
#include "gpu/RayEnvironment.h"
#include "gpu/RayTracingRecord.h"
#include "mesh/MeshStore.h"
#include "metal/MetalCpp.h"
#include "numeric/MatrixMath.h"
#include "render/GpuBufferOps.h"
#include "render/ObjectGeometry.h"
#include "render/Pipelines.h"
#include "state/Registry.h"
#include <Metal/MTL4AccelerationStructure.hpp>
#include <map>
#include <set>

namespace {
const MeshStore::Record *TraceableRecord(const MeshStore &meshes, uint32_t id) {
    const auto *record = meshes.TryGet(id);
    if (record && (record->TriangleCount || (record->PointData.Count && meshes.Arenas().Vertices.Count(record->Vertices)))) return record;
    return nullptr;
}

struct Structure {
    mtl::Resident<MTL::AccelerationStructure> Handle;
    mtl::ResidentBuffer Scratch;
    Structure(const mtl::Context &ctx, MTL4::AccelerationStructureDescriptor *desc) {
        const auto sizes = ctx.Device->accelerationStructureSizes(desc);
        Handle = {ctx, NS::TransferPtr(ctx.Device->newAccelerationStructure(sizes.accelerationStructureSize))};
        if (!Handle) throw std::runtime_error("Could not allocate ray tracing acceleration structure");
        Scratch = {ctx, std::max(sizes.buildScratchBufferSize, sizes.refitScratchBufferSize)};
    }
    void Build(mtl::ComputeEncoder encoder, MTL4::AccelerationStructureDescriptor *desc, bool refit = false) {
        const MTL4::BufferRange scratch{Scratch.Address(), Scratch.Length()};
        if (refit) encoder->refitAccelerationStructure(Handle.get(), desc, Handle.get(), scratch);
        else encoder->buildAccelerationStructure(Handle.get(), desc, scratch);
    }
};
} // namespace
struct RayGeometryCache {
    using Key = std::pair<uint32_t, uint32_t>;
    struct Geometry {
        std::unique_ptr<Structure> Acceleration;
        mtl::ResidentBuffer Indices;
        std::pair<uint64_t, uint64_t> VertexBuffer{};
        uint32_t VertexBase{}, VertexCount{};
        MTL::IndexType IndexType{MTL::IndexTypeUInt32};
        std::tuple<uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t> Revision{};
        // The cache's position revisions at the last build or refit.
        uint64_t CanonicalRevision{}, PositionRevision{};
        // The triangle handles in index order, which hit shading reads through each instance's mapping.
        mtl::ResidentBuffer Triangles;
        // Increment the version on build or refit and the history version only on temporal invalidation.
        uint64_t Version{}, HistoryVersion{};
        uint32_t Users{};
    };
    std::map<Key, Geometry> Entries;
    uint64_t Epoch{}, Generation{}, CanonicalRevision{}, PositionRevision{};

    void Release(const Key &key) {
        if (const auto entry = Entries.find(key); entry != Entries.end() && --entry->second.Users == 0u) Entries.erase(entry);
    }
};
std::shared_ptr<RayGeometryCache> MakeRayGeometryCache() { return std::make_shared<RayGeometryCache>(); }
void InvalidateRayPositions(RayGeometryCache &cache, bool canonical_geometry) {
    ++cache.PositionRevision;
    if (canonical_geometry) ++cache.CanonicalRevision;
}

struct RayTracingScene::Storage {
    Storage(const mtl::Context &ctx, std::shared_ptr<RayGeometryCache> cache)
        : Context(ctx), Cache(std::move(cache)), Generation(Cache->Generation), CanonicalRevision(Cache->CanonicalRevision), PositionRevision(Cache->PositionRevision),
          Environment(ctx, RayEnvironmentCount * sizeof(float) + sizeof(RayMediumState)) { CameraMedia() = {}; }
    ~Storage() {
        if (Generation != Cache->Generation) return;
        for (const auto &[key, _] : Versions) Cache->Release(key);
    }
    RayMediumState &CameraMedia() { return *reinterpret_cast<RayMediumState *>(Environment.Contents().data() + RayEnvironmentCount * sizeof(float)); }
    const mtl::Context &Context;
    std::shared_ptr<RayGeometryCache> Cache;
    std::map<RayGeometryCache::Key, std::pair<uint64_t, uint64_t>> Versions;
    // The cache's generation and position revisions at the last build.
    uint64_t Generation, CanonicalRevision, PositionRevision;
    uint64_t Revision{}, GeometryRevision{};
    bool PoseSnapshotValid{}, CapturePose{}, DeformationHistory{};
    mtl::ResidentBuffer PreviousPositions;
    std::vector<uint32_t> PositionBlocks;
    bool PositionLayoutDirty{};
    std::unique_ptr<Structure> Top;
    mtl::ResidentBuffer Instances, HitInstances, Environment, Motion, PointBoxes, PointJobs;
};
RayTracingScene::RayTracingScene(const mtl::Context &ctx, std::shared_ptr<RayGeometryCache> cache) : Data(std::make_unique<Storage>(ctx, std::move(cache))) {}
RayTracingScene::~RayTracingScene() = default;
bool RayTracingScene::HasDeformationHistory() const { return Data->DeformationHistory; }
void RayTracingScene::BindPreviousPositions(mtl::Command &cmd) const { cmd.SetBuffer(*Data->PreviousPositions, 0, 12); }
void RayTracingScene::CapturePositions(mtl::PassChain &chain, const GpuBuffers &buffers) {
    auto &out = *Data;
    if (!out.CapturePose) return;
    const auto &source = buffers.PosedPositions.Values.Buffer;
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
bool RayTracingScene::PreviousCameraInsideMedium() const { return Data->CameraMedia().Count != 0u; }
uint32_t RayTracingScene::InstanceCount() const { return Data->Top && Data->Instances ? uint32_t(Data->Instances.Length() / sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor)) : 0u; }
uint64_t RayTracingScene::Revision() const { return Data->Revision; }
uint64_t RayTracingScene::GeometryRevision() const { return Data->GeometryRevision; }

RayTracingMaterials RayTracingMaterialUsage(const MeshStore &meshes, const GpuBuffers &buffers, std::span<const PBRMaterial> materials, std::span<const uint8_t> states, bool classify_casters) {
    RayTracingMaterials usage;
    if (states.empty()) return {};
    const auto instances = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>();
    enum class Casters { None,
                         SingleSided,
                         DoubleSided,
                         Complex };
    std::map<std::pair<uint32_t, uint32_t>, Casters> checked;
    bool single_sided = false, double_sided = false;
    for (const auto slot : buffers.GpuInstanceSlots.GetSpan<uint32_t>()) {
        const auto mesh = instances[slot].Mesh;
        if (mesh == InvalidOffset || (states[slot] & InstanceStateHidden)) continue;
        const auto override_offset = instances[slot].MaterialOffset;
        auto [entry, first] = checked.try_emplace(std::pair{mesh, override_offset}, Casters::None);
        if (!first) {
            if (entry->second == Casters::Complex) usage.ComplexCasterSlots.push_back(slot);
            continue;
        }
        const auto *record = TraceableRecord(meshes, mesh);
        if (!record) continue;
        usage.Traceable = true;
        if (record->PointData.Count) usage.OpaqueSingleSided = usage.OpaqueDoubleSided = false;
        ForEachTriangleMaterial(meshes, buffers, *record, override_offset, [&](uint32_t index) {
            const auto &material = materials[index];
            if (material.AlphaMode == MaterialAlphaMode::Blend) {
                if (!material.Unlit && material.Transmission.Factor > 0.f) usage.BlendedTransmission = true;
                else usage.Coverage = true;
            }
            usage.OpaqueSingleSided &= material.AlphaMode == MaterialAlphaMode::Opaque && !material.DoubleSided;
            usage.OpaqueDoubleSided &= material.AlphaMode == MaterialAlphaMode::Opaque && material.DoubleSided;
            const bool opaque = material.AlphaMode == MaterialAlphaMode::Opaque && (material.Unlit || material.Transmission.Factor == 0.f);
            usage.Opaque |= opaque;
            if (classify_casters) {
                const auto kind = !opaque || record->PointData.Count ? Casters::Complex : material.DoubleSided ? Casters::DoubleSided :
                                                                                                                 Casters::SingleSided;
                entry->second = entry->second == Casters::None || entry->second == kind ? kind : Casters::Complex;
            }
        });
        if (entry->second == Casters::Complex) usage.ComplexCasterSlots.push_back(slot);
        single_sided |= entry->second == Casters::SingleSided;
        double_sided |= entry->second == Casters::DoubleSided;
    }
    if (single_sided == double_sided) usage.ComplexCasterSlots.clear();
    usage.CullOpaqueBackfaces = single_sided;
    return usage;
}
void RayTracingScene::Bind(mtl::Command &cmd, uint64_t hit_instances) const {
    cmd.Arguments()->setResource(Data->Top->Handle->gpuResourceID(), 5);
    cmd.FragmentArguments()->setResource(Data->Top->Handle->gpuResourceID(), 5);
    cmd.SetAddress(hit_instances, 6);
    cmd.SetBuffer(*Data->Environment, 0, 8);
    cmd.SetBuffer(*Data->Motion, 0, 10);
}
uint64_t RayTracingScene::Build(mtl::PassChain &chain, const MeshStore &meshes, const GpuBuffers &buffers, const SceneViewUBO &view, std::span<const PBRMaterial> materials, std::span<const uint8_t> states, std::span<const uint32_t> link_cells, const state::Registry &registry, const MainPipeline &pipelines) {
    const profile::CpuScope scope{"BuildRayTracingScene"};
    // Frame submissions complete before the next frame mutates the shared scene arenas.
    auto &out = *Data;
    auto &cache = *out.Cache;
    const auto &ctx = out.Context;
    if (cache.Epoch != registry.Epoch) {
        cache.Entries.clear();
        cache.Epoch = registry.Epoch;
        ++cache.Generation;
    }
    if (out.Generation != cache.Generation) {
        out.Versions.clear();
        out.Top.reset();
        out.Generation = cache.Generation;
        out.CameraMedia() = {};
        out.PoseSnapshotValid = false;
    }
    const bool positions_changed = std::exchange(out.PositionRevision, cache.PositionRevision) != cache.PositionRevision;
    const bool canonical_geometry_changed = std::exchange(out.CanonicalRevision, cache.CanonicalRevision) != cache.CanonicalRevision;
    uint32_t builds{}, refits{};
    bool geometry_updated{}, history_invalid = canonical_geometry_changed, has_pose{};
    out.DeformationHistory = out.CapturePose = false;
    const auto environment = chain.BeginCompute("RayEnvironment", MTL::StageFragment | MTL::StageDispatch);
    pipelines.RayEnvironmentRows.Bind(environment);
    chain.Cmd.SetBuffer(buffers.Ctx.Slots.Table(), 0, 0);
    chain.Cmd.SetBytes(view.Ibl.SpecularEnvSamplerSlot, 1);
    chain.Cmd.SetBuffer(*out.Environment, 0, 8);
    environment->dispatchThreads({RayEnvironmentRows, 1, 1}, {64, 1, 1});
    mtl::ComputeBarrier(environment);
    pipelines.RayEnvironmentMarginal.Bind(environment);
    environment->dispatchThreads({1, 1, 1}, {1, 1, 1});
    const auto instances = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>();
    const auto *pose = buffers.RenderPoseFor(view);
    // Share BLAS for identical deformation inputs but preserve per-instance transforms, hit identities and position history.
    std::map<uint32_t, uint32_t> armature_counts;
    for (const auto [_, armature] : registry.view<const ArmaturePoseState>().each())
        for (const auto range : armature.GpuDeformRanges)
            if (range.Count) armature_counts.emplace(range.Offset, range.Count);
    const auto armature_values = (pose ? pose->ArmatureDeform : buffers.ArmatureDeformBuffer.Buffer).GetSpan<mat4>();
    const auto morph_values = (pose ? pose->MorphWeights : buffers.MorphWeightBuffer.Buffer).GetSpan<float>();
    std::map<std::pair<uint32_t, std::vector<std::byte>>, uint32_t> pose_equivalents;
    std::set<std::pair<uint32_t, uint32_t>> position_roots;
    std::vector<uint32_t> position_blocks;

    if (pose) out.PoseSnapshotValid = false;
    const auto transforms = (pose ? pose->Transforms : buffers.Instances.TransformBuffer).GetSpan<Transform>();
    const auto meshRecords = meshes.Arenas().Render.MeshRecords.Buffer.GetSpan<MeshRecord>();
    const auto slots = states.empty() ? std::span<const uint32_t>{} : buffers.GpuInstanceSlots.GetSpan<uint32_t>();
    std::vector<MTL::IndirectAccelerationStructureInstanceDescriptor> native;
    std::vector<RayTracingInstance> mappings;
    decltype(out.Versions) used_geometry;
    // The options of each mesh's instances under each material override.
    // For opaque instances match RayHitAccepted with hardware back-face culling.
    std::map<std::pair<uint32_t, uint32_t>, MTL::AccelerationStructureInstanceOptions> instance_options;
    uint64_t ray_triangles{};
    struct PendingBuild {
        Structure *Target;
        NS::SharedPtr<MTL4::PrimitiveAccelerationStructureDescriptor> Descriptor;
        NS::SharedPtr<MTL4::AccelerationStructureBoundingBoxGeometryDescriptor> Boxes;
        bool Refit;
    };
    std::vector<PendingBuild> pending_builds;
    std::vector<RayPointJob> point_jobs;
    uint32_t point_count{};
    mtl::ComputeEncoder encoder{};
    const auto acceleration = [&] {
        if (!encoder.Pass) encoder = chain.BeginAccelerationStructure(MTL::StageDispatch | MTL::StageFragment);
        return encoder;
    };
    for (const auto slot : slots) {
        const auto &instance = instances[slot];
        if (instance.Mesh == InvalidOffset || (states[slot] & InstanceStateHidden)) continue;
        const auto *record = TraceableRecord(meshes, instance.Mesh);
        if (!record) continue;
        const auto root = instance.PositionNamespace != InvalidOffset ? instance.PositionNamespace : meshRecords[instance.Mesh].Display.PositionNamespace;
        uint32_t geometry_root = root;
        if (root != InvalidOffset) {
            const auto &display = meshRecords[instance.Mesh].Display;
            const auto matrix_count = armature_counts.find(instance.ArmatureDeformOffset);
            const bool skinned = display.SkinGroups != 0u;
            const bool morphed = display.MorphDeformOffset != InvalidOffset;
            if ((!skinned || matrix_count != armature_counts.end()) && (!morphed || instance.MorphWeightsOffset != InvalidOffset)) {
                std::vector<std::byte> inputs;
                const std::array counts{skinned ? matrix_count->second : 0u, morphed ? display.MorphTargetCount : 0u};
                inputs.append_range(BytesOf(counts));
                if (skinned) inputs.append_range(std::as_bytes(armature_values.subspan(instance.ArmatureDeformOffset, counts[0])));
                if (morphed) inputs.append_range(std::as_bytes(morph_values.subspan(instance.MorphWeightsOffset, counts[1])));
                if (skinned || morphed) geometry_root = pose_equivalents.try_emplace(std::pair{instance.Mesh, std::move(inputs)}, root).first->second;
            }
            if (position_roots.emplace(instance.Mesh, root).second) {
                const auto positions = buffers.PosedPositions.View(root);
                for (const auto block : meshes.GetBlockList(instance.Mesh, MeshStore::ElementDomain::Vertex).Blocks)
                    position_blocks.push_back(positions.Index(block * 256u) / 256u);
            }
        }
        const auto points = record->PointData.Count ? meshes.Arenas().Vertices.Count(record->Vertices) : 0u;
        const auto key = std::pair{instance.Mesh, geometry_root};
        auto &cached = cache.Entries[key];
        if (const auto [used, first_use] = used_geometry.try_emplace(key); first_use) {
            const auto pose = buffers.PosedPositions.View(geometry_root);
            const auto &vertices = pose.empty() ? meshes.Arenas().Vertices.Buffer : buffers.PosedPositions.Values.Buffer;
            const std::pair<uint64_t, uint64_t> vertex_buffer{(*vertices)->gpuAddress(), vertices.UsedSize};
            const auto revision = std::tuple{record->MeshletRevision, meshes.GetDerived(instance.Mesh).NormalRevision, record->Vertices.Index, record->TriangleData.Index, record->TriangleCount, meshes.Arenas().Vertices.Set(record->Vertices).Revision, pose.empty() ? 0u : buffers.PosedPositions.MappingRevision()};
            const bool same_geometry = cached.Acceleration && cached.VertexBuffer == vertex_buffer && cached.Revision == revision;
            has_pose |= !pose.empty();
            history_invalid |= !pose.empty() && !out.PoseSnapshotValid;
            bool same_indices = true;
            if (!same_geometry && points) {
                same_indices = cached.VertexCount == points && !cached.Triangles;
                cached.VertexCount = points;
                cached.Indices = {};
                cached.Triangles = {};
                cached.Revision = revision;
            } else if (!same_geometry) {
                const TriangleVertexView triangles{meshes.GetTriangleCorners(instance.Mesh), meshes.Arenas().FaceCorners.Buffer.GetSpan<uint32_t>()};
                std::vector<uint32_t> indices, handles;
                meshes.Arenas().Triangles.ForEach(record->TriangleData, [&](ElementHandle h, ElementAddress) {
                    handles.push_back(h.Value);
                    for (const auto vertex : triangles.TriangleAtHandle(h.Value)) {
                        const auto address = meshes.Arenas().Vertices.Address(record->Vertices, ElementHandle{vertex}).Value();
                        indices.push_back(pose.empty() ? address : pose.Index(address));
                    }
                });
                const auto [first, last] = std::ranges::minmax_element(indices);
                const uint32_t base = *first, count = *last - base + 1u;
                const bool compact = count <= uint32_t(UINT16_MAX) + 1u;
                std::vector<uint16_t> compact_indices;
                if (compact) {
                    compact_indices.reserve(indices.size());
                    for (const auto index : indices) compact_indices.push_back(uint16_t(index - base));
                }
                const auto index_type = compact ? MTL::IndexTypeUInt16 : MTL::IndexTypeUInt32;
                const auto index_bytes = compact ? std::as_bytes(std::span{compact_indices}) : std::as_bytes(std::span{indices});
                same_indices = cached.Indices && cached.IndexType == index_type && cached.VertexBase == (compact ? base : 0u) && std::ranges::equal(cached.Indices.Contents(), index_bytes);
                cached.IndexType = index_type;
                cached.VertexBase = compact ? base : 0u;
                cached.VertexCount = compact ? count : uint32_t(vertices.UsedSize / sizeof(vec3));
                if (!same_indices) {
                    cached.Indices = {ctx, index_bytes.size()};
                    std::memcpy(cached.Indices.Contents().data(), index_bytes.data(), index_bytes.size());
                }
                if (const auto handle_bytes = std::as_bytes(std::span{handles}); !cached.Triangles || !std::ranges::equal(cached.Triangles.Contents(), handle_bytes)) {
                    cached.Triangles = {ctx, handle_bytes.size()};
                    std::memcpy(cached.Triangles.Contents().data(), handle_bytes.data(), handle_bytes.size());
                }
                cached.Revision = revision;
            }
            ray_triangles += record->TriangleCount;
            const bool canonical_refit = cached.CanonicalRevision != cache.CanonicalRevision;
            if (!same_geometry || canonical_refit || (!pose.empty() && cached.PositionRevision != cache.PositionRevision)) {
                NS::SharedPtr<MTL4::AccelerationStructureBoundingBoxGeometryDescriptor> boxes;
                NS::SharedPtr<MTL4::AccelerationStructureTriangleGeometryDescriptor> geometry;
                if (points) {
                    boxes = NS::TransferPtr(MTL4::AccelerationStructureBoundingBoxGeometryDescriptor::alloc()->init());
                    boxes->setBoundingBoxStride(sizeof(AABB));
                    boxes->setBoundingBoxCount(points);
                    boxes->setIntersectionFunctionTableOffset(1);
                    boxes->setAllowDuplicateIntersectionFunctionInvocation(false);
                    point_jobs.push_back({slot, point_count, points});
                    point_count += points;
                } else {
                    geometry = NS::TransferPtr(MTL4::AccelerationStructureTriangleGeometryDescriptor::alloc()->init());
                    geometry->setVertexBuffer({(*vertices)->gpuAddress() + size_t(cached.VertexBase) * sizeof(vec3), size_t(cached.VertexCount) * sizeof(vec3)});
                    geometry->setVertexStride(sizeof(vec3));
                    geometry->setVertexFormat(MTL::AttributeFormatFloat3);
                    geometry->setIndexBuffer({cached.Indices.Address(), cached.Indices.Length()});
                    geometry->setIndexType(cached.IndexType);
                    geometry->setTriangleCount(record->TriangleCount);
                    geometry->setOpaque(true);
                    // Invoke the intersection function once per triangle per ray to avoid multiplying blended shadows twice.
                    geometry->setAllowDuplicateIntersectionFunctionInvocation(false);
                }
                const auto desc = NS::TransferPtr(MTL4::PrimitiveAccelerationStructureDescriptor::alloc()->init());
                const NS::Object *objects[]{boxes ? static_cast<const NS::Object *>(boxes.get()) : geometry.get()};
                const auto array = NS::TransferPtr(NS::Array::alloc()->init(objects, 1));
                desc->setGeometryDescriptors(array.get());
                desc->setUsage(MTL::AccelerationStructureUsageRefit);
                const bool refit = same_indices && cached.Acceleration && cached.VertexBuffer == vertex_buffer;
                if (!refit) cached.Acceleration = std::make_unique<Structure>(ctx, desc.get());
                if (points) pending_builds.push_back({cached.Acceleration.get(), desc, boxes, refit});
                else cached.Acceleration->Build(acceleration(), desc.get(), refit);
                if (refit) ++refits;
                else ++builds;
                cached.VertexBuffer = vertex_buffer;
                cached.CanonicalRevision = cache.CanonicalRevision;
                cached.PositionRevision = cache.PositionRevision;
                ++cached.Version;
                if (!same_geometry || canonical_refit) ++cached.HistoryVersion;
            }
            used->second = {cached.Version, cached.HistoryVersion};
            const auto held = out.Versions.find(key);
            if (held == out.Versions.end()) ++cached.Users;
            geometry_updated |= held == out.Versions.end() || held->second.first != cached.Version;
            history_invalid |= held == out.Versions.end() || held->second.second != cached.HistoryVersion;
        }
        const auto &transform = transforms[slot];
        const auto rotation = numeric::ToMat3(transform.R);
        const bool pending = view.IsTransforming && view.InteractionMode != InteractionMode::Edit && (states[slot] & 1u);
        const auto delta_rotation = numeric::ToMat3(view.PendingRotation);
        const auto delta = [&](vec3 p) { return delta_rotation * (view.PendingScale * p); };
        MTL::IndirectAccelerationStructureInstanceDescriptor descriptor{};
        for (uint32_t c = 0; c < 3; ++c) {
            vec3 axis = rotation[c] * transform.S[c];
            if (pending) axis = delta(axis);
            descriptor.transformationMatrix.columns[c] = {axis.x, axis.y, axis.z};
        }
        const vec3 translation = pending ? view.PendingPivot + delta(transform.P - view.PendingPivot) + view.PendingTranslation : transform.P;
        descriptor.transformationMatrix.columns[3] = {translation.x, translation.y, translation.z};
        uint32_t volume_material = InvalidOffset;
        for (const auto index : meshes.Arenas().PrimitiveMaterials.Get(record->PrimitiveMaterials)) {
            const auto &material = materials[index];
            if (!material.Unlit && material.Transmission.Factor > 0.f && material.Volume.ThicknessFactor > 0.f) {
                volume_material = index;
                break;
            }
        }
        const uint32_t cell = slot < link_cells.size() ? link_cells[slot] : 0u;
        descriptor.mask = (cell != 0u ? cell : 1u) | (volume_material != InvalidOffset ? 2u : 0u);
        const auto [options, first_options] = instance_options.try_emplace(std::pair{instance.Mesh, instance.MaterialOffset});
        if (first_options) {
            // Edit-mode hidden faces need `RayHitAccepted` to reject them.
            // Opaque instances require uniform sidedness for hardware culling.
            bool opaque = !points && view.InteractionMode != InteractionMode::Edit, cull = !points, double_sided = true;
            ForEachTriangleMaterial(meshes, buffers, *record, instance.MaterialOffset, [&](uint32_t index) {
                const auto &material = materials[index];
                const bool transmissive = !material.Unlit && material.Transmission.Factor > 0.f;
                opaque &= material.AlphaMode == MaterialAlphaMode::Opaque && !transmissive;
                cull &= !material.DoubleSided && !(transmissive && material.Volume.ThicknessFactor > 0.f);
                double_sided &= material.DoubleSided;
            });
            options->second = (opaque && (cull || double_sided) ? MTL::AccelerationStructureInstanceOptionOpaque : MTL::AccelerationStructureInstanceOptionNonOpaque) |
                (cull ? MTL::AccelerationStructureInstanceOptionNone : MTL::AccelerationStructureInstanceOptionDisableTriangleCulling);
        }
        descriptor.options = options->second;
        descriptor.accelerationStructureID = cached.Acceleration->Handle->gpuResourceID();
        native.push_back(descriptor);
        mappings.push_back({points ? 0u : cached.Triangles.Address(), slot, volume_material});
    }
    if (point_count) {
        const auto bytes = std::as_bytes(std::span{point_jobs});
        if (!out.PointJobs || out.PointJobs.Length() < bytes.size()) out.PointJobs = {ctx, bytes.size()};
        if (!out.PointBoxes || out.PointBoxes.Length() < point_count * sizeof(AABB)) out.PointBoxes = {ctx, point_count * sizeof(AABB)};
        std::memcpy(out.PointJobs.Contents().data(), bytes.data(), bytes.size());
        const auto compute = chain.BeginCompute("RayPointBounds", MTL::StageDispatch | MTL::StageAccelerationStructure);
        pipelines.RayPointBounds.Bind(compute);
        chain.Cmd.SetBuffer(buffers.Ctx.Slots.Table(), 0, 0);
        chain.Cmd.SetBytes(uint32_t(point_jobs.size()), 1);
        chain.Cmd.SetBytes(view, 2);
        chain.Cmd.SetBuffer(*out.PointJobs, 0, 3);
        chain.Cmd.SetBuffer(*out.PointBoxes, 0, 4);
        compute->dispatchThreads({point_count, 1, 1}, {128, 1, 1});
        encoder = chain.BeginAccelerationStructure(MTL::StageDispatch | MTL::StageAccelerationStructure);
        for (size_t i = 0; i < point_jobs.size(); ++i) {
            const auto &build = pending_builds[i];
            const auto &job = point_jobs[i];
            build.Boxes->setBoundingBoxBuffer({out.PointBoxes.Address() + job.First * sizeof(AABB), job.Count * sizeof(AABB)});
            build.Target->Build(encoder, build.Descriptor.get(), build.Refit);
        }
    }
    for (const auto &[key, _] : out.Versions) {
        if (used_geometry.contains(key)) continue;
        cache.Release(key);
        history_invalid = true;
    }
    out.Versions = std::move(used_geometry);
    std::ranges::sort(position_blocks);
    position_blocks.erase(std::unique(position_blocks.begin(), position_blocks.end()), position_blocks.end());
    if (out.PositionBlocks != position_blocks) {
        out.PositionBlocks = std::move(position_blocks);
        out.PositionLayoutDirty = true;
        history_invalid = true;
    }
    profile::RecordCounter("RayPositionNamespaces", position_roots.size());
    profile::RecordCounter("RayDistinctPoseInputs", pose_equivalents.size());
    const auto build_top = [&](uint64_t instances, uint64_t bytes, uint64_t count, bool resize) {
        acceleration();
        const auto desc = NS::TransferPtr(MTL4::InstanceAccelerationStructureDescriptor::alloc()->init());
        desc->setInstanceDescriptorType(MTL::AccelerationStructureInstanceDescriptorTypeIndirect);
        desc->setInstanceDescriptorStride(sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor));
        desc->setInstanceDescriptorBuffer({instances, bytes});
        desc->setInstanceCount(count);
        if (resize) out.Top = std::make_unique<Structure>(ctx, desc.get());
        encoder->barrierAfterEncoderStages(MTL::StageAccelerationStructure, MTL::StageAccelerationStructure, MTL4::VisibilityOptionDevice);
        out.Top->Build(encoder, desc.get());
    };
    if (native.empty()) {
        // Use an empty structure for misses when retaining the previous frame's features.
        // Supply a valid unused buffer because Metal rejects null instance buffers.
        if (!out.Top || out.Instances) {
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
    std::vector<RayMotionTransform> motion(instances.size());
    bool identity_changed = false;
    const auto old_motion_count = out.Motion ? out.Motion.Length() / sizeof(RayMotionTransform) : 0u;
    const auto *old_motion = out.Motion ? reinterpret_cast<const RayMotionTransform *>(out.Motion.Contents().data()) : nullptr;
    // Identify placed entities by owner object, node base and offset because Derived generations wrap.
    const state::Block *block = nullptr;
    const auto identity = [&](state::Entity owner) {
        if (!state::IsDerived(owner)) return state::Integral(owner);
        if (!block || state::EntitySlot(owner) - block->First >= block->Size()) block = registry.BlockOf(owner);
        if (!block) return state::Integral(owner);
        const auto offset = state::EntitySlot(owner) - block->First;
        return state::Integral(block->Owner) ^ state::Integral(block->Bases[offset / block->Count]) * 0x85ebca6bu ^ (offset + 1u) * 0x9e3779b1u;
    };
    for (const auto &mapping : mappings) {
        const auto slot = mapping.InstanceSlot;
        motion[slot].Identity = identity(buffers.Instances.Owners[slot]);
        identity_changed |= slot >= old_motion_count || old_motion[slot].Identity != motion[slot].Identity;
    }
    const auto matrix = [](const auto &descriptor) {
        mat4 result{1};
        for (uint32_t c = 0; c < 4; ++c) {
            const auto p = descriptor.transformationMatrix.columns[c];
            result[c] = vec4{p.x, p.y, p.z, c == 3 ? 1.f : 0.f};
        }
        return result;
    };
    // Store only identities for shutter samples without reprojection across times.
    if (!pose && !history_invalid && !mappings_changed && !identity_changed && out.Instances) {
        const auto *previous = reinterpret_cast<const MTL::IndirectAccelerationStructureInstanceDescriptor *>(out.Instances.Contents().data());
        for (size_t i = 0; i < native.size(); ++i) {
            const auto old_matrix = matrix(previous[i]), current_matrix = matrix(native[i]);
            const auto delta = old_matrix == current_matrix ? mat4{1} : old_matrix * numeric::Inverse(current_matrix);
            const mat3 linear{vec3{delta[0]}, vec3{delta[1]}, vec3{delta[2]}};
            const auto slot = mappings[i].InstanceSlot;
            const auto &instance = instances[slot];
            const bool deformed = instance.PositionNamespace != InvalidOffset || meshRecords[instance.Mesh].Display.PositionNamespace != InvalidOffset;
            motion[slot] = {delta, numeric::Transpose(numeric::Inverse(linear)), deformed ? RayMotionDeformed : RayMotionRigid, motion[slot].Identity};
            out.DeformationHistory |= deformed;
        }
    }
    out.CapturePose = has_pose && !pose && (!out.PoseSnapshotValid || positions_changed || history_invalid);
    if (!has_pose) {
        out.PreviousPositions = {};
        out.PositionBlocks.clear();
        out.PoseSnapshotValid = false;
    }
    upload(out.Motion, BytesOf(motion));
    const bool instances_changed = upload(out.Instances, native_bytes);
    const uint64_t hit_instances = pose ? chain.Cmd.Upload(hit_bytes) : out.HitInstances.Address();
    profile::RecordCounter("RayBlasBuilds", builds);
    profile::RecordCounter("RayBlasRefits", refits);
    profile::RecordCounter("RayTriangles", ray_triangles);
    uint64_t index_bytes{}, triangle_map_bytes{}, compact_geometries{};
    for (const auto &[key, geometry] : cache.Entries) {
        index_bytes += geometry.Indices.Length();
        triangle_map_bytes += geometry.Triangles.Length();
        compact_geometries += geometry.IndexType == MTL::IndexTypeUInt16;
    }
    profile::RecordCounter("RayTriangleMapBytes", triangle_map_bytes);
    profile::RecordCounter("RayIndexBytes", index_bytes);
    profile::RecordCounter("RayCompactGeometries", compact_geometries);
    const bool update_top = !out.Top || instances_changed || geometry_updated;
    if (update_top || mappings_changed) ++out.Revision;
    if (history_invalid || mappings_changed || identity_changed) ++out.GeometryRevision;
    profile::RecordCounter("RayTlasBuilds", update_top);
    if (!update_top) return hit_instances;
    // CPU encoding continues through every shutter sample before this command executes.
    build_top(pose ? chain.Cmd.Upload(native_bytes) : out.Instances.Address(), native_bytes.size(), native.size(), resize_top);
    return hit_instances;
}
