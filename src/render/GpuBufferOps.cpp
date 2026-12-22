#include "render/GpuBufferOps.h"

#include "gpu/MeshletClassification.h"
#include "graph/MaterialGraphs.h"
#include "render/MaterialPatterns.h"
#include "render/RayTracingScene.h"
#include "render/Textures.h"

#include "Paths.h"
#include "state/Registry.h"
#include <fstream>

std::span<const PBRMaterial> GetMaterials(const state::Registry &r) {
    return r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>();
}

void UpdatePosedMeshletBlocks(state::Registry &r, const MeshStore::Record &owner, std::span<const uint32_t> addresses) {
    const auto &meshlets = r.Resources.get<const MeshStore>().Render().Meshlets;
    // Posed bounds attach in blocks of MeshElementBlockSize addresses, each spanning several meshlet blocks.
    constexpr auto Span = MeshElementBlockSize / RenderBlockSize;
    std::vector<uint32_t> blocks;
    for (const auto address : addresses) {
        if (blocks.empty() || blocks.back() != address / MeshElementBlockSize) blocks.push_back(address / MeshElementBlockSize);
    }
    const auto members = meshlets.Blocks.Buffer.GetSpan<MeshElementBlock>();
    r.Resources.get<GpuBuffers>().PosedMeshletBounds.UpdateBlocks(owner.StoreId, owner.MeshletRevision, blocks, [&](uint32_t block) {
        const auto first = std::min<size_t>(members.size(), size_t(block) * Span);
        return owner.MeshletData && std::ranges::any_of(members.subspan(first, std::min<size_t>(Span, members.size() - first)), [&](const MeshElementBlock &value) { return value.Owner == owner.MeshletData.Index && value.Count != 0u; }); }, owner.RenderTopologies);
}

namespace {
void ForEachInstanceBuffer(state::Registry &r, auto &&fn) {
    auto &instances = r.Resources.get<GpuBuffers>().Instances;
    fn(instances.TransformBuffer, sizeof(Affine));
    fn(instances.BoundsBuffer, sizeof(AABB));
    fn(instances.RecordBuffer, sizeof(InstanceRecord));
    for (const auto scene : r.view<const SceneBuffers>()) fn(r.edit<SceneBuffers>(scene).States, sizeof(uint8_t));
}
} // namespace

void ClearInstances(state::Registry &r, Range range) {
    for (const auto [_, scene] : r.view<const SceneBuffers>().each()) std::ranges::fill(scene.States.GetMutableSpan<uint8_t>(range), uint8_t{0});
    auto &owners = r.Resources.get<GpuBuffers>().Instances.Owners;
    std::fill_n(owners.begin() + range.Offset, std::min<size_t>(range.Count, owners.size() - std::min<size_t>(range.Offset, owners.size())), state::Null);
}

Range AllocateInstances(state::Registry &r, uint32_t count) {
    auto &instances = r.Resources.get<GpuBuffers>().Instances;
    const auto range = instances.Allocator.Allocate(count);
    if (range.Count == 0) return range;
    const auto end = uint64_t(range.Offset) + range.Count;
    ForEachInstanceBuffer(r, [end](mtl::Buffer &buffer, size_t size) {
        const auto required = end * size;
        buffer.Reserve(required);
        buffer.UsedSize = std::max(buffer.UsedSize, required);
    });
    if (instances.Owners.size() < end) instances.Owners.resize(end, state::Null);
    ClearInstances(r, range);
    return range;
}
void FreeInstances(state::Registry &r, Range range) {
    ClearInstances(r, range);
    r.Resources.get<GpuBuffers>().Instances.Allocator.Free(range);
}
void FreeInstances(state::Registry &r, std::vector<Range> ranges) {
    for (const auto range : ranges) ClearInstances(r, range);
    r.Resources.get<GpuBuffers>().Instances.Allocator.Free(std::move(ranges));
}
void CopyInstances(state::Registry &r, uint32_t src_offset, uint32_t dst_offset, uint32_t count) {
    if (count == 0 || src_offset == dst_offset) return;
    ForEachInstanceBuffer(r, [&](mtl::Buffer &buffer, size_t size) { buffer.Move(uint64_t(src_offset) * size, uint64_t(dst_offset) * size, count * size); });
    auto &owners = r.Resources.get<GpuBuffers>().Instances.Owners;
    const auto from = owners.begin() + src_offset;
    if (dst_offset < src_offset) std::copy(from, from + count, owners.begin() + dst_offset);
    else std::copy_backward(from, from + count, owners.begin() + dst_offset + count);
}

InstanceArena::InstanceArena(mtl::BufferContext &ctx)
    : TransformBuffer(ctx, 0),
      BoundsBuffer(ctx, 0),
      RecordBuffer(ctx, 0) {}

void InstanceArena::Reset() {
    Allocator = {};
    Owners.clear();
    for (auto *buffer : {&TransformBuffer, &BoundsBuffer, &RecordBuffer}) buffer->UsedSize = 0;
}

GpuBuffers::GpuBuffers(mtl::BufferContext &ctx, const mtl::Texture &eevee_lut)
    : Ctx{ctx},
      EeveeLut{eevee_lut},
      GpuInstanceSlots{Ctx, 0},
      Instances{Ctx},
      MeshletWorkRanges{Ctx, 0},
      MeshletWorkBlocks{Ctx, 0},
      MeshletWorkState{Ctx, sizeof(::MeshletWorkState)},
      MeshletWorkDispatchArgs{Ctx, sizeof(MeshDispatchArgs)},
      LodFrontiers{{mtl::Buffer{Ctx, 0}, mtl::Buffer{Ctx, 0}}},
      LodFrontierStates{Ctx, 2 * sizeof(::LodFrontierState)},
      LodFrontierBlockStates{Ctx, 0},
      LodExpandArgs{Ctx, 2 * sizeof(MeshDispatchArgs)},
      MeshletClassifications{Ctx, 0},
      MeshletCullBlocks{Ctx, 0},
      OverlayJobs{Ctx, 0},
      OverlayJobBlocks{Ctx, 0},
      VisibleOverlayJobs{Ctx, 0},
      OverlayJobDispatchArgs{Ctx, sizeof(MeshDispatchArgs)},
      ViewportThemeUBO{Ctx, sizeof(ViewportThemeUbo), mtl::NoSlot{}},
      ObjectPickKeys{Ctx, sizeof(uint32_t), mtl::NoSlot{}},
      ObjectPickSeenBitset{Ctx, sizeof(uint32_t), mtl::NoSlot{}},
      ObjectBoxBitset{Ctx, sizeof(uint32_t), mtl::NoSlot{}},
      ElementPickKey{Ctx, sizeof(uint32_t), mtl::NoSlot{}},
      ElementPickId{Ctx, sizeof(uint32_t), mtl::NoSlot{}},
      RayGeometry{MakeRayGeometryCache(Ctx)} {}

EeveeLut::EeveeLut(const mtl::Context &ctx) {
    constexpr size_t Layer = 64 * 64 * 4 * sizeof(_Float16);
    std::array<std::byte, Layer> slice;
    std::ifstream input(Paths::Res() / "eevee/utility.bin", std::ios::binary | std::ios::ate);
    if (input.tellg() != 3 * Layer) throw std::runtime_error("Invalid EEVEE utility table");
    input.seekg(0);
    Texture = mtl::CreateTexture2DArray(ctx, MTL::PixelFormatRGBA16Float, {64, 64}, 3, MTL::TextureUsageShaderRead);
    for (uint32_t z = 0; z < 3; ++z) {
        if (!input.read(reinterpret_cast<char *>(slice.data()), Layer)) throw std::runtime_error("Unable to read EEVEE utility table");
        mtl::Upload(Texture, 0, slice, 64 * 4 * sizeof(_Float16), z);
    }
}

void Reset(MaterialRecords &materials, state::Registry &) {
    // The default record stays.
    if (materials.Count<PBRMaterial>() > 1) materials.SetCount<PBRMaterial>(1u);
}

void Reset(GpuBuffers &b, state::Registry &) {
    b.ShownSceneCount = 0;
    b.LightSources.UsedSize = b.LightBindings.UsedSize = b.LightGroups.UsedSize = 0;
    b.LightIndices.clear();
    b.InstanceMaterials.Reset();
    b.InstanceMaterialHash = {};
    b.PosedPositions.Reset();
    b.PosedMorphNormalDeltas.Reset();
    b.PosedVertexNormals.Reset();
    b.PosedFaceNormals.Reset();
    b.PosedSectors.Reset();
    b.PosedMeshletBounds.Reset();
    b.GeometryWork.Reset();
    b.VertexBounds.Reset();
    b.BoundsReduceEntries.Reset();
    b.NormalDeriveEntries.Reset();
    b.PreludeTiles.Reset();
    b.GpuInstanceSlots.UsedSize = 0;
    b.LodNodeCount = 0;
    b.MeshletInstanceCount = 0;
    b.MeshletLodDepth = 0;
    b.MeshletFlagWorkByBit = {};
    b.FlagTallies.clear();
    b.TopologyMeshes = {};
    b.SharpEditMeshes = 0;
    b.OverlayJobs.UsedSize = 0;
    b.OverlayJobBlocks.UsedSize = 0;
    b.VisibleOverlayJobs.UsedSize = 0;
    b.ArmatureDeformBuffer.Reset();
    b.MorphWeightBuffer.Reset();
    b.ActiveShapes.SetUsedSize(0);
    b.OpValues.Reset();
    b.Instances.Reset();
    b.Ctx.ReclaimRetiredBuffers();
}

void GpuBuffers::Retally(uint32_t store_id, MeshFlagTally tally) {
    if (FlagTallies.size() <= store_id) FlagTallies.resize(store_id + 1u);
    const auto apply = [&](const MeshFlagTally &t, bool add) {
        if (!t.Meshlets) return;
        const uint64_t nodes = uint64_t(t.Nodes) * t.Instances, meshlets = uint64_t(t.Meshlets) * t.Instances;
        LodNodeCount = add ? LodNodeCount + nodes : LodNodeCount - nodes;
        MeshletInstanceCount = add ? MeshletInstanceCount + meshlets : MeshletInstanceCount - meshlets;
        for (auto bits = t.Flags & CountedMeshletFlags; bits; bits &= bits - 1u) {
            auto &work = FlagWork(bits & (~bits + 1u));
            work.Nodes = add ? work.Nodes + nodes : work.Nodes - nodes;
            work.Meshlets = add ? work.Meshlets + meshlets : work.Meshlets - meshlets;
        }
        const uint64_t outlined_nodes = uint64_t(t.Nodes) * t.Outlined, outlined_meshlets = uint64_t(t.Meshlets) * t.Outlined;
        auto &silhouette = FlagWork(uint32_t(MeshletInstanceFlag::Silhouette));
        silhouette.Nodes = add ? silhouette.Nodes + outlined_nodes : silhouette.Nodes - outlined_nodes;
        silhouette.Meshlets = add ? silhouette.Meshlets + outlined_meshlets : silhouette.Meshlets - outlined_meshlets;
        if (!t.Instances) return;
        for (uint32_t topology = 0u; topology < TopologyMeshes.size(); ++topology) {
            if (t.Topologies & (1u << topology)) TopologyMeshes[topology] = add ? TopologyMeshes[topology] + 1u : TopologyMeshes[topology] - 1u;
        }
        if (t.SharpEdges) SharpEditMeshes = add ? SharpEditMeshes + 1u : SharpEditMeshes - 1u;
    };
    const auto previous = std::exchange(FlagTallies[store_id], tally);
    apply(previous, false);
    apply(tally, true);
    if (tally.Depth > MeshletLodDepth) MeshletLodDepth = tally.Depth;
    else if (tally.Depth < previous.Depth && previous.Depth == MeshletLodDepth) {
        MeshletLodDepth = 0u;
        for (const auto &t : FlagTallies) MeshletLodDepth = std::max(MeshletLodDepth, t.Depth);
    }
}

std::span<OverlayJob> GpuBuffers::ResizeOverlayJobs(uint32_t count) {
    const auto jobs = OverlayJobs.SetCount<OverlayJob>(count);
    OverlayJobBlocks.SetCount<uint32_t>((count + OverlayJobBlockSize - 1u) / OverlayJobBlockSize);
    VisibleOverlayJobs.SetCount<uint32_t>(count);
    *OverlayJobDispatchArgs.GetMutableSpan<MeshDispatchArgs>({0, 1}).data() = {0u, 1u, 1u};
    return jobs;
}

void GpuBuffers::EnsureMeshletVisibilityCapacity(
    MeshletCullOutput &output, uint64_t visible_count, uint64_t work_node_count, uint64_t work_meshlet_count
) {
    const auto bytes = visible_count * sizeof(VisibleMeshlet);
    output.Visible.Reserve(bytes);
    output.Visible.UsedSize = bytes;
    const auto instance_count = GpuInstanceSlots.Count<uint32_t>();
    // Classification also covers the visible entries a silhouette cull filters.
    const auto block_count = (visible_count + MeshletCullBlockSize - 1u) / MeshletCullBlockSize;
    // Count each instance's live nodes at most once per level and emit at most one range per final entry.
    const auto frontier_count = std::max<uint64_t>(work_node_count, instance_count);
    const auto frontier_block_count = (frontier_count + MeshletCullBlockSize - 1u) / MeshletCullBlockSize;
    MeshletWorkRanges.SetCount<MeshletWorkRange>(work_node_count);
    MeshletWorkBlocks.SetCount<uint32_t>(block_count);
    for (auto &frontier : LodFrontiers) frontier.SetCount<LodFrontierEntry>(frontier_count);
    LodFrontierBlockStates.SetCount<LodFrontierBlockState>(frontier_block_count);
    MeshletClassifications.SetCount<MeshletClassification>(visible_count);
    MeshletCullBlocks.SetCount<MeshletCullBlockState>(block_count);
    output.ChunkCount = static_cast<uint32_t>((work_meshlet_count + MeshletDispatchChunkSize - 1) / MeshletDispatchChunkSize);
    output.DispatchArgs.SetCount<MeshDispatchArgs>(MeshletRouteCount * output.ChunkCount);
}

const GpuBuffers::RenderPose *GpuBuffers::RenderPoseFor(const SceneViewUBO &view) const {
    if (view.ModelSlot == Instances.TransformBuffer.Slot) return nullptr;
    const auto pose = std::ranges::find_if(BlurPoses, [&](const auto &p) { return p.Transforms->Slot == view.ModelSlot && p.Materials->Slot == view.MaterialSlot &&
                                                                               p.ArmatureDeform->Slot == view.ArmatureDeformSlot && p.MorphWeights->Slot == view.MorphWeightsSlot; });
    if (pose == BlurPoses.end()) throw std::runtime_error("Missing captured render pose");
    return &*pose;
}

std::span<const PBRMaterial> MaterialsFor(const state::Registry &r, const SceneViewUBO &view) {
    const auto *pose = r.Resources.get<const GpuBuffers>().RenderPoseFor(view);
    const mtl::Buffer &materials = r.Resources.get<const MaterialRecords>();
    return (pose ? *pose->Materials : materials).GetSpan<PBRMaterial>();
}

void CaptureRenderPose(const state::Registry &r, GpuBuffers::RenderPose &dst, const GpuBuffers::RenderPose *previous, bool edit_transforms) {
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    using Pose = GpuBuffers::RenderPose;
    const auto capture = [&](const mtl::Buffer &source, std::shared_ptr<mtl::Buffer> Pose::*member, bool writable = false) {
        auto &held = dst.*member;
        const auto data = source.GetSpan<std::byte>();
        const auto matches = [&](const auto &snapshot) { return snapshot && std::ranges::equal(data, snapshot->template GetSpan<std::byte>()); };
        if (!writable && previous && matches(previous->*member)) {
            held = previous->*member;
            return;
        }
        if (!writable && matches(held)) return;
        if (!held || held.use_count() != 1) held = std::make_shared<mtl::Buffer>(buffers.Ctx, 0);
        held->SetUsedSize(data.size());
        held->Update(data);
    };
    capture(buffers.Instances.TransformBuffer, &Pose::Transforms, edit_transforms);
    capture(buffers.ArmatureDeformBuffer.Buffer, &Pose::ArmatureDeform);
    capture(buffers.ActiveShapes, &Pose::MorphWeights);
    capture(r.Resources.get<const MaterialRecords>(), &Pose::Materials);
    capture(buffers.LightSources, &Pose::Sources);
    capture(buffers.LightBindings, &Pose::Lights);
    capture(buffers.LightGroups, &Pose::Links);

    // Keep static graph inputs in the live arena. Only animated blocks follow the pattern table in each pose.
    const auto &patterns = r.Resources.get<const MaterialPatterns>();
    dst.Frames.clear();
    const auto &textures = r.Resources.get<const TextureStore>();
    if (!patterns.Frames.empty())
        for (auto it : textures.Animated)
            if (patterns.Frames.contains(it->first)) dst.Frames.push_back(it->second);
    dst.AttributeRevision = patterns.AnimatedNames ? graph::MaterialsRevision(r) : 0;
    if (!patterns.AnimatedNames && patterns.Animated.empty() && dst.Frames.empty()) return dst.Patterns.reset();
    const auto table = patterns.Records->GetSpan<uint32_t>();
    uint32_t count = table.size();
    for (const auto &block : patterns.Animated) count += block.Values.Count;
    if (previous && dst.AttributeRevision == previous->AttributeRevision && previous->Frames == dst.Frames && previous->Patterns && previous->Patterns->Count<uint32_t>() == count) {
        uint32_t offset = table.size();
        if (std::ranges::all_of(patterns.Animated, [&](const auto &block) {
                const auto saved = previous->Patterns->GetSpan<uint32_t>({offset, block.Values.Count});
                offset += block.Values.Count;
                return std::ranges::equal(saved, buffers.OpValues.Get(block.Values));
            })) {
            dst.Patterns = previous->Patterns;
            return;
        }
    }
    if (!dst.Patterns || dst.Patterns.use_count() != 1) dst.Patterns = std::make_shared<mtl::Buffer>(buffers.Ctx, 0);
    auto words = dst.Patterns->SetCount<uint32_t>(count);
    auto out = std::ranges::copy(table, words.begin()).out;
    const auto records = dst.Patterns->GetMutableSpan<MaterialPattern>({0, patterns.Count});
    if (patterns.AnimatedNames || !dst.Frames.empty()) {
        for (auto &record : records) {
            if (record.Program.Images.Slot == patterns.Records->Slot) record.Program.Images.Slot = dst.Patterns->Slot;
            if (record.Program.Attributes.Slot == patterns.Records->Slot) record.Program.Attributes.Slot = dst.Patterns->Slot;
        }
    }
    for (const auto &[index, range] : patterns.Animated) {
        auto &base = records[index].Program.Values;
        base = {dst.Patterns->Slot, uint32_t(out - words.begin()) + base.Offset - range.Offset};
        out = std::ranges::copy(buffers.OpValues.Get(range), out).out;
    }
}
