#include "viewport/SplatRender.h"

#include "Profile.h"
#include "gpu/MeshletInstanceFlag.h"
#include "gpu/SplatList.h"
#include "gpu/VisibleMeshlet.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshStore.h"
#include "metal/Gpu.h"
#include "metal/MetalCpp.h"
#include "metal/RenderTarget.h"
#include "render/Encoding.h"
#include "render/GpuBufferOps.h"
#include "render/ObjectGeometry.h"
#include "render/Pipelines.h"
#include "state/Registry.h"
#include "viewport/ViewportRenderGpu.h"

#include <map>

struct SplatPasses {
    // Compiled at their first use.
    std::map<std::string_view, mtl::ComputePipeline> Kernels;
    std::map<std::tuple<std::string_view, bool, bool, bool, bool>, mtl::RenderPipeline> Draws;
};

namespace {
using mtl::Format::Depth, mtl::Format::Float, mtl::Format::Float2, mtl::Format::HdrColor, mtl::Format::Uint;

constexpr uint64_t MaxEntries = 1ull << 24;
const mtl::FunctionRef QuadVertex{"TexQuad.metal", "TexQuadVertex"};

SplatPasses &PassesOf(state::Registry &r) { return r.Resources.get<mtl::Gpu>().emplace<SplatPasses>(); }
mtl::LibraryCache &LibrariesOf(state::Registry &r) { return r.Resources.get<mtl::Gpu>().get<mtl::LibraryCache>(); }

mtl::FunctionRef FunctionOf(const char *name, SplatLayerUse use = {}) {
    const auto constant = [](SplatConstant index, bool value) { return mtl::FunctionConstant{uint32_t(index), MTL::DataTypeBool, value}; };
    return {"Splat.metal", name, {constant(SplatConstant::Distances, use.Distances), constant(SplatConstant::Split, use.Split), constant(SplatConstant::Ids, use.Ids), constant(SplatConstant::Holdouts, use.Holdouts)}};
}
const mtl::ComputePipeline &KernelOf(state::Registry &r, const char *name) {
    auto &kernels = PassesOf(r).Kernels;
    if (const auto found = kernels.find(name); found != kernels.end()) return found->second;
    return kernels.emplace(name, mtl::ComputePipeline{LibrariesOf(r), FunctionOf(name)}).first->second;
}
const mtl::RenderPipeline &DrawOf(state::Registry &r, const char *fragment, SplatLayerUse use, auto &&make) {
    auto &draws = PassesOf(r).Draws;
    const std::tuple key{std::string_view{fragment}, use.Distances, use.Split, use.Ids, use.Holdouts};
    if (const auto found = draws.find(key); found != draws.end()) return found->second;
    return draws.emplace(key, make(LibrariesOf(r), FunctionOf(fragment, use))).first->second;
}

// The flags that all visible clouds have, since one view blends in one color space and in one order.
uint32_t CommonFlags(const state::Registry &r, std::span<const uint8_t> instance_states) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    uint32_t flags = SplatLinear | SplatByDistance;
    for (const auto [e, models] : r.view<const ModelsBuffer>().each()) {
        const auto *record = TryRecordOf(r, e);
        if (!record || !meshes.HasSplats(record->StoreId)) continue;
        const auto states = instance_states.subspan(models.InstanceRange.Offset, models.InstanceCount);
        if (!std::ranges::all_of(states, [](auto state) { return (state & InstancePrimaryHidden) != 0u; })) flags &= meshes.Points(record->StoreId)->SplatFlags;
    }
    return flags;
}

SplatPushConstants ConstantsOf(const GpuBuffers &buffers) {
    const auto &list = *buffers.Splats;
    return {
        .Meshlets = encode::MeshletDrawPc(buffers, buffers.SceneCull, uint32_t(MeshletRoute::Splat), 0u, false),
        .StateSlot = list.State.Slot,
        .SplatSlot = list.Splats.Slot,
        .ValueSlot = list.Values.Slot,
        .OrderSlot = list.Order.Slot,
        .TemporarySlot = list.Temporary.Slot,
        .HistogramSlot = list.Histogram.Slot,
        .Capacity = uint32_t(list.Values.UsedSize / sizeof(uint32_t)),
        .Flags = list.Flags,
    };
}
uint64_t ArgumentsAt(const GpuBuffers &buffers, size_t offset) { return (*buffers.Splats->State)->gpuAddress() + offset; }

void DrawList(mtl::RenderEncoder encoder, const GpuBuffers &buffers) {
    encoder->drawPrimitives(MTL::PrimitiveTypeTriangleStrip, ArgumentsAt(buffers, offsetof(SplatListState, Corners)));
}
void DrawQuad(mtl::RenderEncoder encoder) { encoder->drawPrimitives(MTL::PrimitiveTypeTriangleStrip, NS::UInteger(0), NS::UInteger(4)); }
} // namespace

void ListSplats(state::Registry &r, mtl::PassChain &chain, const Viewport &viewport, std::span<const uint8_t> instance_states, uint32_t view_offset, uint32_t pyramid) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    if (!buffers.Splats) {
        const auto workspace = [&] { return mtl::Buffer{buffers.Ctx, 0, mtl::BufferLifetime::Workspace}; };
        buffers.Splats.emplace(workspace(), workspace(), workspace(), workspace(), workspace(), workspace());
    }
    auto &list = *buffers.Splats;
    list.Flags = CommonFlags(r, instance_states);
    const auto wanted = buffers.FlagWork(uint32_t(MeshletInstanceFlag::Splats)).Meshlets * MeshletSplats;
    const auto entries = std::min(wanted, MaxEntries);
    profile::RecordCounter("SplatOverflow", double(wanted - entries));
    list.State.SetUsedSize(sizeof(SplatListState));
    list.Splats.SetUsedSize(entries * sizeof(ProjectedSplat));
    for (auto *words : {&list.Values, &list.Order, &list.Temporary}) words->SetUsedSize(entries * sizeof(uint32_t));
    list.Histogram.SetUsedSize((entries + SplatSortGroup - 1u) / SplatSortGroup * 16u * sizeof(uint32_t));

    const auto compute = chain.BeginCompute("SplatList", MTL::StageDispatch | MTL::StageVertex | MTL::StageFragment);
    encode::BindScene(compute, r.Resources.get<const mtl::BindlessSet>(), buffers, viewport, view_offset);
    auto pc = ConstantsOf(buffers);
    pc.PyramidSlot = pyramid;
    encode::SetPushConstants(compute, pc);
    const auto run = [&](const char *name, MTL::Size groups, MTL::Size size) {
        KernelOf(r, name).Bind(compute);
        compute->dispatchThreadgroups(groups, size);
    };
    const auto run_listed = [&](const char *name, size_t arguments, uint32_t size) {
        KernelOf(r, name).Bind(compute);
        compute->dispatchThreadgroups(ArgumentsAt(buffers, arguments), {size, 1, 1});
    };
    run("SplatPrepare", {1, 1, 1}, {1, 1, 1});
    mtl::ComputeBarrier(compute);
    run_listed("SplatProject", offsetof(SplatListState, ProjectGroups), SplatProjectGroup);
    mtl::ComputeBarrier(compute);
    // The digits of a pass, the ranks of nine groups of eight, or the counts of each digit in eight SIMD groups.
    mtl::SetThreadgroupMemoryLength(compute, 16u * 8u * sizeof(uint32_t), 0);
    for (pc.Pass = 0; pc.Pass < SplatSortPasses; ++pc.Pass) {
        encode::SetPushConstants(compute, pc);
        const auto groups = pc.Pass ? offsetof(SplatListState, SplatGroups) : offsetof(SplatListState, EntryGroups);
        run_listed("SplatSortHistogram", groups, SplatSortGroup);
        mtl::ComputeBarrier(compute);
        run("SplatSortPrefix", {16, 1, 1}, {SplatSortGroup, 1, 1});
        mtl::ComputeBarrier(compute);
        run_listed("SplatSortScatter", groups, SplatSortGroup);
        if (!pc.Pass) run("SplatCount", {1, 1, 1}, {1, 1, 1});
        mtl::ComputeBarrier(compute);
    }
}

void DrawSplats(state::Registry &r, mtl::PassChain &chain, Viewport &viewport, uint32_t view_offset, SplatLayerUse use) {
    const auto &slots = r.Resources.get<const mtl::BindlessSet>();
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto &screen = *viewport.Targets.Screen;
    const auto extent = screen.SceneColorImage.Extent;
    auto &layers = viewport.Targets.Splats;
    const bool linear = (buffers.Splats->Flags & SplatLinear) != 0u;
    if (!layers || layers->Linear != linear) layers = std::make_unique<RenderTargets::SplatResourcesT>(RenderTargets::SplatResourcesT{.Linear = linear});
    const auto fit = [&](mtl::Texture &texture, bool wanted, MTL::PixelFormat format, MTL::TextureUsage usage, std::optional<MTL::StorageMode> storage = {}) {
        if (bool(texture) != wanted) texture = wanted ? mtl::CreateTexture2D(chain.Cmd.Ctx, format, extent, MTL::TextureUsageRenderTarget | usage, 1, storage) : mtl::Texture{};
    };
    const auto color_usage = MTL::TextureUsageShaderRead | (linear ? MTL::TextureUsageShaderWrite : MTL::TextureUsageUnknown);
    fit(layers->Front, true, HdrColor, color_usage);
    fit(layers->Distance, use.Distances, Float2, MTL::TextureUsageShaderRead);
    fit(layers->Ids, use.Ids, Uint, MTL::TextureUsageShaderRead);
    fit(layers->Back, use.Split, HdrColor, color_usage);
    constexpr auto coverage = MTL::PixelFormatRG16Float;
    fit(layers->Holdout, use.Holdouts, coverage, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite);
    fit(layers->Glass, use.Split, Float, MTL::TextureUsageUnknown, MTL::StorageModeMemoryless);

    const auto format = [](bool used, MTL::PixelFormat f) { return used ? f : MTL::PixelFormatInvalid; };
    const mtl::PassFormats formats{{HdrColor, format(use.Distances, Float2), format(use.Ids, Uint), format(use.Split, HdrColor), format(use.Split, Float), format(use.Holdouts, coverage)}, Depth};
    const auto cleared = [](const mtl::Texture &texture, double value = 0) { return texture ? mtl::ClearColor(*texture, {value, 0, 0, 0}) : mtl::ColorAttachment{}; };
    std::array colors{cleared(layers->Front), cleared(layers->Distance), cleared(layers->Ids, UINT32_MAX), cleared(layers->Back), cleared(layers->Glass), cleared(layers->Holdout)};
    colors[4].Store = MTL::StoreActionDontCare;
    const auto depth = use.Occluded ? mtl::LoadDepth(*screen.VisibilityDepth) : mtl::DepthAttachment{*screen.ScratchDepth, MTL::LoadActionClear, MTL::StoreActionDontCare};
    const auto pass = mtl::MakePassDescriptor(colors, depth);
    const auto encoder = encode::BeginScenePass(chain, pass.get(), "SplatLayers", {{MTL::StageDispatch, MTL::StageVertex | MTL::StageMesh | MTL::StageFragment}, {MTL::StageFragment, MTL::StageFragment}}, extent, slots, buffers, viewport, view_offset);
    constexpr mtl::DepthState nearer{.Write = false};
    if (use.Split) {
        DrawOf(r, "SplatGlassFragment", use, [&](auto &libraries, auto fragment) {
            using mtl::NoBlend, mtl::NoWrite;
            return mtl::MakeMeshPipeline(libraries, {"MeshletTransform.metal", "MeshletVisibilityMesh"}, std::move(fragment), formats, {NoWrite, NoWrite, NoWrite, NoWrite, NoBlend, NoWrite}, nearer);
        }).Bind(encoder);
        mtl::SetCullMode(encoder, MTL::CullModeNone);
        encode::SetFragmentPushConstants(encoder, encode::MeshletDecodePc(buffers));
        if (use.Transmission) DrawMeshlets(encoder, buffers, uint32_t(MeshletRoute::Transmission));
        DrawMeshlets(encoder, buffers, uint32_t(MeshletRoute::Blend));
    }
    DrawOf(r, "SplatFragment", use, [&](auto &libraries, auto fragment) {
        return mtl::MakeRenderPipeline(libraries, FunctionOf("SplatVertex"), std::move(fragment), formats, std::vector(formats.Color.size(), mtl::NoBlend), nearer);
    }).Bind(encoder);
    mtl::SetCullMode(encoder, MTL::CullModeNone);
    encode::SetPushConstants(encoder, ConstantsOf(buffers));
    DrawList(encoder, buffers);
}

void ResolveSplats(state::Registry &r, mtl::PassChain &chain, RenderTargets::SplatResourcesT &layers, std::optional<float> weight) {
    if (!weight) layers.Mean = {};
    else if (!layers.Mean) layers.Mean = mtl::CreateTexture2D(chain.Cmd.Ctx, HdrColor, layers.Front.Extent, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite);
    if (!weight || !layers.Holdout) layers.MeanHoldout = {};
    else if (!layers.MeanHoldout) layers.MeanHoldout = mtl::CreateTexture2D(chain.Cmd.Ctx, MTL::PixelFormatRG16Float, layers.Front.Extent, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite);
    if (!weight && !layers.Linear) return;
    const auto compute = chain.BeginCompute("SplatResolve", MTL::StageFragment | MTL::StageDispatch);
    KernelOf(r, "SplatResolve").Bind(compute);
    const auto resolve = [&](const mtl::Texture &from, const mtl::Texture &to, float share) {
        encode::SetPushConstants(compute, SplatResolvePushConstants{share, layers.Linear && &from != &layers.Holdout});
        compute.Cmd->SetTexture(*from, 0);
        compute.Cmd->SetTexture(*to, 1);
        compute->dispatchThreads({from.Extent.Width, from.Extent.Height, 1}, ThreadgroupSize::Tile8);
    };
    resolve(layers.Front, layers.Shown(), weight.value_or(1.f));
    if (layers.MeanHoldout) resolve(layers.Holdout, layers.MeanHoldout, *weight);
    if (layers.Back && layers.Linear) resolve(layers.Back, layers.Back, 1.f);
}

void WeighScene(state::Registry &r, mtl::PassChain &chain, const Viewport &viewport, uint32_t view_offset, const mtl::Texture &layer, bool tone_map) {
    const auto &scene = viewport.Targets.Screen->SceneColorImage;
    const auto compute = chain.BeginCompute("SplatWeigh", MTL::StageFragment | MTL::StageDispatch | MTL::StageBlit);
    encode::BindScene(compute, r.Resources.get<const mtl::BindlessSet>(), r.Resources.get<const GpuBuffers>(), viewport, view_offset);
    KernelOf(r, "SplatWeigh").Bind(compute);
    compute.Cmd->SetTexture(*scene, 0);
    compute.Cmd->SetTexture(*layer, 1);
    encode::SetPushConstants(compute, SplatBlendPushConstants{.ToneMap = tone_map});
    compute->dispatchThreads({scene.Extent.Width, scene.Extent.Height, 1}, ThreadgroupSize::Tile8);
}

void UnweighScene(state::Registry &r, mtl::PassChain &chain, const Viewport &viewport) {
    const auto &scene = viewport.Targets.Screen->SceneColorImage;
    const auto compute = chain.BeginCompute("SplatUnweigh", MTL::StageFragment | MTL::StageDispatch | MTL::StageBlit);
    KernelOf(r, "SplatUnweigh").Bind(compute);
    compute.Cmd->SetTexture(*scene, 0);
    compute->dispatchThreads({scene.Extent.Width, scene.Extent.Height, 1}, ThreadgroupSize::Tile8);
}

void BlendSplats(state::Registry &r, mtl::RenderEncoder encoder, const RenderTargets::SplatResourcesT &layers, const mtl::Texture &layer, float exposure, bool tone_map) {
    DrawOf(r, "SplatBlendFragment", {.Holdouts = bool(layers.Holdout)}, [](auto &libraries, auto fragment) {
        return mtl::MakeRenderPipeline(libraries, QuadVertex, std::move(fragment), {{HdrColor}, Depth}, {mtl::NoBlend}, mtl::DepthState{.Test = false, .Write = false});
    }).Bind(encoder);
    encoder.Cmd->SetTexture(*layer, 0);
    const bool back = &layer == &layers.Back;
    if (layers.Holdout) encoder.Cmd->SetTexture(*(layers.MeanHoldout && !back ? layers.MeanHoldout : layers.Holdout), 1);
    encode::SetPushConstants(encoder, SplatBlendPushConstants{exposure, tone_map, back});
    DrawQuad(encoder);
}

void CoverSplats(state::Registry &r, mtl::PassChain &chain, const Viewport &viewport, uint32_t view_offset, bool ids) {
    const auto &screen = *viewport.Targets.Screen;
    const auto &layers = *viewport.Targets.Splats;
    const std::array colors{mtl::LoadColor(*screen.VisibilityImage)};
    const auto pass = mtl::MakePassDescriptor(std::span{colors}.first(ids), mtl::LoadDepth(*screen.VisibilityDepth));
    const auto encoder = encode::BeginScenePass(chain, pass.get(), "SplatCover", {{MTL::StageDispatch, MTL::StageFragment}, {MTL::StageFragment, MTL::StageFragment}}, screen.VisibilityDepth.Extent, r.Resources.get<const mtl::BindlessSet>(), r.Resources.get<const GpuBuffers>(), viewport, view_offset);
    DrawOf(r, "SplatSurfaceFragment", {.Ids = ids}, [&](auto &libraries, auto fragment) {
        return mtl::MakeRenderPipeline(libraries, QuadVertex, std::move(fragment), {std::vector(ids, Uint), Depth}, {mtl::NoBlend}, mtl::DepthState{});
    }).Bind(encoder);
    encoder.Cmd->SetTexture(*layers.Shown(), 0);
    encoder.Cmd->SetTexture(*layers.Distance, 1);
    if (ids) encoder.Cmd->SetTexture(*layers.Ids, 2);
    DrawQuad(encoder);
}

void OutlineSplats(state::Registry &r, mtl::RenderEncoder encoder) {
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    DrawOf(r, "SplatOutlineFragment", {}, [](auto &libraries, auto fragment) {
        return mtl::MakeRenderPipeline(libraries, FunctionOf("SplatOutlineVertex"), std::move(fragment), {{Float2}, Depth}, {mtl::NoBlend}, mtl::DepthState{});
    }).Bind(encoder);
    mtl::SetCullMode(encoder, MTL::CullModeNone);
    auto pc = ConstantsOf(buffers);
    pc.Meshlets.RequiredInstanceFlags = uint32_t(MeshletInstanceFlag::Silhouette);
    encode::SetPushConstants(encoder, pc);
    DrawList(encoder, buffers);
}
