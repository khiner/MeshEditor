#include "viewport/VolumeRender.h"

#include "TransformMath.h"
#include "gpu/FragmentList.h"
#include "gpu/WorkspaceLights.h"
#include "graph/MeshVolumes.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshStore.h"
#include "metal/Gpu.h"
#include "metal/MetalCpp.h"
#include "render/Encoding.h"
#include "render/GpuBufferOps.h"
#include "render/GpuSceneState.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/Pipelines.h"
#include "render/RayTracingScene.h"
#include "render/RenderStores.h"
#include "state/Registry.h"
#include "viewport/ViewportRenderGpu.h"
#include "volume/VolumeStore.h"

#include <map>
#include <ranges>

struct VolumePasses {
    // Compiled at their first use, with and without volumes inside meshes and motion, by the number of splat layers.
    std::map<std::tuple<std::string_view, bool, bool, uint32_t>, mtl::ComputePipeline> Kernels;
    std::optional<mtl::RenderPipeline> Composite, Outline, Bricks;
};

namespace {
constexpr uint32_t BufferIndex_Tiles = 6;
constexpr uint32_t MaxCellLog2 = VolumeNodeLog2;
constexpr uint32_t DetailCellLog2 = 2; // Smaller cells are for volumes with few voxels.
constexpr float MinCellPixels = 4.f; // Light cells smaller than this on screen join into larger ones.
constexpr uint64_t MaxCellBytes = 1ull << 29;
constexpr uint64_t MaxSmallCells = 1ull << 20; // In a view, before cells grow to DetailCellLog2
constexpr uint32_t MaxDenseCells = 1u << 20; // Per light in a volume whose cells cover its bounds
constexpr uint32_t MaxInsideCells = 1u << 18; // Per light in the volumes inside all meshes of a view
constexpr float MinGatherSide = 1.f; // In voxels
constexpr uint32_t MaxGatherCells = 1u << 16; // Of all volumes in a view
constexpr uint32_t GatherSteps = 24u; // Iterations of the solver for scattered light
constexpr uint32_t ShutterRays = 4u; // Per pixel in a frame that shows a whole shutter
constexpr uint32_t GatherCellSteps = 1u << 18; // Cells times iterations in one frame

VolumePasses &PassesOf(state::Registry &r) { return r.Resources.get<mtl::Gpu>().emplace<VolumePasses>(); }
mtl::LibraryCache &LibrariesOf(state::Registry &r) { return r.Resources.get<mtl::Gpu>().get<mtl::LibraryCache>(); }
const mtl::ComputePipeline &KernelOf(state::Registry &r, const RenderTargets::VolumeResourcesT &volumes, std::string_view name, bool motion = false, uint32_t splat_layers = 0) {
    auto &kernels = PassesOf(r).Kernels;
    const bool interiors = volumes.Shapes != nullptr;
    const std::tuple key{name, interiors, motion, splat_layers};
    if (const auto found = kernels.find(key); found != kernels.end()) return found->second;
    const mtl::FunctionRef function{"Volume.metal", name.data(), {{uint32_t(PbrFeature::Interiors), MTL::DataTypeBool, interiors}, {VolumeMotionConstant, MTL::DataTypeBool, motion}, {VolumeSplatsConstant, MTL::DataTypeUInt, splat_layers}}};
    return kernels.emplace(key, mtl::ComputePipeline{LibrariesOf(r), function}).first->second;
}

// Size a buffer that not every view uses, and release it for no bytes.
void SizeOptional(std::unique_ptr<mtl::Buffer> &buffer, mtl::BufferContext &ctx, uint64_t bytes) {
    if (!bytes) return buffer.reset();
    if (!buffer) buffer = std::make_unique<mtl::Buffer>(ctx, 0, mtl::BufferLifetime::Workspace);
    buffer->SetUsedSize(bytes);
}

uint32_t LightsOf(const SceneViewUBO &view, bool studio) { return studio ? 1u : view.DomeStart; }

uint32_t KeyLight(const WorkspaceLights &studio) {
    const auto strength = [](const SolidLight &light) { return light.DiffuseColor.x + light.DiffuseColor.y + light.DiffuseColor.z; };
    return uint32_t(std::ranges::max_element(studio.Lights, {}, strength) - studio.Lights.begin());
}

// The cubes per axis that cover a box.
vec3 CubesOf(vec3 size, float side) { return {std::max(std::ceil(size.x / side), 1.f), std::max(std::ceil(size.y / side), 1.f), std::max(std::ceil(size.z / side), 1.f)}; }

uint64_t CellsOf(const VolumeStore &store, const VolumeDraw &draw) {
    if (draw.CellGrid != InvalidOffset) return LightCells(store, store.Grids[draw.CellGrid].Lattice, draw.CellLog2);
    const auto count = CubesOf(draw.Bounds.Max - draw.Bounds.Min, float(1u << draw.CellLog2));
    return uint64_t(count.x) * uint64_t(count.y) * uint64_t(count.z);
}

bool Scatters(std::span<const VolumeTerm> terms, const VolumeDraw &draw) {
    return std::ranges::any_of(terms.subspan(draw.FirstTerm, draw.DepthTerms), [](const auto &t) { return t.Scattering != vec3{}; });
}

// Count the cubes that cover a box, and grow their side until at most `budget` do.
vec3 FitCells(vec3 size, float &side, uint32_t budget) {
    side = std::max(side, std::cbrt(size.x * size.y * size.z / float(budget)));
    for (;; side *= 1.02f) {
        const auto count = CubesOf(size, side);
        if (!(count.x * count.y * count.z > float(budget))) return count;
    }
}

// Cover the inside of a mesh with at most `budget` light cells that are about cubes in the world.
// Join the ones with sides shorter than `least`.
void PlaceInside(VolumeDraw &draw, std::span<VolumeTerm> terms, vec3 size, float least, uint32_t budget) {
    float side = 0.f;
    const auto voxels = FitCells(size, side, budget) * float(1u << DetailCellLog2);
    draw.Bounds = {vec3{0.f}, voxels};
    draw.CellGrid = InvalidOffset;
    draw.CellLog2 = DetailCellLog2 + uint32_t(std::clamp(std::ceil(std::log2(least / side)), 0.f, float(MaxCellLog2 - DetailCellLog2)));
    float grid_voxels = 1.f; // The most voxels of the grids along an axis
    for (auto &term : terms) {
        for (int a = 0; a < 3; ++a) {
            grid_voxels = std::max(grid_voxels, term.GridFromVoxel.Linear[a][a]);
            term.GridFromVoxel.Linear[a] = term.GridFromVoxel.Linear[a] / voxels[a];
        }
    }
    // Constant fog needs no sample in a cell more than once.
    draw.Step = std::min(std::max({voxels.x, voxels.y, voxels.z}) / grid_voxels, float(1u << DetailCellLog2));
}

void DrawTiles(state::Registry &r, mtl::RenderEncoder encoder, const RenderTargets::VolumeResourcesT &volumes, std::optional<mtl::RenderPipeline> &pipeline, const char *fragment, MTL::PixelFormat color, mtl::DepthState depth) {
    if (!pipeline) pipeline = mtl::MakeRenderPipeline(LibrariesOf(r), {"Volume.metal", "VolumeTileVertex"}, mtl::FunctionRef{"Volume.metal", fragment}, {{color}, mtl::Format::Depth}, {mtl::NoBlend}, depth);
    pipeline->Bind(encoder);
    encoder.Cmd->SetBuffer(*volumes.Tiles, 0, BufferIndex_Tiles);
    encoder->drawPrimitives(MTL::PrimitiveTypeTriangleStrip, (*volumes.Tiles)->gpuAddress() + VolumeTileDraw * sizeof(uint32_t));
}
} // namespace

VolumeUses UsesOfVolumes(const state::Registry &r) {
    VolumeUses uses;
    for (const auto [_, volume] : r.view<const MeshVolume>().each()) {
        (volume.Inside ? uses.Fills : uses.Grids) = true;
        uses.Moves |= std::ranges::any_of(volume.Fills, [](const auto &fill) { return fill.second.Draw.Velocity != InvalidOffset; });
    }
    return uses;
}

void LayOutVolume(state::Registry &r, state::Entity mesh_entity, const ModelsBuffer &models) {
    const auto &store = r.Resources.get<const VolumeStore>();
    const auto &grids = RecordOf(r, mesh_entity).Grids;
    AABB bounds;
    for (const auto &grid : grids) {
        if (const auto *stored = FindGrid(store, grid.Content)) Include(bounds, BoundsOf(store, *stored, grid.Transform));
    }
    std::ranges::fill(r.Resources.get<const GpuBuffers>().Instances.GetMutableBounds({models.InstanceRange.Offset, models.InstanceCount}), bounds);
}

RenderTargets::VolumeResourcesT *ListVolumes(state::Registry &r, const mtl::Context &ctx, RenderTargets &targets, const SceneViewUBO &view, std::span<const uint8_t> instance_states, const ViewportDisplay &settings, bool ray_tracing, uint32_t max_lights) {
    const bool studio = WorkbenchShading(settings.ViewportShading);
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto &store = r.Resources.get<const VolumeStore>();
    const auto transforms = buffers.Instances.TransformBuffer.GetSpan<Affine>();
    std::vector<VolumeDraw> draws;
    std::vector<VolumeTerm> terms;
    std::vector<store::Hash128> values;
    struct Inside {
        uint32_t Draw;
        vec3 Size;
        float Least;
    };
    std::vector<Inside> insides;
    for (const auto [e, volume, models] : r.view<const MeshVolume, const ModelsBuffer>().each()) {
        const auto &record = RecordOf(r, e);
        for (uint32_t slot = models.InstanceRange.Offset; slot < models.InstanceRange.Offset + models.InstanceCount; ++slot) {
            // Keep camera-hidden volumes available to shadow and indirect rays.
            if (instance_states[slot] & InstanceStateHidden) continue;
            const auto key = studio ? std::nullopt : graph::FillKeyOf(r, record, slot);
            const auto found = key ? volume.Fills.find(*key) : volume.Fills.end();
            const auto &fill = found == volume.Fills.end() ? volume.Density : found->second;
            if (fill.Terms.empty()) continue;
            const auto &placement = transforms[slot];
            const auto pixel_at = [&](vec3 lo, vec3 hi) {
                const auto distance = std::max(Length((lo + hi) * .5f - view.CameraPosition) - Length(hi - lo) * .5f, view.CameraNear);
                return view.ScreenPixelScale > 0.f ? view.ScreenPixelScale * distance : -view.ScreenPixelScale;
            };
            auto &draw = draws.emplace_back(fill.Draw);
            draw.Instance = slot;
            draw.FirstTerm = uint32_t(terms.size());
            terms.append_range(fill.Terms);
            values.push_back(fill.Inputs);
            if (volume.Inside) {
                const auto &[lo, hi] = *volume.Inside;
                insides.push_back({
                    .Draw = uint32_t(draws.size() - 1u),
                    .Size = {Length(placement.Linear[0]) * (hi.x - lo.x), Length(placement.Linear[1]) * (hi.y - lo.y), Length(placement.Linear[2]) * (hi.z - lo.z)},
                    .Least = MinCellPixels * pixel_at(TransformPoint(placement, lo), TransformPoint(placement, hi)),
                });
                continue;
            }
            // Join light cells that are small on screen.
            const auto voxels = placement.Linear * draw.ObjectFromVoxel.Linear;
            const auto side = std::min({Length(voxels[0]), Length(voxels[1]), Length(voxels[2])});
            const auto corner = [&](vec3 voxel) { return TransformPoint(placement, TransformPoint(draw.ObjectFromVoxel, voxel)); };
            const auto lo = corner(draw.Bounds.Min), hi = corner(draw.Bounds.Max);
            const auto log2 = side > 0.f ? std::ceil(std::log2(MinCellPixels * pixel_at(lo, hi) / side)) : 0.f;
            draw.CellLog2 = uint32_t(std::clamp(log2, 0.f, float(MaxCellLog2)));
            while (draw.CellGrid == InvalidOffset && CellsOf(store, draw) > MaxDenseCells) ++draw.CellLog2;
        }
    }
    if (draws.empty()) {
        targets.Volumes.reset();
        return nullptr;
    }
    std::erase_if(insides, [](const auto &i) { return !(i.Size.x > 0.f && i.Size.y > 0.f && i.Size.z > 0.f); });
    for (const auto &[i, size, least] : insides) PlaceInside(draws[i], std::span{terms}.subspan(draws[i].FirstTerm, draws[i].TermCount), size, least, std::max(MaxInsideCells / uint32_t(insides.size()), 1u));
    // Light sums over all volumes round by their order, so follow the document. Slots depend on earlier edits.
    std::ranges::sort(draws, {}, [&](const VolumeDraw &draw) {
        const auto owner = buffers.Instances.Owners[draw.Instance];
        const auto *block = r.BlockOf(owner);
        return std::tuple{!block, state::Integral(block ? block->Owner : owner), block ? state::EntitySlot(owner) - block->First : 0u};
    });
    if (studio) {
        for (auto &term : terms) {
            term.Extinction *= settings.Volumes.Density;
            term.Scattering *= settings.Volumes.Density;
        }
    }

    uint32_t gather = 0;
    if (!studio && std::ranges::any_of(draws, [&](const auto &draw) { return Scatters(terms, draw); })) {
        for (auto &draw : draws) {
            draw.GatherSide = MinGatherSide;
            const auto count = FitCells(draw.Bounds.Max - draw.Bounds.Min, draw.GatherSide, std::max(MaxGatherCells / uint32_t(draws.size()), 1u));
            draw.GatherCells = {uint32_t(count.x), uint32_t(count.y), uint32_t(count.z)};
            draw.FirstGather = gather;
            gather += draw.GatherCells.x * draw.GatherCells.y * draw.GatherCells.z;
        }
    }
    const auto lights = std::max(LightsOf(view, studio), studio ? 0u : max_lights) +
        (!studio && view.MeshLightCount ? 2u * VolumeEmitterSamples : 0u);
    uint64_t cells = 0;
    for (uint32_t least = 0; least <= MaxCellLog2; ++least) {
        cells = 0;
        for (auto &draw : draws) {
            draw.CellLog2 = std::max(draw.CellLog2, least);
            draw.FirstCell = uint32_t(cells);
            draw.CellCount = draw.DepthTerms ? uint32_t(CellsOf(store, draw)) : 0u;
            cells += uint64_t{draw.CellCount} * (1u + (Scatters(terms, draw) ? lights : 0u));
        }
        if (cells <= (least < DetailCellLog2 ? MaxSmallCells : MaxCellBytes / sizeof(uint32_t))) break;
    }

    const auto extent = targets.Screen->SceneColorImage.Extent;
    if (!targets.Volumes) targets.Volumes = std::make_unique<RenderTargets::VolumeResourcesT>(ctx, buffers.Ctx, extent);
    auto &volumes = *targets.Volumes;
    const auto count = uint32_t(draws.size());
    std::ranges::copy(draws, volumes.Draws.SetCount<VolumeDraw>(count).begin());
    std::ranges::copy(terms, volumes.Terms.SetCount<VolumeTerm>(uint32_t(terms.size())).begin());
    volumes.Values = HashOf(std::array{HashOf(values), HashOf(terms)});
    volumes.Views.SetUsedSize(count * sizeof(VolumeView));
    volumes.Worlds.SetUsedSize(count * sizeof(AABB));
    volumes.Cells.SetUsedSize(std::max<uint64_t>(cells, 1u) * sizeof(uint32_t));
    volumes.GatherCells = gather;
    volumes.Gather.SetUsedSize(std::max(gather, 1u) * sizeof(VolumeGather));
    volumes.Sources.SetUsedSize(std::max(gather, 1u) * sizeof(VolumeSource));
    SizeOptional(volumes.Hits, buffers.Ctx, ray_tracing ? uint64_t{std::max(gather, 1u)} * VolumeGatherRays * sizeof(VolumeGatherHit) : 0u);
    SizeOptional(volumes.Shapes, buffers.Ctx, insides.empty() ? 0u : count * sizeof(MTL::ResourceID));
    volumes.Dots.SetUsedSize((1u + (gather + VolumeGroup - 1u) / VolumeGroup) * sizeof(VolumeDots));
    const auto tiles = extent.Blocks(VolumeTileSize);
    volumes.Tiles.SetUsedSize((VolumeTileHeader + uint64_t(tiles.Width) * tiles.Height * (1u + (count + 31u) / 32u)) * sizeof(uint32_t));
    volumes.Slots = {
        .Count = count,
        .SliceAxis = studio && settings.Volumes.Slice ? uint32_t(settings.Volumes.SliceAxis) : InvalidOffset,
        .SlicePosition = settings.Volumes.SlicePosition,
        .Draws = volumes.Draws.Slot,
        .Views = volumes.Views.Slot,
        .Worlds = volumes.Worlds.Slot,
        .Terms = volumes.Terms.Slot,
        .Cells = volumes.Cells.Slot,
        .Gather = volumes.Gather.Slot,
        .Sources = volumes.Sources.Slot,
        .Dots = volumes.Dots.Slot,
        .Hits = volumes.Hits ? volumes.Hits->Slot : InvalidSlot,
        .Shapes = volumes.Shapes ? volumes.Shapes->Slot : InvalidSlot,
        .Boxes = buffers.Instances.BoundsBuffer.Slot,
        .Store = BuffersOf(store),
    };
    return &volumes;
}

void AdvanceVolumes(state::Registry &r, const Viewport &viewport, RenderTargets::VolumeResourcesT &volumes, SceneViewUBO &view, const VolumeFrame &frame) {
    const auto draws = volumes.Draws.GetSpan<VolumeDraw>();
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto *pose = buffers.RenderPoseFor(view);
    const bool blur_sample = IsBlurAccumulate(frame.Phase);
    const auto transforms = (pose ? *pose->Transforms : buffers.Instances.TransformBuffer).GetSpan<Affine>();
    std::vector<VolumeDraw> gathered{draws.begin(), draws.end()};
    std::vector<Affine> placed;
    for (auto &draw : gathered) draw.CellLog2 = draw.FirstCell = draw.CellCount = 0u;
    for (const auto &draw : draws) placed.push_back(transforms[draw.Instance]);
    const auto placements = HashOf(placed);
    const auto means = HashOf(std::array{volumes.Values, HashOf(draws)});
    const auto layout = HashOf(gathered);
    SizeOptional(volumes.Refractions, buffers.Ctx, uint64_t{frame.Refractions} * sizeof(VolumeRefraction));
    if (volumes.Refractions) view.Volumes.Refractions = volumes.Refractions->Slot;
    // The parts of cells inside a mesh depend on its pose.
    std::array<uint64_t, 2> geometry{};
    if (volumes.Shapes) {
        geometry = {viewport.Rays->Revision(), viewport.Rays->GeometryRevision()};
        // The samples of a shutter run in one command, and instances can share structures in some of them.
        const Range shape_range{blur_sample ? frame.Sequence * uint32_t(draws.size()) : 0u, uint32_t(draws.size())};
        view.Volumes.FirstShape = shape_range.Offset;
        volumes.Shapes->SetUsedSize(uint64_t{shape_range.Offset + shape_range.Count} * sizeof(MTL::ResourceID));
        const auto shapes = volumes.Shapes->GetMutableSpan<MTL::ResourceID>(shape_range);
        for (uint32_t i = 0; i < draws.size(); ++i) shapes[i] = draws[i].Interior == VolumeInterior::None ? MTL::ResourceID{} : viewport.Rays->StructureOf(draws[i].Instance);
    }
    const auto coefficients = HashOf(std::array{volumes.Values, layout, HashOf(geometry)});
    const auto direct = HashOf(std::array{coefficients, frame.Shading, placements});
    const auto cells = HashOf(std::array{means, frame.Shading, placements, frame.Studio ? HashOf(view.ViewRotation) : store::Hash128{}});
    const auto changed = [](store::Hash128 &last, store::Hash128 now) { return std::exchange(last, now) != now; };
    // The first sample of a motion blurred frame solves the scattered light for all that have the same cells.
    const bool solves = !blur_sample || frame.Sequence == 0 || volumes.Gathered != layout;
    if (solves) volumes.Gathered = layout;
    auto &work = volumes.Work;
    work = {.Means = changed(volumes.Means, means), .Coefficients = solves && changed(volumes.Coefficients, coefficients), .Direct = solves && changed(volumes.Direct, direct), .Cells = changed(volumes.Lit, cells)};
    if (work.Direct) volumes.StepsLeft = volumes.GatherCells ? GatherSteps : 0u;
    if (volumes.StepsLeft) {
        work.Steps = frame.Phase == RenderPhase::Full ? std::clamp(GatherCellSteps / volumes.GatherCells, 1u, volumes.StepsLeft) : volumes.StepsLeft;
        volumes.StepsLeft -= work.Steps;
    }
    work.Relit = work.Direct || (work.Steps && !volumes.StepsLeft);

    volumes.Motion = view.Volumes.OpenModels != InvalidSlot || ((view.VolumeShutter.x != 0.f || view.VolumeShutter.y != 0.f) && std::ranges::any_of(draws, [](const auto &draw) { return draw.Velocity != InvalidOffset; }));
    volumes.Constants = {
        .Rays = blur_sample ? frame.Samples : frame.Phase == RenderPhase::BlurFast && volumes.Motion ? ShutterRays :
                                                                                                       1u,
        .KeyLight = frame.Studio ? KeyLight(viewport.WorkspaceLightsUBO.GetSpan<WorkspaceLights>()[0]) : InvalidOffset,
        .OccludedByDepth = frame.OccludedByDepth,
        .DotGroups = (volumes.GatherCells + VolumeGroup - 1u) / VolumeGroup,
    };
}

mtl::ComputeEncoder PlaceVolumes(state::Registry &r, mtl::PassChain &chain, const Viewport &viewport, const RenderTargets::VolumeResourcesT &volumes, uint32_t view_offset) {
    const auto encoder = chain.BeginCompute("VolumePrepare", MTL::StageFragment | MTL::StageDispatch | MTL::StageAccelerationStructure);
    encode::BindCompute(encoder, KernelOf(r, volumes, "VolumePrepare"), r.Resources.get<const mtl::BindlessSet>(), r.Resources.get<const GpuBuffers>(), viewport, view_offset);
    encoder.Cmd->SetBuffer(*volumes.Tiles, 0, BufferIndex_Tiles);
    encoder->dispatchThreads({volumes.Slots.Count, 1, 1}, ThreadgroupSize::Linear32);
    mtl::ComputeBarrier(encoder);
    KernelOf(r, volumes, "VolumeTiles", false, volumes.SplatLayers).Bind(encoder);
    const auto tiles = viewport.Targets.Screen->SceneColorImage.Extent.Blocks(VolumeTileSize);
    encoder->dispatchThreads({tiles.Width, tiles.Height, 1}, ThreadgroupSize::Linear32);
    return encoder;
}

void RecordVolumes(state::Registry &r, mtl::PassChain &chain, const Viewport &viewport, const RenderTargets::VolumeResourcesT &volumes, const SceneViewUBO &view, uint32_t view_offset, const PbrVariant *lighting, uint64_t hit_instances) {
    const auto &work = volumes.Work;
    const auto draws = volumes.Draws.GetSpan<VolumeDraw>();
    auto pc = volumes.Constants;
    const auto kernel = [&](std::string_view name) -> const mtl::ComputePipeline & { return KernelOf(r, volumes, name); };
    const auto encoder = PlaceVolumes(r, chain, viewport, volumes, view_offset);
    const auto each_draw = [&](const mtl::ComputePipeline &pipeline, auto &&count) {
        pipeline.Bind(encoder);
        for (uint32_t i = 0; i < draws.size(); ++i) {
            const uvec2 threads = count(draws[i]);
            if (!threads.x || !threads.y) continue;
            pc.Draw = i;
            encode::SetPushConstants(encoder, pc);
            encoder->dispatchThreads({threads.x, threads.y, 1}, {VolumeGroup, 1, 1});
        }
    };
    if (work.Means) each_draw(kernel("VolumeMeans"), [](const auto &draw) { return uvec2{draw.Interior == VolumeInterior::Even ? 0u : draw.CellCount, 1}; });
    if (work.Coefficients && volumes.GatherCells) {
        if (volumes.Shapes) {
            each_draw(kernel("VolumeCoverage"), [](const auto &draw) { return draw.Interior == VolumeInterior::None ? uvec2{} : uvec2{draw.GatherCells.x, draw.GatherCells.y}; });
            mtl::ComputeBarrier(encoder);
        }
        each_draw(kernel("VolumeGatherCoefficients"), [](const auto &draw) { return uvec2{draw.GatherCells.x * draw.GatherCells.y * draw.GatherCells.z, 1}; });
    }
    if (work.Means || work.Coefficients) mtl::ComputeBarrier(encoder);
    if (viewport.Rays) viewport.Rays->Bind(chain.Cmd, hit_instances);
    if (work.Cells) {
        const bool studio = pc.KeyLight != InvalidOffset;
        const auto terms = volumes.Terms.GetSpan<VolumeTerm>();
        each_draw(studio ? kernel("VolumeKeyCells") : *lighting->VolumeCells, [&](const auto &draw) {
            return Scatters(terms, draw) ? uvec2{draw.CellCount, LightsOf(view, studio) + uint32_t(!studio && view.MeshLightCount)} : uvec2{};
        });
    }
    const auto dispatch = [&](const mtl::ComputePipeline &pipeline, MTL::Size threads, MTL::Size group) {
        pipeline.Bind(encoder);
        encoder->dispatchThreads(threads, group);
        mtl::ComputeBarrier(encoder);
    };
    // Scatter the light of the last source, and write the source of the next iteration.
    const auto iterate = [&](bool start) {
        pc.Start = start;
        encode::SetPushConstants(encoder, pc);
        encoder->setThreadgroupMemoryLength(VolumeGroup * sizeof(VolumeDots), 0);
        dispatch(kernel("VolumeScatter"), {volumes.GatherCells, 1, 1}, {VolumeGroup, 1, 1});
        if (!start) dispatch(kernel("VolumeQuotient"), {1, 1, 1}, {1, 1, 1});
        dispatch(kernel("VolumeAdvance"), {volumes.GatherCells, 1, 1}, {VolumeGroup, 1, 1});
    };
    if (work.Direct && volumes.GatherCells) {
        dispatch(*lighting->VolumeDirect, {volumes.GatherCells, 1, 1}, {VolumeGroup, 1, 1});
        if (volumes.Hits) dispatch(*lighting->VolumeHits, {VolumeGatherRays, volumes.GatherCells, 1}, {VolumeGatherRays, 4, 1});
        iterate(true);
    }
    for (uint32_t step = 0; step < work.Steps; ++step) iterate(false);
}

void ShadeVolumes(state::Registry &r, mtl::PassChain &chain, const Viewport &viewport, const RenderTargets::VolumeResourcesT &volumes, uint32_t view_offset, uint64_t glass_groups) {
    const auto shade = chain.BeginCompute("VolumeShade", MTL::StageDispatch | MTL::StageFragment);
    encode::BindScene(shade, r.Resources.get<const mtl::BindlessSet>(), r.Resources.get<const GpuBuffers>(), viewport, view_offset);
    encode::SetPushConstants(shade, volumes.Constants);
    if (const auto *splats = viewport.Targets.Splats.get(); splats && volumes.SplatLayers) {
        shade.Cmd->SetTexture(*splats->Front, 3);
        if (splats->Back) shade.Cmd->SetTexture(*splats->Back, 4);
        shade.Cmd->SetTexture(*splats->Distance, 5);
        if (splats->Holdout) shade.Cmd->SetTexture(*splats->Holdout, 6);
    }
    if (volumes.Refractions) {
        KernelOf(r, volumes, "VolumeRefract", volumes.Motion, volumes.SplatLayers).Bind(shade);
        shade->dispatchThreadgroups(glass_groups, {FragmentThreadgroup, 1, 1});
        mtl::ComputeBarrier(shade);
    }
    KernelOf(r, volumes, "VolumeShade", volumes.Motion, volumes.SplatLayers).Bind(shade);
    shade.Cmd->SetBuffer(*volumes.Tiles, 0, BufferIndex_Tiles);
    shade.Cmd->SetTexture(*viewport.Targets.Screen->VisibilityDepth, 0);
    shade.Cmd->SetTexture(*volumes.Light, 1);
    shade.Cmd->SetTexture(*volumes.Transmittance, 2);
    shade->dispatchThreadgroups((*volumes.Tiles)->gpuAddress(), ThreadgroupSize::Tile8);
}

void CompositeVolumes(state::Registry &r, mtl::RenderEncoder encoder, const RenderTargets::VolumeResourcesT &volumes) {
    encoder.Cmd->SetTexture(*volumes.Light, 0);
    encoder.Cmd->SetTexture(*volumes.Transmittance, 1);
    DrawTiles(r, encoder, volumes, PassesOf(r).Composite, "VolumeCompositeFragment", mtl::Format::HdrColor, {.Test = false, .Write = false});
}

void OutlineVolumes(state::Registry &r, mtl::RenderEncoder encoder, const RenderTargets::VolumeResourcesT &volumes) {
    DrawTiles(r, encoder, volumes, PassesOf(r).Outline, "VolumeOutlineFragment", mtl::Format::Float2, {});
}

void DrawVolumeBricks(state::Registry &r, mtl::RenderEncoder encoder, std::span<const uint8_t> instance_states) {
    auto &bricks = PassesOf(r).Bricks;
    if (!bricks) bricks = StrokePipeline(LibrariesOf(r), {"VolumeBricks.metal", "VolumeBricksMesh"});
    bricks->Bind(encoder);
    const auto &store = r.Resources.get<const VolumeStore>();
    const auto records = store.LatticeRecords.GetSpan<VolumeLattice>();
    for (const auto [_, volume, models] : r.view<const MeshVolume, const ModelsBuffer>().each()) {
        if (volume.Lattice == InvalidOffset) continue; // Without grids of its own
        const auto &record = records[volume.Lattice];
        VolumeBricksPushConstants pc{.ObjectFromVoxel = volume.ObjectFromVoxel, .Store = BuffersOf(store), .Lattice = volume.Lattice};
        for (uint32_t slot = models.InstanceRange.Offset; slot < models.InstanceRange.Offset + models.InstanceCount; ++slot) {
            if (instance_states[slot] & InstancePrimaryHidden) continue;
            pc.Instance = slot;
            // Each dispatch stays within the mesh grid's dimension limit.
            const auto groups = (record.BrickCount + record.TileCount + 3u) / 4u;
            for (pc.FirstGroup = 0; pc.FirstGroup < groups; pc.FirstGroup += GpuBuffers::MeshletDispatchChunkSize) {
                encode::SetMeshPushConstants(encoder, pc);
                encoder->drawMeshThreadgroups({std::min(groups - pc.FirstGroup, GpuBuffers::MeshletDispatchChunkSize), 1, 1}, {1, 1, 1}, {96, 1, 1});
            }
        }
    }
}

void PickVolumes(state::Registry &r, mtl::PassChain &chain, const Viewport &viewport, const ObjectSelectQuery &query, uvec2 origin, uvec2 extent, bool occluded_by_depth) {
    if (!viewport.Targets.Volumes) return;
    const auto encoder = chain.BeginCompute("VolumePick", MTL::StageFragment | MTL::StageDispatch);
    encode::BindCompute(encoder, KernelOf(r, *viewport.Targets.Volumes, "VolumePick"), r.Resources.get<const mtl::BindlessSet>(), r.Resources.get<const GpuBuffers>(), viewport);
    encoder.Cmd->SetTexture(*viewport.Targets.Screen->VisibilityDepth, 0);
    encode::SetPushConstants(encoder, VolumePickPushConstants{query, origin, extent, occluded_by_depth});
    encoder->dispatchThreads({extent.x, extent.y, 1}, ThreadgroupSize::Tile8);
}
