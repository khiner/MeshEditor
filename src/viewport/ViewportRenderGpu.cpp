#include "viewport/ViewportRenderGpu.h"
#include "gpu/FastGiPushConstants.h"
#include "gpu/RenderVarPushConstants.h"
#include "graph/Cook.h"
#include "graph/Graph.h"
#include "metal/Gpu.h"
#include "scene/Instance.h"
#include <numeric>

#include "Camera.h"
#include "Profile.h"
#include "Variant.h"
#include "animation/AnimationChanges.h"
#include "animation/Keying.h"
#include "animation/MorphWeights.h"
#include "armature/ArmatureComponents.h"
#include "audio/AudioQueries.h"
#include "audio/SoundVertices.h"
#include "gpu/AreaShadowBounds.h"
#include "gpu/BoundsReducePushConstants.h"
#include "gpu/DepthPyramidReducePushConstants.h"
#include "gpu/FragmentList.h"
#include "gpu/GeometryEditJob.h"
#include "gpu/LightCulling.h"
#include "gpu/MeshletCullPushConstants.h"
#include "gpu/MotionBlurAccumulatePushConstants.h"
#include "gpu/MotionBlurGatherPushConstants.h"
#include "gpu/MotionBlurResolvePushConstants.h"
#include "gpu/MotionBlurTilesFlattenPushConstants.h"
#include "gpu/ObjectOriginPushConstants.h"
#include "gpu/OverlayDispatch.h"
#include "gpu/OverlayJobCullPushConstants.h"
#include "gpu/OverlayJobDrawPushConstants.h"
#include "gpu/PosedMeshletBoundsPushConstants.h"
#include "gpu/RayEnvironment.h"
#include "gpu/RayLightingPushConstants.h"
#include "gpu/RayReconstructPushConstants.h"
#include "gpu/RayTracingRecord.h"
#include "gpu/ShadowFilterPushConstants.h"
#include "gpu/SilhouetteEdgeColorPushConstants.h"
#include "gpu/SurfacePattern.h"
#include "gpu/VertexBlockPushConstants.h"
#include "gpu/ViewportCompositePushConstants.h"
#include "gpu/VisibilityId.h"
#include "gpu/WireRasterPushConstants.h"
#include "gpu/WireResolvePushConstants.h"
#include "mesh/ElementMembershipWork.h"
#include "mesh/GeometryRefresh.h"
#include "mesh/MeshCreate.h"
#include "mesh/MeshStores.h"
#include "mesh/NormalDeriveGpu.h"
#include "metal/MetalCpp.h"
#include "metal/RenderTarget.h"
#include "numeric/MatrixMath.h"
#include "object/PendingSync.h"
#include "physics/PhysicsTypes.h"
#include "render/Encoding.h"
#include "render/GpuBufferOps.h"
#include "render/GpuSceneState.h"
#include "render/MaterialPatterns.h"
#include "render/MeshTopologyRepair.h"
#include "render/MeshletBoundsRefit.h"
#include "render/MeshletBuild.h"
#include "render/MeshletBuildGpu.h"
#include "render/ObjectGeometry.h"
#include "render/Pipelines.h"
#include "render/RayFilm.h"
#include "render/RenderStores.h"
#include "render/SceneUpdates.h"
#include "render/Textures.h"
#include "scene/WorldTransform.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "timeline/Timeline.h"
#include "viewport/FrameState.h"
#include "viewport/InteractionComponents.h"
#include "viewport/SplatRender.h"
#include "viewport/SurfaceFrame.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportEvents.h"
#include "viewport/ViewportInteractionState.h"
#include "viewport/VolumeRender.h"
#include "volume/MeshVolume.h"

namespace {
mtl::DepthAttachment ScratchDepth(const RenderTargets::ScreenT &screen) {
    return {*screen.ScratchDepth, MTL::LoadActionClear, MTL::StoreActionDontCare};
}

struct ExtrasLine {
    ExtrasLineKind Kind{};
    vec4 Params{};
    uint32_t LineCount{0};
    vec3 Offset{};
};

ExtrasLine ColliderWireParams(const PhysicsShape &shape) {
    constexpr auto CircleSegments = uint32_t(OverlayDispatch::ColliderCircleSegments);
    constexpr uint32_t CapLines = CircleSegments + 4 * (CircleSegments / 2);
    return std::visit(
        overloaded{
            [](const physics::Box &s) { return ExtrasLine{ExtrasLineKind::ColliderBox, vec4{s.Size, 0}, 12}; },
            [](const physics::Sphere &s) { return ExtrasLine{ExtrasLineKind::ColliderSphere, vec4{s.Radius, 0, 0, 0}, 3 * CircleSegments}; },
            [](const physics::Cylinder &s) { return ExtrasLine{ExtrasLineKind::ColliderCylinder, vec4{s.RadiusTop, s.RadiusBottom, s.Height, 0}, 2 * CircleSegments + 4}; },
            [](const physics::Capsule &s) { return ExtrasLine{ExtrasLineKind::ColliderCapsule, vec4{s.RadiusTop, s.RadiusBottom, s.Height, 0}, 2 * CapLines + 4}; },
            [](const auto &) { return ExtrasLine{}; },
        },
        shape
    );
}

ExtrasLine ExtrasGizmoParams(const state::Registry &r, state::Entity object, ObjectType type) {
    constexpr auto HaloLines = uint32_t(OverlayDispatch::ExtrasHaloLines);
    constexpr auto RangeSegments = uint32_t(OverlayDispatch::LightRangeSegments);
    constexpr auto SpotSegments = uint32_t(OverlayDispatch::SpotConeSegments);
    if (type == ObjectType::Empty) return {ExtrasLineKind::Empty, {}, 3};
    if (type == ObjectType::Camera) {
        const auto &c = r.get<const CameraOptics>(object);
        const float factor = c.Parallel ? 1.f : .5f / std::max({c.HalfWidth(), c.HalfHeight, 1.e-10f});
        const float half_w = c.HalfWidth() * factor, half_h = c.HalfHeight * factor;
        const float depth = c.Parallel ? 1.f : c.FocalLength() * factor;
        const float focus = r.all_of<Selected>(object) && c.FStop > 0 ? FocusDepth(r, object, c) : 0;
        return {ExtrasLineKind::Camera, vec4{half_w, half_h, depth, focus}, focus > 0 ? 15u : 11u, {c.ShiftX * factor, c.ShiftY * factor, float(c.Parallel)}};
    }

    if (type != ObjectType::Light) return {};

    const auto &light = r.get<const SceneLight>(object);
    const uint32_t range_lines = light.Range > 0.f ? RangeSegments : 0;
    const float radius = light.Ideal || light.Type == LightType::Dome ? 0.f : light.Radius;
    const auto sphere_lines = radius > 0 ? 3u * SpotSegments : 0u;
    if (light.Type == LightType::Cylinder)
        return {ExtrasLineKind::LightCylinder, vec4{light.Range, light.Length * .5f, radius, 0}, range_lines + HaloLines + (radius > 0 ? 2u * SpotSegments + 4u : 1u)};
    if (light.Type == LightType::Point || light.Type == LightType::Dome)
        return {ExtrasLineKind::LightPoint, vec4{light.Range, 0, 0, radius}, range_lines + sphere_lines + HaloLines};
    if (light.Type == LightType::Directional) {
        return {ExtrasLineKind::LightDirectional, vec4{light.Range, 0, 0, 0}, 8 * 2 + HaloLines};
    }
    if (IsAreaLight(light.Type)) {
        const bool rectangle = light.Type == LightType::Rectangle;
        return {rectangle ? ExtrasLineKind::LightRectangle : ExtrasLineKind::LightEllipse, vec4{light.Range, light.Dimensions().x * .5f, light.Dimensions().y * .5f, 0}, range_lines + (rectangle ? 4u : SpotSegments) + 1u + HaloLines};
    }
    constexpr float SpotDepth{2.f};
    const float outer_angle = std::min(light.OuterConeAngle, Radians(89.f));
    const float inner_angle = std::min(light.InnerAngle(), outer_angle);
    const float outer_radius = SpotDepth * std::tan(outer_angle), inner_radius = SpotDepth * std::tan(inner_angle);
    const uint32_t inner_lines = inner_radius > 0.f ? SpotSegments : 0;
    return {
        ExtrasLineKind::LightSpot,
        vec4{light.Range, outer_radius, inner_radius, radius},
        range_lines + sphere_lines + SpotSegments + inner_lines + SpotSegments + HaloLines,
    };
}

void BuildOverlayJobs(const state::Registry &r, GpuBuffers &buffers, bool bounding_boxes) {
    constexpr uint32_t LinesPerJob{uint32_t(OverlayDispatch::LineGroupLines)};
    const auto &owners = buffers.Instances.Owners;
    // Follow instance draw order for reproducible coplanar lines across loads.
    // Inherit extras from the placement source.
    const auto for_each_job = [&](auto &&emit) {
        for (const auto slot : buffers.GpuInstanceSlots.GetSpan<uint32_t>()) {
            const auto object = owners[slot];
            const auto buffer_entity = r.get<const RenderInstance>(object).Entity;
            if (r.all_of<ObjectExtrasTag>(buffer_entity)) {
                const auto gizmo = ExtrasGizmoParams(r, object, r.get<const ObjectKind>(object).Value);
                emit(OverlayJob{.Kind = OverlayJobKind::Extras, .InstanceIndex = slot, .ExtrasKind = gizmo.Kind, .LocalOffset = gizmo.Offset, .Params = gizmo.Params}, gizmo.LineCount);
            }
            if (const auto *shape = r.try_get<const ColliderShape>(object)) {
                const auto wire = ColliderWireParams(shape->Shape);
                emit(OverlayJob{.Kind = OverlayJobKind::Extras, .InstanceIndex = slot, .ExtrasKind = wire.Kind, .LocalOffset = shape->LocalOffset, .Params = wire.Params}, wire.LineCount);
            }
            if (bounding_boxes && DrawsMesh(r, buffer_entity)) {
                emit(OverlayJob{.Kind = OverlayJobKind::Bounds, .InstanceIndex = slot}, 12u);
            }
            if (const auto *volume = r.try_get<const MeshVolume>(buffer_entity); volume && !volume->Inside) emit(OverlayJob{.Kind = OverlayJobKind::VolumeBounds, .InstanceIndex = slot, .SourceOffset = !volume->Drawn()}, 12u);
            if (const auto *tets = r.try_get<const TetBuffers>(buffer_entity); tets && tets->EdgeIndices.Count != 0u) {
                emit(OverlayJob{.Kind = OverlayJobKind::TetWire, .InstanceIndex = slot, .SourceOffset = tets->Positions.Offset, .IndexOffset = tets->EdgeIndices.Offset}, tets->EdgeIndices.Count / 2u);
            }
        }
    };
    uint32_t count = 0u;
    for_each_job([&](const OverlayJob &, uint32_t lines) { count += (lines + LinesPerJob - 1u) / LinesPerJob; });
    const auto jobs = buffers.ResizeOverlayJobs(count);
    uint32_t write = 0u;
    for_each_job([&](OverlayJob job, uint32_t lines) {
        for (uint32_t first = 0u; first < lines; first += LinesPerJob) {
            job.FirstElement = first;
            job.ElementCount = std::min(LinesPerJob, lines - first);
            jobs[write++] = job;
        }
    });
}

void RecordSceneCounters(const GpuBuffers &buffers, const Viewport &viewport) {
    if (!profile::Enabled) return;
    if (viewport.Targets.Screen) {
        const auto extent = viewport.Targets.Screen->SceneColorImage.Extent;
        profile::RecordCounter("RenderWidth", extent.Width);
        profile::RecordCounter("RenderHeight", extent.Height);
    }
    if (viewport.Targets.RayTracing) {
        const auto &rt = *viewport.Targets.RayTracing;
        const auto pixels = *reinterpret_cast<const uint32_t *>(rt.Work.Contents().data());
        profile::RecordCounter("RayActivePixels", pixels);
        profile::RecordCounter("RayQueueBytes", rt.RayQueue.Length());
        profile::RecordCounter("RayQueueUsedBytes", uint64_t(pixels) * rt.Lobes * sizeof(RayLightingSample));
        profile::RecordCounter("RayWorkBytes", rt.Work.Length());
    }
    profile::RecordCounter("InstanceSlots", buffers.Instances.TransformBuffer.Count<Affine>());
    profile::RecordCounter("MeshletRecords", buffers.Render->Meshlets.Buffer.Count<MeshletRecord>());
    profile::RecordCounter("MeshletInstances", buffers.MeshletInstanceCount);
    profile::RecordCounter("MeshletRecordBytes", buffers.Render->Meshlets.Buffer.UsedSize);
    profile::RecordCounter("MeshletTriangleIdBytes", buffers.Render->MeshletTriangleIds.Buffer.UsedSize);
    profile::RecordCounter("PrimitiveRecordBytes", buffers.Render->Primitives.Buffer.UsedSize);
    profile::RecordCounter("InstanceRecordBytes", buffers.Instances.RecordBuffer.UsedSize);
    profile::RecordCounter("OverlayJobs", buffers.OverlayJobs.Count<OverlayJob>());
    if (buffers.OverlayJobDispatchArgs.Contents().size() >= sizeof(MeshDispatchArgs)) {
        profile::RecordCounter(
            "VisibleOverlayJobs",
            reinterpret_cast<const MeshDispatchArgs *>(buffers.OverlayJobDispatchArgs.Contents().data())->ThreadgroupsX
        );
    }
    if (buffers.SceneCull.Routes.Contents().size() >= sizeof(MeshletRouteState)) {
        const auto &routes = *reinterpret_cast<const MeshletRouteState *>(buffers.SceneCull.Routes.Contents().data());
        const auto count = [&](MeshletRoute route) { return routes.Counts[uint32_t(route)]; };
        profile::RecordCounter("VisibleOpaqueMeshlets", count(MeshletRoute::OpaqueCullBack) + count(MeshletRoute::OpaqueCullFront) + count(MeshletRoute::OpaqueDoubleSided) + count(MeshletRoute::Coverage));
        profile::RecordCounter("VisibleCoverageMeshlets", count(MeshletRoute::Coverage));
        profile::RecordCounter("SelectedCoarseMeshlets", *reinterpret_cast<const uint32_t *>(viewport.MeshletCoarseCount.Contents().data()));
        profile::RecordCounter("VisibleBlendMeshlets", count(MeshletRoute::Blend));
        profile::RecordCounter("VisibleTransmissionMeshlets", count(MeshletRoute::Transmission));
    }
    if (buffers.EditCull.Routes.Contents().size() >= sizeof(MeshletRouteState)) {
        const auto &routes = *reinterpret_cast<const MeshletRouteState *>(buffers.EditCull.Routes.Contents().data());
        profile::RecordCounter("VisibleEditOverlayMeshlets", routes.Counts[uint32_t(MeshletRoute::EditOverlay)]);
    }
    profile::RecordCounter("DeviceAllocatedBytes", buffers.Ctx.Ctx.Device->currentAllocatedSize());
    profile::RecordCounter("GraphicsFootprintBytes", mtl::GraphicsFootprintBytes());
}

constexpr float MinEditOverlayDiameterPixels{2.0f};

// Threadgroup memory lengths must be 16-byte multiples.
constexpr uint32_t AlignedThreadgroupBytes(uint32_t bytes) { return (bytes + 15u) & ~15u; }

// Each prelude pass's slot in PreludeSource::Groups, in recorded order.
enum class PreludeSlot : uint32_t { PosePrepass,
                                    PosedMeshletBounds,
                                    DeriveFaces,
                                    DeriveGather,
                                    BoundsCombine,
                                    Count };

struct PreludeSource {
    uint32_t MeshletJobCount, SurfaceOffset, SurfaceSteps, SurfaceTiles;
    uint32_t FirstPoseTile, FirstBoundsTile;
    uint32_t DeriveGatherFirstTile;
    Range Displacement; // Scratch word offset and number of tiles at the start of level zero.
    uint32_t DisplacementBase;
    bool DisplacedDeformation;
    std::array<uint32_t, uint32_t(PreludeSlot::Count)> Groups;

    bool Has(PreludeSlot slot) const { return Groups[uint32_t(slot)] > 0u; }
    bool Empty() const {
        return std::ranges::all_of(Groups, [](uint32_t groups) { return groups == 0u; });
    }
    void Dispatch(mtl::ComputeEncoder encoder, PreludeSlot slot, MTL::Size group_size) const {
        if (Has(slot)) encoder->dispatchThreadgroups(MTL::Size(Groups[uint32_t(slot)], 1, 1), group_size);
    }
};

// A pose stores normals by handle for vertices, then faces, then corners with sectors.
struct PoseBlockCounts {
    uint32_t Vertices, Faces, Corners;
    uint32_t Normals() const { return Vertices + Faces + Corners; }
};
PoseBlockCounts PoseBlocksOf(const MeshStore::Record &record) {
    return {record.Vertices.Blocks.Values.Count, record.FaceData.Blocks.Values.Count, record.NormalSectors.Count ? record.FaceCorners.Blocks.Values.Count : 0u};
}
// Store the entry's normals in the pose's run of blocks.
void PlaceNormals(NormalDeriveEntry &entry, PoseBlockCounts blocks, uint32_t first_block) {
    entry.FirstVertexNormal = first_block * MeshElementBlockSize;
    entry.FirstFaceNormal = entry.FirstVertexNormal + blocks.Vertices * MeshElementBlockSize;
    entry.FirstCornerNormal = entry.FirstFaceNormal + blocks.Faces * MeshElementBlockSize;
}

// The prelude recorders require scene bindings on the encoder.

NormalDerivePushConstants MakeNormalDerivePc(const GpuBuffers &buffers) {
    return {
        .EntriesSlot = buffers.NormalDeriveEntries.Buffer.Slot,
        .TileMapSlot = buffers.SparseDeriveTiles.Slot,
        .PositionSlot = buffers.PosedPositions.Buffer.Slot,
        .VertexNormalSlot = buffers.PosedNormals.Buffer.Slot,
        .FaceNormalSlot = buffers.PosedNormals.Buffer.Slot,
    };
}

void RecordPosedNormals(mtl::ComputeEncoder compute, const MeshPipelines &mesh_pipelines, const GpuBuffers &buffers, const PreludeSource &source, uint32_t positions = InvalidSlot) {
    if (!source.Has(PreludeSlot::DeriveFaces)) return;
    auto pc = MakeNormalDerivePc(buffers);
    if (positions != InvalidSlot) pc.PositionSlot = positions;
    mesh_pipelines[MeshPass::VertexNormalDerive].Bind(compute);
    for (auto slot : {PreludeSlot::DeriveFaces, PreludeSlot::DeriveGather}) {
        encode::SetPushConstants(compute, pc);
        source.Dispatch(compute, slot, ThreadgroupSize::Linear256);
        mtl::ComputeBarrier(compute);
        pc.Phase = 1u;
        pc.FirstTile = source.DeriveGatherFirstTile;
    }
}

void RecordPosePrepass(mtl::ComputeEncoder encoder, const Pipelines &pipelines, const MeshPipelines &mesh_pipelines, const GpuBuffers &buffers, const PreludeSource &source, uint32_t shutter_positions = InvalidSlot) {
    BoundsReducePushConstants pc{
        .BoundsEntrySlot = buffers.BoundsReduceEntries.Buffer.Slot,
        .BoundsSlot = source.SurfaceOffset,
        .TileMapSlot = buffers.SparseBoundsTiles.Slot,
        .PositionsOnly = shutter_positions != InvalidSlot,
    };
    const auto pose = [&](uint32_t first, uint32_t count) {
        if (!count) return;
        pipelines.PosePrepass.Bind(encoder);
        SetThreadgroupMemoryLength(encoder, ThreadgroupMemory::BoundsFoldVector, 0);
        SetThreadgroupMemoryLength(encoder, ThreadgroupMemory::BoundsFoldVector, 1);
        pc.FirstTile = first;
        encode::SetPushConstants(encoder, pc);
        encoder->dispatchThreadgroups(MTL::Size(count, 1, 1), ThreadgroupSize::Linear256);
        mtl::ComputeBarrier(encoder);
    };
    for (pc.Level = source.SurfaceSteps; pc.Level; --pc.Level) pose(source.SurfaceOffset / 2u - source.SurfaceTiles, source.SurfaceTiles);
    // Static displacement reads the original mesh directly. Only deformed inputs need a base pose and normals.
    const auto [scratch, tiles] = source.Displacement;
    const auto skip = source.DisplacedDeformation ? 0u : tiles;
    pose(source.FirstPoseTile + skip, source.Groups[uint32_t(PreludeSlot::PosePrepass)] - skip);
    if (!tiles) return;
    if (source.DisplacedDeformation) RecordPosedNormals(encoder, mesh_pipelines, buffers, source, shutter_positions);
    pc.FirstTile = source.FirstPoseTile;
    pc.BoundsSlot = source.DisplacementBase;
    pc.Displacement = scratch;
    mtl::Bind(encoder, *pipelines.Displace, BufferIndex_Programs);
    encode::SetPushConstants(encoder, pc);
    encoder->dispatchThreadgroups(MTL::Size(tiles, 1, 1), ThreadgroupSize::Linear256);
    mtl::ComputeBarrier(encoder);
    pose(pc.FirstTile, tiles);
}

void RecordInstanceBounds(mtl::ComputeEncoder encoder, const Pipelines &pipelines, const GpuBuffers &buffers, const PreludeSource &source) {
    pipelines.BoundsCombine.Bind(encoder);
    encode::SetPushConstants(encoder, BoundsReducePushConstants{
                                          .BoundsEntrySlot = buffers.BoundsReduceEntries.Buffer.Slot,
                                          .BoundsSlot = buffers.Instances.BoundsBuffer.Slot,
                                          .TileMapSlot = buffers.SparseBoundsTiles.Slot,
                                          .FirstTile = source.FirstBoundsTile,
                                      });
    SetThreadgroupMemoryLength(encoder, ThreadgroupMemory::BoundsFoldVector, 0);
    SetThreadgroupMemoryLength(encoder, ThreadgroupMemory::BoundsFoldVector, 1);
    source.Dispatch(encoder, PreludeSlot::BoundsCombine, ThreadgroupSize::Linear256);
}

void RecordPosedMeshletBounds(mtl::ComputeEncoder encoder, const Pipelines &pipelines, const GpuBuffers &buffers, const PreludeSource &source) {
    pipelines.PosedMeshletBounds.Bind(encoder);
    encode::SetPushConstants(encoder, PosedMeshletBoundsPushConstants{
                                          .JobsSlot = buffers.SparsePosedMeshletBoundsJobs.Slot,
                                          .JobCount = source.MeshletJobCount,
                                          .MeshletSlot = buffers.Render->Meshlets.Buffer.Slot,
                                          .MeshletVertexSlot = buffers.Render->MeshletVertexCorners.Buffer.Slot,
                                          .MeshletLiveSlot = buffers.Render->Meshlets.Live.Buffer.Slot,
                                      });
    source.Dispatch(encoder, PreludeSlot::PosedMeshletBounds, ThreadgroupSize::Linear32);
}

// Bindless dependencies require explicit barriers between pose and bounds levels.
void RecordPrelude(mtl::ComputeEncoder compute, const Pipelines &pipelines, const MeshPipelines &mesh_pipelines, const GpuBuffers &buffers, const PreludeSource &source) {
    if (source.Has(PreludeSlot::PosePrepass)) RecordPosePrepass(compute, pipelines, mesh_pipelines, buffers, source);
    RecordPosedNormals(compute, mesh_pipelines, buffers, source);
    if (source.Has(PreludeSlot::PosedMeshletBounds)) RecordPosedMeshletBounds(compute, pipelines, buffers, source);
    if (source.Has(PreludeSlot::BoundsCombine)) RecordInstanceBounds(compute, pipelines, buffers, source);
}

PreludeSource GatherPrelude(state::Registry &r, bool every_posed, std::span<const state::Entity> surfaces_only = {}) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto entries = buffers.BoundsReduceEntries.Buffer.GetMutableSpan<BoundsEntry>();
    std::vector<SurfacePose> surfaces;
    std::vector<uvec2> control_tiles, displacement;
    uint32_t steps = 0, scratch = 0;
    bool displaced_deformation = false;
    std::vector<uvec2> poses, bounds, faces, gathers;
    std::vector<PosedMeshletBoundsJob> jobs;
    uint32_t groups = 0u;
    const auto gather = [&](state::Entity mesh_entity, const BoundsRun &run) {
        for (uint32_t i = 0u; i < run.Entries.Count; ++i) bounds.push_back({run.Entries.Offset + i, 0u});
        const auto &record = RecordOf(r, mesh_entity);
        if (!run.Posed()) {
            entries[run.Entries.Offset].VertexRoot = meshes.GetVertexSelectionRoot(record.StoreId);
            return;
        }
        InvalidateRayPositions(*buffers.RayGeometry, record.StoreId);
        SurfacePose pose;
        const bool skin = SurfacePoseOf(r, mesh_entity, pose);
        // The surface sampler evaluates displacement after posing and subdivision.
        const bool displaced = surfaces_only.empty() && r.all_of<MeshDisplacement>(mesh_entity);
        displaced_deformation |= displaced && (skin || record.SkinGroups || record.MorphTargetCount);
        for (auto [i, entry] : std::views::enumerate(entries.subspan(run.Entries.Offset, run.Entries.Count))) {
            entry.Surface = InvalidOffset;
            if (!skin) continue;
            entry.Surface = uint32_t(surfaces.size());
            pose.Scratch = scratch;
            scratch += 3u * pose.Stride * std::min(pose.Steps, 2u);
            steps = std::max(steps, pose.Steps);
            surfaces.push_back(pose);
            if (run.DeriveEntries.Count) {
                auto &limit = buffers.NormalDeriveEntries.GetMutable({run.DeriveEntries.Offset + uint32_t(i), 1})[0].Limit;
                limit = pose.Limit && !displaced ? LimitSamples{{buffers.SparseBoundsTiles.Slot, pose.Scratch + ((pose.Steps - 1u) & 1u) * 3u * pose.Stride}} : LimitSamples{};
            }
            // A hole may retire whole blocks that still contribute to an earlier refinement pass.
            for (uint32_t tile = 0; tile < TileCount(pose.Stride, 256u); ++tile) control_tiles.emplace_back(run.Entries.Offset + uint32_t(i), tile);
        }
        const auto pair = [&](std::vector<uvec2> &tiles, Range entries, const MeshElements &elements) {
            for (uint32_t i = 0u; i < entries.Count; ++i) {
                for (uint32_t block = 0u; block < elements.Blocks.Values.Count; ++block) tiles.push_back({entries.Offset + i, block});
            }
        };
        pair(displaced ? displacement : poses, run.Entries, record.Vertices);
        pair(faces, run.DeriveEntries, record.FaceData);
        pair(gathers, run.DeriveEntries, record.Vertices);
        const auto job_words = buffers.PreludeTiles.Get(run.Tiles).first(2u * run.MeshletJobs);
        if (job_words.empty()) return;
        // Bound clusters once per pose through its first instance.
        for (const auto &entry : entries.subspan(run.Entries.Offset, run.Entries.Count)) {
            for (uint32_t j = 0u; j < job_words.size(); j += 2u) {
                jobs.push_back({groups, job_words[j + 1u], entry.FirstInstance, job_words[j]});
                groups += job_words[j + 1u];
            }
        }
    };
    if (surfaces_only.empty()) {
        for (const auto [mesh_entity, run] : r.view<const MeshBoundsDirty, const BoundsRun>().each()) gather(mesh_entity, run);
        r.clear<MeshBoundsDirty>();
    } else {
        for (const auto mesh : surfaces_only) {
            if (!r.all_of<MeshBoundsDirty, BoundsRun>(mesh)) continue;
            gather(mesh, r.get<const BoundsRun>(mesh));
            r.remove<MeshBoundsDirty>(mesh);
        }
    }
    if (every_posed) {
        for (const auto [mesh_entity, run, _] : r.view<const BoundsRun, const PosedLayout>(state::Exclude<MeshBoundsDirty>).each()) gather(mesh_entity, run);
    }
    // Pack ping-pong positions first so their offsets are final during gather.
    const auto displaced_tiles = uint32_t(displacement.size());
    uint32_t tile_count = (scratch + 1u) / 2u + displaced_tiles;
    const auto first_pose = tile_count - displaced_tiles;
    tile_count += uint32_t(poses.size());
    const auto first_bounds = tile_count;
    tile_count += uint32_t(bounds.size());
    tile_count += uint32_t(control_tiles.size());
    const Range displaced{tile_count * 2u + uint32_t(surfaces.size() * sizeof(SurfacePose) / 4u), displaced_tiles};
    const auto bounds_tiles = buffers.SparseBoundsTiles.SetCount<uvec2>((displaced.Offset + 1u) / 2u + displaced.Count * MeshElementBlockSize * 3u / 2u);
    if (!surfaces.empty()) {
        std::ranges::copy(control_tiles, bounds_tiles.begin() + tile_count - control_tiles.size());
        std::memcpy(bounds_tiles.data() + tile_count, surfaces.data(), surfaces.size() * sizeof(SurfacePose));
    }
    std::ranges::copy(displacement, bounds_tiles.begin() + first_pose);
    std::ranges::copy(poses, bounds_tiles.begin() + first_pose + displaced_tiles);
    std::ranges::copy(bounds, bounds_tiles.begin() + first_bounds);
    const auto derive_tiles = buffers.SparseDeriveTiles.SetCount<uvec2>(uint32_t(faces.size() + gathers.size()));
    std::ranges::copy(gathers, std::ranges::copy(faces, derive_tiles.begin()).out);
    std::ranges::copy(jobs, buffers.SparsePosedMeshletBoundsJobs.SetCount<PosedMeshletBoundsJob>(uint32_t(jobs.size())).begin());
    return {
        uint32_t(jobs.size()),
        tile_count * 2u,
        steps,
        uint32_t(control_tiles.size()),
        first_pose,
        first_bounds,
        uint32_t(faces.size()),
        displaced,
        uint32_t(DisplacementRecords(r.Resources.get<const MaterialPatterns>()).size()),
        displaced_deformation,
        {uint32_t(poses.size()) + displaced.Count, groups, uint32_t(faces.size()), uint32_t(gathers.size()), uint32_t(bounds.size())},
    };
}

MeshletCullPushConstants MakeMeshletCullSlotsPc(const GpuBuffers &buffers, const Viewport &viewport, const MeshletCullOutput &output) {
    return {
        .WorkRangeSlot = buffers.MeshletWorkRanges.Slot,
        .WorkBlockSlot = buffers.MeshletWorkBlocks.Slot,
        .LodNodeSlot = buffers.Render->LodNodes.Buffer.Slot,
        .LodFrontierBlockStateSlot = buffers.LodFrontierBlockStates.Slot,
        .LodExpandArgsSlot = buffers.LodExpandArgs.Slot,
        .WorkStateSlot = buffers.MeshletWorkState.Slot,
        .WorkDispatchArgsSlot = buffers.MeshletWorkDispatchArgs.Slot,
        .BlockStateSlot = buffers.MeshletCullBlocks.Slot,
        .ClassificationSlot = buffers.MeshletClassifications.Slot,
        .VisibleSlot = output.Visible.Slot,
        .InstanceMapSlot = buffers.GpuInstanceSlots.Slot,
        .InstanceSlot = buffers.Instances.RecordBuffer.Slot,
        .PrimitiveSlot = buffers.Render->Primitives.Buffer.Slot,
        .MeshletSlot = buffers.Render->Meshlets.Buffer.Slot,
        .ClusterGroupSlot = buffers.Render->ClusterGroups.Buffer.Slot,
        .BoundsSlot = buffers.Instances.BoundsBuffer.Slot,
        .RouteStateSlot = output.Routes.Slot,
        .DispatchArgsSlot = output.DispatchArgs.Slot,
        .DispatchChunkCount = output.ChunkCount,
        .DispatchChunkSize = GpuBuffers::MeshletDispatchChunkSize,
        .CoarseCountSlot = viewport.MeshletCoarseCount.Slot,
    };
}

void RecordMeshletCompaction(mtl::ComputeEncoder encoder, const Pipelines &pipelines, const GpuBuffers &buffers) {
    const auto dispatch_meshlets = [&](const mtl::ComputePipeline &pipeline) {
        pipeline.Bind(encoder);
        const uint32_t prefix_bytes = GpuBuffers::MeshletRouteCount * (GpuBuffers::MeshletCullBlockSize / 32u + 1u) * sizeof(uint32_t);
        SetThreadgroupMemoryLength(encoder, AlignedThreadgroupBytes(prefix_bytes), 0);
        encoder->dispatchThreadgroups((*buffers.MeshletWorkDispatchArgs)->gpuAddress(), MTL::Size(GpuBuffers::MeshletCullBlockSize, 1, 1));
    };
    dispatch_meshlets(pipelines.MeshletCullBlockCount);
    mtl::ComputeBarrier(encoder);
    pipelines.MeshletCullPrefix.Bind(encoder);
    SetThreadgroupMemoryLength(encoder, AlignedThreadgroupBytes(GpuBuffers::MeshletRouteCount * sizeof(uint32_t)), 0);
    encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), ThreadgroupSize::Linear256);
    mtl::ComputeBarrier(encoder);
    dispatch_meshlets(pipelines.MeshletCullEmit);
}

void DrawMeshletList(
    mtl::RenderEncoder encoder, const GpuBuffers &buffers, uint32_t route, uint32_t required_instance_flags,
    uint32_t visibility_transmission = 0, bool fragment_pc = false,
    uint32_t mesh_threads = 160u, uint32_t edit_edge_corner = 0u, const MeshletCullOutput *cull = nullptr
) {
    const auto &output = cull ? *cull : buffers.SceneCull;
    // Visibility IDs reserve a fixed bit range for the visible-list index.
    if (fragment_pc) {
        const auto visible_count = output.Visible.Count<VisibleMeshlet>();
        constexpr uint64_t index_limit = uint64_t{1} << uint32_t(VisibilityId::IndexBits);
        profile::RecordCounter("VisibleMeshletIndexOverflow", visible_count > index_limit ? double(visible_count - index_limit) : 0.0);
    }
    auto pc = encode::MeshletDrawPc(
        buffers, output, route, required_instance_flags,
        visibility_transmission, edit_edge_corner
    );
    for (uint32_t chunk = 0; chunk < output.ChunkCount; ++chunk) {
        pc.VisibleOffset = chunk * GpuBuffers::MeshletDispatchChunkSize;
        if (fragment_pc) encode::SetPushConstants(encoder, pc);
        else encode::SetMeshPushConstants(encoder, pc);
        const auto args_offset = (route * output.ChunkCount + chunk) * sizeof(MeshDispatchArgs);
        encoder->drawMeshThreadgroups((*output.DispatchArgs)->gpuAddress() + args_offset, MTL::Size(1, 1, 1), MTL::Size(mesh_threads, 1, 1));
    }
}

constexpr std::pair<MeshletRoute, MTL::CullMode> VisibilityRoutes[]{
    {MeshletRoute::OpaqueCullBack, MTL::CullModeBack},
    {MeshletRoute::OpaqueCullFront, MTL::CullModeFront},
    {MeshletRoute::OpaqueDoubleSided, MTL::CullModeNone},
    {MeshletRoute::Coverage, MTL::CullModeNone},
};

void RecordDepthPyramid(
    mtl::ComputeEncoder encoder, const mtl::BindlessSet &slots, const GpuBuffers &buffers, const Viewport &viewport, const Pipelines &pipelines,
    const RenderTargets::ScreenT::Pyramid &pyramid, uint32_t pyramid_sampler, uint32_t first_level,
    uint32_t source_sampler, mtl::Extent2D source_extent, bool nearest, uint32_t ubo_offset
) {
    encode::BindCompute(encoder, pipelines.DepthPyramidReduce, slots, buffers, viewport, ubo_offset);
    const auto &mips = pyramid.Mips;
    for (uint32_t base = first_level; base < uint32_t(mips.size()); base += 6) {
        // Bindless mip dependencies need an explicit barrier.
        if (base > first_level) mtl::ComputeBarrier(encoder);
        const auto src_extent = base == 0 ? source_extent : mips[base - 1].Extent;
        const DepthPyramidReducePushConstants pc{
            .SrcSamplerSlot = base == 0 ? source_sampler : pyramid_sampler,
            .SrcLod = base == 0 ? 0 : base - 1,
            .SrcWidth = src_extent.Width,
            .SrcHeight = src_extent.Height,
            .DstSlots = [&] {
                std::array<uint32_t, 6> dst;
                for (uint32_t k = 0; k < dst.size(); ++k) dst[k] = base + k < mips.size() ? mips[base + k].Slot : InvalidSlot;
                return dst;
            }(),
            .Nearest = nearest,
        };
        encode::SetPushConstants(encoder, pc);
        SetThreadgroupMemoryLength(encoder, ThreadgroupMemory::DepthPyramidTile, 0);
        encoder->dispatchThreadgroups(
            MTL::Size((mips[base].Extent.Width + 31) / 32, (mips[base].Extent.Height + 31) / 32, 1),
            ThreadgroupSize::Tile16
        );
    }
}

// The visibility and depth pair is intact here, and no shading variant needs velocity outputs.
void RecordMotionBlurPostFx(state::Registry &r, const Viewport &viewport, mtl::PassChain &chain, uint32_t ubo_offset) {
    const auto &slots = r.Resources.get<const mtl::BindlessSet>();
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto &main = GetPipelines(r).Main;
    const auto &targets = viewport.Targets;
    const auto &blur = *targets.MotionBlur;
    const auto &samplers = viewport.Samplers;
    const auto extent = targets.Screen->SceneColorImage.Extent;
    const auto tiles = blur.TileImage.Extent;
    const auto view_ubo = viewport.SceneViewUBO.Contents();
    const auto &view = *reinterpret_cast<const SceneViewUBO *>(view_ubo.data() + ubo_offset);
    const auto compute = chain.BeginCompute("BlurTiles", MTL::StageFragment);
    encode::BindCompute(compute, main.MotionBlurTilesFlatten, slots, buffers, viewport, ubo_offset);
    const auto &previous = *reinterpret_cast<const SceneViewUBO *>(view_ubo.data() + GpuBuffers::SceneViewUboOffset(1));
    const auto &next = *reinterpret_cast<const SceneViewUBO *>(view_ubo.data() + GpuBuffers::SceneViewUboOffset(2));
    const uint32_t camera_motion = view.ViewProj != previous.ViewProj || view.ViewProj != next.ViewProj;
    const auto motion = [&](uint32_t i) { return viewport.BlurSurfaces[i] ? viewport.BlurSurfaces[i]->MotionSlot() : InvalidSlot; };
    encode::SetPushConstants(compute, MotionBlurTilesFlattenPushConstants{encode::VisibilityDecodePc(buffers), Inverse(view.ViewProj), camera_motion, motion(0), motion(1)});
    compute.Cmd->SetBuffer(*viewport.SceneViewUBO, GpuBuffers::SceneViewUboOffset(1), 5);
    compute.Cmd->SetBuffer(*viewport.SceneViewUBO, GpuBuffers::SceneViewUboOffset(2), 6);
    compute.Cmd->SetBuffer(*blur.TileIndirection, 0, 7);
    compute.Cmd->SetTexture(*targets.Screen->VisibilityImage, 0);
    compute.Cmd->SetTexture(*targets.Screen->VisibilityDepth, 1);
    compute.Cmd->SetTexture(*blur.VelocityImage, 2);
    compute.Cmd->SetTexture(*blur.TileImage, 3);
    SetThreadgroupMemoryLength(compute, 16, 0);
    SetThreadgroupMemoryLength(compute, 16, 1);
    compute->dispatchThreadgroups(MTL::Size(tiles.Width, tiles.Height, 1), ThreadgroupSize::Tile8);
    mtl::ComputeBarrier(compute);
    encode::BindCompute(compute, main.MotionBlurTilesDilate, slots, buffers, viewport, ubo_offset);
    compute.Cmd->SetBuffer(*blur.TileIndirection, 0, 5);
    compute.Cmd->SetTexture(*blur.TileImage, 0);
    compute->dispatchThreadgroups(MTL::Size((tiles.Width + 7) / 8, (tiles.Height + 7) / 8, 1), ThreadgroupSize::Tile8);

    const std::array colors{mtl::DiscardColor(*blur.OutputImage)};
    const auto pass = mtl::MakePassDescriptor(colors);
    const auto render = encode::BeginScenePass(chain, pass.get(), "BlurGather", {{MTL::StageDispatch | MTL::StageFragment | MTL::StageBlit, MTL::StageFragment}}, extent, slots, buffers, viewport, ubo_offset);
    main.MotionBlurGather.Bind(render);
    render.Cmd->SetBuffer(*blur.TileIndirection, 0, 5);
    render.Cmd->SetTexture(*blur.TileImage, 0);
    const auto inverse_projection = Inverse(viewport.FrameView.Camera.Projection(float(extent.Width) / float(extent.Height)));
    const float noise_phase = r.get<const PlaybackFrame>(state::Document).Value * std::numbers::phi_v<float>;
    encode::SetPushConstants(render, MotionBlurGatherPushConstants{samplers.SceneDepth, samplers.Velocity, samplers.SceneColor, noise_phase - std::floor(noise_phase), {inverse_projection[2].z, inverse_projection[3].z, inverse_projection[2].w, inverse_projection[3].w}});
    render->drawPrimitives(MTL::PrimitiveTypeTriangleStrip, NS::UInteger(0), NS::UInteger(4));
}

struct DisplayContext {
    DisplayContext(const state::Registry &r)
        : R(r), Buffers(r.Resources.get<const GpuBuffers>()), Meshes(r.Resources.get<const MeshStore>()),
          Displays(r.Resources.get<const GpuSceneState>().Displays), Mode(r.get<const Interaction>(state::Document).Mode),
          Primaries(r.get<const EditPrimaries>(state::Document).Drawn), SelectedMeshes(r.get<const SelectionFlags>(state::Document).ShownMeshes),
          Previews(SurfacePreviews(r)) {
        if (Mode == InteractionMode::Excite) {
            for (const auto [_, geometry, __] : r.view<const ObjectGeometry, const SoundVertices>().each()) SoundMeshes.insert(geometry.Entity);
        }
    }

    const state::Registry &R;
    const GpuBuffers &Buffers;
    const MeshStore &Meshes;
    const DisplayUnion &Displays;
    InteractionMode Mode;
    const selection::PrimaryEditObjectMap &Primaries;
    const std::vector<state::Entity> &SelectedMeshes;
    std::unordered_set<state::Entity> SoundMeshes;
    selection::PrimaryEditObjectMap Previews;

    bool OutlinesArmatureBones(state::Entity armature) const {
        if (Mode == InteractionMode::Edit || Mode == InteractionMode::Pose) return R.all_of<Active>(armature);
        return R.all_of<Selected>(armature);
    }
};

BoundsEntry MeshBoundsEntry(const MeshStore &meshes, uint32_t store_id, const ModelsBuffer &models) {
    return {
        .FirstInstance = models.InstanceRange.Offset,
        .InstanceCount = models.InstanceCount,
        .Selection = meshes.GetEditSelectionStorage(store_id),
        .VertexLiveSlot = meshes.Arenas().Vertices.Live.Buffer.Slot,
    };
}

struct MeshDisplayState {
    MeshDisplay Display;
    uint8_t Overlays{0};
    SlotOffset CageFaces;
    uint32_t CageMesh{};
};

MeshDisplayState ComputeMeshDisplay(const DisplayContext &c, state::Entity mesh_entity, const MeshStore::Record &mb) {
    const auto &r = c.R;
    const auto &meshes = c.Meshes;
    const auto pose = PoseBlocksOf(mb);
    MeshDisplay d{
        .Bases = RenderBasesOf(mb),
        .MeshletCount = mb.MeshletData.Count,
        .LodNodes = mb.LodNodes.Offset,
        .LodFirstMeshlet = TreeFirstItem(mb.LodNodes.Count),
        .SkinGroups = mb.SkinGroups,
        .MorphTargetCount = mb.MorphTargetCount,
        .PosedFaces = pose.Vertices * MeshElementBlockSize,
        .PosedCorners = (pose.Vertices + pose.Faces) * MeshElementBlockSize,
        .Payloads = PayloadBasesOf(mb),
    };
    const bool mesh_record = DrawsMesh(r, mesh_entity);
    const uint32_t faces = mesh_record ? mb.FaceData.Count : 0u, edges = mesh_record ? mb.EdgeData.Count : 0u;
    const bool meshlets = mb.MeshletData.Count > 0u;
    const auto primary = c.Primaries.find(mesh_entity);
    const bool has_primary = primary != c.Primaries.end();
    const bool sound = c.SoundMeshes.contains(mesh_entity);
    const auto &displays = c.Displays;
    const bool overlays = displays.Overlays;
    if (has_primary && mesh_record) {
        d.PrimaryEditInstanceIndex = r.get<const RenderInstance>(primary->second).BufferIndex;
        d.Selection = meshes.GetEditSelectionStorage(mb.StoreId);
    } else if (sound && mesh_record) {
        d.Selection = meshes.GetEditSelectionStorage(mb.StoreId);
        d.ActiveVertex = ActiveMeshVertex(r, mesh_entity);
    }

    const bool armature = r.all_of<ArmatureObject>(mesh_entity), joint = r.all_of<BoneJoint>(mesh_entity);
    const bool material_face_less = mesh_record && faces == 0u && mb.PrimitiveMaterials.Count > 0u;
    const bool shaded_face_less = material_face_less && displays.AllMaterialShaded;
    const bool selected = std::ranges::binary_search(c.SelectedMeshes, mesh_entity);
    uint32_t flags = 0u;
    uint8_t vertex_overlays = 0u;
    const auto set = [&](MeshletInstanceFlag flag) { flags |= uint32_t(flag); };
    const auto draw = [&](VertexOverlay overlay) { vertex_overlays |= uint8_t(1u << uint32_t(overlay)); };
    if (IsSilhouetteEligible(r, mesh_entity)) set(MeshletInstanceFlag::SilhouetteEligible);
    SlotOffset parents;
    uint32_t cage = 0u;
    if (auto it = c.Previews.find(mesh_entity); it != c.Previews.end()) {
        set(MeshletInstanceFlag::SurfacePreview);
        set(MeshletInstanceFlag::LodPinFinest);
        if (auto *placed = r.try_get<const PlacedEntities>(it->second)) {
            const auto &block = r.BlockAt(placed->First);
            const auto pick = r.BlockEntity(block, 0, 0);
            const auto *instance = r.try_get<const RenderInstance>(pick);
            if (instance) {
                set(MeshletInstanceFlag::ElementSelection);
                d.PrimaryEditInstanceIndex = instance->BufferIndex;
                const auto faces = meshes.AttributeRef(meshes.FindAttribute(mb.StoreId, CageFaceName));
                parents = {faces.ValuesSlot, faces.Offset};
                cage = RecordOf(r, r.get<const ObjectGeometry>(it->second).Entity).StoreId;
            }
        }
    }
    // Trace shadows against the same tessellation that supplied the visible positions.
    if (graph::TerminalSurface(r, mesh_entity) != state::Null) set(MeshletInstanceFlag::Surface);
    if (c.Primaries.contains(mesh_entity) || c.Meshes.HasDirtyPositions(mb)) set(MeshletInstanceFlag::LodPinFinest);
    // A click can query another element domain before its mode action applies.
    if (has_primary && meshlets && mesh_record) set(MeshletInstanceFlag::ElementSelection);
    if (overlays && c.Mode == InteractionMode::Edit && has_primary && mesh_record && meshlets) {
        set(MeshletInstanceFlag::EditOverlay);
        draw(VertexOverlay::EditPoints);
    }
    if (meshlets && mb.PointData.Count && displays.Wireframe) set(MeshletInstanceFlag::Wire);
    if (meshlets && !armature && !joint && !r.all_of<ObjectExtrasTag>(mesh_entity) && mesh_record && edges > 0u &&
        (faces == 0u || displays.Wireframe) && !shaded_face_less) {
        set(MeshletInstanceFlag::Wire);
        if (faces == 0u) set(MeshletInstanceFlag::SolidWire);
        if (faces == 0u && !material_face_less) set(MeshletInstanceFlag::MaterialWire);
    }
    const auto *selection_edit = r.try_get<const graph::SelectionEditing>(state::Document);
    const auto *placements = r.try_get<const graph::GraphPlacements>(mesh_entity);
    if (armature || joint || (selection_edit && selection_edit->Mesh == mesh_entity) || (placements && placements->SurfacePreview)) set(MeshletInstanceFlag::OverlayOnly);
    if (displays.Bones) {
        if (armature) {
            set(MeshletInstanceFlag::Bone);
            if (c.OutlinesArmatureBones(mesh_entity)) set(MeshletInstanceFlag::BoneWire);
        } else if (joint) {
            set(MeshletInstanceFlag::BoneJoint);
            if (c.OutlinesArmatureBones(r.get<const BoneJoint>(mesh_entity).ArmatureObjectEntity)) set(MeshletInstanceFlag::BoneJointWire);
        }
    }
    if (displays.FaceNormals && selected && faces > 0u) set(MeshletInstanceFlag::FaceNormal);
    if (displays.VertexNormals && selected && edges > 0u) {
        set(MeshletInstanceFlag::VertexNormal);
        draw(VertexOverlay::Normals);
    }
    if (overlays && c.Mode == InteractionMode::Excite && sound) {
        if (edges > 0u) set(MeshletInstanceFlag::EdgeOverlay);
        if (meshlets) draw(VertexOverlay::SoundPoints);
    }
    if (mesh_record && !mb.PointData.Count && faces == 0u && edges == 0u && !has_primary && !shaded_face_less) draw(VertexOverlay::Points);
    if (r.all_of<MeshDisplacement>(mesh_entity)) flags |= uint32_t(MeshletInstanceFlag::Displaced);
    if (meshes.HasSplats(mb.StoreId)) set(MeshletInstanceFlag::Splats);
    d.Flags = flags;
    return {d, vertex_overlays, parents, cage};
}

void RefreshMeshDisplay(state::Registry &r, const DisplayContext &c, state::Entity mesh_entity, const MeshStore::Record &mb) {
    const auto [display, overlays, parents, cage] = ComputeMeshDisplay(c, mesh_entity, mb);
    if (overlays) r.emplace_or_replace<MeshVertexOverlays>(mesh_entity, overlays);
    else r.remove<MeshVertexOverlays>(mesh_entity);
    if (mb.RenderTopologies == 0u) return;
    auto &records = r.Resources.get<MeshStore>().Render().MeshRecords;
    const auto &old = records.Get({mb.StoreId, 1u})[0];
    const bool changed = std::memcmp(&old.Display, &display, sizeof(MeshDisplay)) != 0 ||
        std::memcmp(&old.CageFaces, &parents, sizeof(SlotOffset)) || old.CageMesh != cage;
    if (changed) {
        auto &record = records.GetMutable({mb.StoreId, 1u})[0];
        // Authored skin and morph normals describe the undisplaced pose.
        const bool displaced = display.Flags & uint32_t(MeshletInstanceFlag::Displaced);
        record.MorphShadingAuthored = !displaced && mb.MorphShadingAuthored;
        record.SkinShadingAuthored = !displaced && (mb.HasAuthoredNormals || c.Meshes.HasCustomNormals(mb.StoreId));
        record.Display = display;
        record.CageFaces = parents;
        record.CageMesh = cage;
    }
    const auto &tallies = c.Buffers.FlagTallies;
    const bool sharp = (display.Flags & uint32_t(MeshletInstanceFlag::EditOverlay)) != 0u && c.Meshes.HasSharpEdges(mb.StoreId);
    if (changed || sharp != (mb.StoreId < tallies.size() && tallies[mb.StoreId].SharpEdges)) RetallyMesh(r, mesh_entity);
}

void ResizeRange(auto &arena, Range &range, uint32_t count) {
    if (range.Count == count) return;
    arena.Release(range);
    range = arena.Allocate(count);
}

// Include only the material slots and placement values read by displacement.
// Equal inputs on repeated placements share one pose and one acceleration structure.
void DisplacementKey(const state::Registry &r, const MeshStore &meshes, uint32_t mesh, const GpuBuffers &buffers, uint32_t slot, uint32_t override_offset, std::vector<uint32_t> &key) {
    const auto &patterns = r.Resources.get<const MaterialPatterns>();
    const auto programs = DisplacementRecords(patterns);
    const auto materials = GetMaterials(r);
    ForEachTriangleMaterial(meshes, buffers, meshes.Get(mesh), override_offset, [&](uint32_t i) {
        const auto *pattern = i < programs.size() && programs[i].Program.Index != InvalidOffset && materials[i].DisplacementScale != 0.f ? &programs[i] : nullptr;
        key.push_back(pattern ? i : InvalidOffset);
        if (!pattern) {
            const auto offset = i < materials.size() ? vec3{materials[i].DisplacementUV, materials[i].Displacement} * materials[i].DisplacementScale : vec3{};
            key.append_range(std::bit_cast<std::array<uint32_t, 3>>(offset));
            return;
        }
        if (pattern->Program.Needs & OpNeedsWorld) {
            const auto &world = buffers.Instances.TransformBuffer.GetSpan<Affine>()[slot];
            key.append_range(std::bit_cast<std::array<uint32_t, sizeof(Affine) / sizeof(uint32_t)>>(world));
        }
        const auto columns = PatternColumns(patterns, *pattern);
        if (columns.empty()) return;
        auto binding = PatternBinding{InvalidOffset, 0u};
        if (pattern->BindingOffset != InvalidOffset) binding = reinterpret_cast<const PatternBinding *>(patterns.Records->GetSpan<uint32_t>().data() + pattern->BindingOffset)[slot];
        const auto width = uint32_t(patterns.Columns.size());
        const auto row = patterns.Rows->GetSpan<OpAttributeRef>({(binding.Row != InvalidOffset ? binding.Row : mesh) * width, width});
        for (const auto column : columns) {
            const auto &a = row[column];
            key.push_back(uint32_t(a.Element));
            if (a.Element != OpElement::Placement && a.Element != OpElement::Constant) continue;
            const auto at = a.Values.Offset + (a.Element == OpElement::Placement ? binding.Point : 0u);
            const auto &arenas = meshes.Arenas().Named;
            for (const auto type : AttributeTypes) {
                if (WithAttributeScalar(type, [&]<typename T>() {
                        const auto &values = ValuesOf<T>(arenas);
                        if (values.Buffer.Slot != a.Values.ValuesSlot) return false;
                        const NamedAttributeView<T> view{values.Buffer.template GetSpan<AttributeBlock<T>>()};
                        key.append_range(Words(view[at]));
                        return true;
                    })) break;
            }
        }
    });
}

// A surface preview is an identity placement of the cage. It inherits the pose of
// the object drawing the polygon result, including any enclosing instance overrides.
state::Entity PoseOwner(const state::Registry &r, state::Entity object) {
    const auto at = PlacedAtOf(r, object);
    if (!at) return object;
    const auto &node = at->Placed->Nodes[at->Node];
    if (node.At == InvalidOffset) return object;
    const auto *placement = PlacementsOf(r, node.Source);
    if (!placement || !placement->SurfacePreview) return object;
    if (node.At == OwnPlacement) return at->Owner;
    return r.BlockEntity(r.BlockAt(at->Placed->First), node.Parent, at->Placement);
}

template<typename Dirty> void ForEachDirtyMesh(const state::Registry &r, auto &&update) {
    for (const auto mesh : r.view<const Dirty>()) update(mesh);
    // Each cage owns a shaded preview that shares its pose and primary edit object.
    for (const auto &[_, placement] : r.view<const Dirty, const graph::GraphPlacements>().each()) {
        if (placement.SurfacePreview && !r.all_of<Dirty>(placement.MeshEntity)) update(placement.MeshEntity);
    }
}

void LayOutMesh(state::Registry &r, bool edit_mode, state::Entity mesh_entity) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &render = meshes.Render();
    const auto *models = r.try_get<const ModelsBuffer>(mesh_entity);
    const auto *record = models && DrawsMesh(r, mesh_entity) ? TryRecordOf(r, mesh_entity) : nullptr;
    const auto *old_pose = r.try_get<const PosedLayout>(mesh_entity);
    const auto reset_records = [&] {
        if (!old_pose || !models) return;
        for (auto &instance_record : buffers.Instances.RecordBuffer.GetMutableSpan<InstanceRecord>({models->InstanceRange.Offset, models->InstanceCount})) {
            instance_record = {.Mesh = instance_record.Mesh, .ObjectId = instance_record.ObjectId, .MaterialOffset = instance_record.MaterialOffset, .MaterialLodPinned = instance_record.MaterialLodPinned, .ExcitedVertex = instance_record.ExcitedVertex};
        }
    };
    const bool volume = record && IsFog(*record);
    if (volume) LayOutVolume(r, mesh_entity, *models);
    if (!record || volume) {
        reset_records();
        r.remove<BoundsRun, PosedLayout>(mesh_entity);
        return;
    }
    const auto store_id = record->StoreId;
    const bool new_run = !r.all_of<BoundsRun>(mesh_entity);
    auto run = new_run ? BoundsRun{} : r.get<const BoundsRun>(mesh_entity);
    run.MeshletJobs = 0u;
    std::vector<uint32_t> words;
    std::optional<NormalDeriveEntry> derive_entry;
    PosedLayout pose;
    std::span<InstanceRecord> records;
    std::vector<uint32_t> indices, first, sizes; // The pose of each instance, then the first instance and size of each pose.
    const auto &target = r.get<const ShapeTarget>(state::Document);
    const bool sculpt = edit_mode && target.Mesh == mesh_entity && FindLayer(record->Shapes, target.Id);
    const auto *displaced = r.try_get<const MeshDisplacement>(mesh_entity);
    bool morphed = false;
    if (models->InstanceCount && (displaced || sculpt || (!edit_mode && (record->SkinGroups || record->MorphTargetCount)))) {
        const Range slots{models->InstanceRange.Offset, models->InstanceCount};
        const auto owners = std::span{buffers.Instances.Owners}.subspan(slots.Offset, slots.Count);
        records = buffers.Instances.RecordBuffer.GetMutableSpan<InstanceRecord>(slots);
        std::unordered_map<uint64_t, uint32_t> poses;
        std::map<std::vector<uint32_t>, uint32_t> displaced_poses;
        std::vector<uint32_t> key;
        indices.reserve(slots.Count);
        for (uint32_t i = 0; i < slots.Count; ++i) {
            auto &instance = records[i];
            auto &arm = instance.ArmatureDeformOffset, &weights = instance.MorphWeightsOffset;
            arm = weights = InvalidOffset;
            const auto owner = PoseOwner(r, owners[i]);
            const auto *modifier = !edit_mode && record->SkinGroups ? r.try_get<const ArmatureModifier>(owner) : nullptr;
            if (const auto *state = modifier ? r.try_get<const ArmaturePoseState>(modifier->ArmatureObjectEntity) : nullptr) {
                if (const auto range = state->Palette(*modifier); range.Count) {
                    arm = range.Offset | (modifier->DualQuaternion ? DualQuaternionBit : 0u);
                }
            }
            if (sculpt) weights = 0;
            else if (record->MorphTargetCount) {
                if (const auto *binding = r.try_get<const MorphWeightRange>(owner)) weights = ShapeListOffset(binding->Weights.Offset);
            }
            morphed |= weights != InvalidOffset;
            const auto next = uint32_t(first.size());
            uint32_t group;
            if (displaced && displaced->PerInstance) {
                key.assign({arm, weights});
                DisplacementKey(r, meshes, instance.Mesh, buffers, slots.Offset + i, instance.MaterialOffset, key);
                group = displaced_poses.try_emplace(key, next).first->second;
            } else group = poses.try_emplace((uint64_t(arm) << 32) | weights, next).first->second;
            if (group == next) {
                if (arm != InvalidOffset) pose.Armatures.push_back(modifier->ArmatureObjectEntity);
                first.push_back(i);
                sizes.push_back(0);
            }
            indices.push_back(group);
            ++sizes[group];
        }
        SortUnique(pose.Armatures);
    }
    const bool posed = record->Vertices.Count && (displaced || morphed || !pose.Armatures.empty());
    const uint32_t count = posed ? uint32_t(first.size()) : 1u;
    const bool authored_morph = posed && !displaced && morphed && record->MorphShadingAuthored;
    PoseBlockCounts blocks{};
    uint32_t normal_blocks = 0u, vertex_boxes = 0u, bounds_blocks = 0u;
    if (posed) {
        blocks = PoseBlocksOf(*record);
        vertex_boxes = TileCount(blocks.Vertices, RenderBlockSize);
        if (authored_morph) normal_blocks = blocks.Vertices;
        else if ((derive_entry = MakeDeriveEntryInputs(meshes, store_id))) normal_blocks = blocks.Normals();
        // Pin poses to original geometry and bound runs of blocks that hold it.
        std::vector<Range> cluster_runs;
        render.Meshlets.ForEach(record->MeshletData, [&](ElementHandle meshlet, uint32_t address) {
            const bool covered = !cluster_runs.empty() && meshlet.Value < cluster_runs.back().Offset + cluster_runs.back().Count;
            if (!covered && render.Meshlets.Get({address, 1u})[0].RefinedGroup == InvalidOffset) AppendRange(cluster_runs, {meshlet.Value / RenderBlockSize * RenderBlockSize, RenderBlockSize});
        });
        for (const auto run : cluster_runs) words.insert(words.end(), {run.Offset, run.Count});
        run.MeshletJobs = uint32_t(cluster_runs.size());
        bounds_blocks = vertex_boxes + (cluster_runs.empty() ? 0u : (cluster_runs.back().Offset + cluster_runs.back().Count) / RenderBlockSize);
    }
    ResizeRange(buffers.PosedPositions, run.Positions, count * blocks.Vertices);
    ResizeRange(buffers.PosedNormals, run.Normals, count * normal_blocks);
    ResizeRange(buffers.PosedBounds, run.Bounds, count * bounds_blocks);
    ResizeRange(buffers.BoundsReduceEntries, run.Entries, count);
    ResizeRange(buffers.NormalDeriveEntries, run.DeriveEntries, derive_entry ? count : 0u);
    const bool scatter = posed && count > 1 && count < indices.size() && !std::ranges::is_sorted(indices);
    const uint32_t start = uint32_t(words.size());
    std::vector<uint32_t> offsets;
    if (scatter) {
        offsets.resize(count);
        std::exclusive_scan(sizes.begin(), sizes.end(), offsets.begin(), start);
        auto next = offsets;
        words.resize(start + indices.size());
        for (uint32_t i = 0; i < indices.size(); ++i) words[next[indices[i]]++] = models->InstanceRange.Offset + i;
    }
    ResizeRange(buffers.PreludeTiles, run.Tiles, uint32_t(words.size()));
    std::ranges::copy(words, buffers.PreludeTiles.GetMutable(run.Tiles).begin());
    auto entry = MeshBoundsEntry(meshes, store_id, *models);

    const auto first_block = [count](Range range, uint32_t i) { return range.Offset + range.Count / count * i; };
    const auto first_value = [&](Range range, uint32_t i) { return range.Count ? first_block(range, i) * MeshElementBlockSize : InvalidOffset; };
    const auto entries = buffers.BoundsReduceEntries.GetMutable(run.Entries);
    const auto derive_entries = derive_entry ? buffers.NormalDeriveEntries.GetMutable(run.DeriveEntries) : std::span<NormalDeriveEntry>{};

    for (uint32_t i = 0u; i < count; ++i) {
        auto &instance_entry = entries[i] = entry;
        if (posed) {
            instance_entry.FirstBounds = first_block(run.Bounds, i) * RenderBlockSize;
            instance_entry.VertexBlockCount = blocks.Vertices;
            instance_entry.FirstInstance += first[i];
            instance_entry.InstanceCount = sizes[i];
            if (scatter) instance_entry.Instances = {buffers.PreludeTiles.Buffer.Slot, run.Tiles.Offset + offsets[i]};
        }
        if (derive_entry) {
            derive_entries[i] = *derive_entry;
            derive_entries[i].FirstPosition = first_value(run.Positions, i);
            PlaceNormals(derive_entries[i], blocks, first_block(run.Normals, i));
        }
    }
    if (posed) {
        for (auto [instance, i] : std::views::zip(records, indices)) {
            instance.FirstPosition = first_value(run.Positions, i);
            instance.FirstNormal = derive_entry ? first_value(run.Normals, i) : InvalidOffset;
            instance.FirstMorphNormal = authored_morph ? first_value(run.Normals, i) : InvalidOffset;
            instance.FirstBounds = (first_block(run.Bounds, i) + vertex_boxes) * RenderBlockSize;
        }
    } else reset_records();
    r.emplace_or_replace<BoundsRun>(mesh_entity, run);
    if (new_run || old_pose || posed) r.emplace_or_replace<MeshDisplayDirty>(mesh_entity);
    if (posed) r.emplace_or_replace<PosedLayout>(mesh_entity, std::move(pose));
    else if (old_pose) r.remove<PosedLayout>(mesh_entity);
    r.emplace_or_replace<MeshBoundsDirty>(mesh_entity);
}

constexpr MeshletInstanceFlag WireFlagOf(const ViewportDisplay &settings) {
    return settings.ViewportShading == ViewportShadingMode::Wireframe ? MeshletInstanceFlag::Wire :
        WorkbenchShading(settings.ViewportShading)                    ? MeshletInstanceFlag::SolidWire :
                                                                        MeshletInstanceFlag::MaterialWire;
}

constexpr uint32_t LodPinFlagsOf(const ViewportDisplay &settings) {
    auto flags = uint32_t(MeshletInstanceFlag::LodPinFinest) | uint32_t(WireFlagOf(settings));
    if (settings.Shadows.Enabled && !WorkbenchShading(settings.ViewportShading)) flags |= uint32_t(MeshletInstanceFlag::Surface);
    if (settings.ShowOverlays) {
        flags |= uint32_t(MeshletInstanceFlag::EdgeOverlay);
        if (settings.Selection.FaceNormals) flags |= uint32_t(MeshletInstanceFlag::FaceNormal);
        if (settings.Selection.VertexNormals) flags |= uint32_t(MeshletInstanceFlag::VertexNormal);
    }
    return flags;
}

// Consecutive texture arguments in the ray kernels' Metal signatures.
void BindTextures(mtl::Command &command, uint32_t first, std::initializer_list<MTL::Texture *> textures) {
    for (const auto *texture : textures) command.SetTexture(texture, first++);
}

void RecordFastGi(mtl::PassChain &chain, const MainPipeline &main, const RenderTargets::RayTracingResourcesT &rt, const RenderTargets::ScreenT &screen, const RenderTargets::RayTracingResourcesT::HistoryT &previous, const RenderTargets::RayTracingResourcesT::HistoryT &next, const FastGiPushConstants &pc) {
    const auto &gi = *rt.FastGI;
    // Each Fast GI kernel uses consecutive texture slots beginning at zero.
    const auto dispatch = [](mtl::ComputeEncoder encoder, const mtl::ComputePipeline &pipeline, mtl::Extent2D extent, std::initializer_list<MTL::Texture *> textures) {
        pipeline.Bind(encoder);
        BindTextures(*encoder.Cmd, 0, textures);
        encoder->dispatchThreads({extent.Width, extent.Height, 1}, ThreadgroupSize::Tile8);
    };
    const auto depth = chain.BeginCompute("FastGiDepth", MTL::StageDispatch | MTL::StageFragment);
    dispatch(depth, main.FastGiDepth, gi.Depth.Extent, {*screen.VisibilityDepth, *gi.DepthMips[0]});
    for (uint32_t mip = 1; mip < gi.Depth.MipLevels; ++mip) {
        mtl::ComputeBarrier(depth);
        dispatch(depth, main.FastGiDepthReduce, gi.DepthMips[mip].Extent, {*gi.DepthMips[mip - 1], *gi.DepthMips[mip]});
    }

    const auto setup = chain.BeginCompute("FastGiSetup", MTL::StageDispatch);
    setup.Cmd->SetBytes(pc, 1);
    dispatch(setup, main.FastGiSetup, gi.Radiance.Extent, {
                                                              *rt.Guide,
                                                              *screen.SceneColorImage,
                                                              *next.Geometry,
                                                              *rt.Feedback,
                                                              *previous.Geometry,
                                                              *previous.Normal,
                                                              *previous.MaterialValidity,
                                                              *rt.TransmissionWeight,
                                                              *rt.ReflectionWeight,
                                                              *gi.RadianceMips[0],
                                                              *gi.NormalMips[0],
                                                              *rt.ClosureNormal,
                                                              *(rt.CoatWeight ? rt.CoatWeight : rt.ReflectionWeight),
                                                          });
    for (uint32_t mip = 1; mip < gi.Radiance.MipLevels; ++mip) {
        mtl::ComputeBarrier(setup);
        dispatch(setup, main.FastGiReduce, gi.RadianceMips[mip].Extent, {*gi.RadianceMips[mip - 1], *gi.NormalMips[mip - 1], *gi.RadianceMips[mip], *gi.NormalMips[mip]});
    }

    dispatch(chain.BeginCompute("FastGiScan", MTL::StageDispatch), main.FastGiScan, gi.SH.Extent, {*gi.Depth, *gi.Radiance, *gi.Normal, *rt.Guide, *gi.SH});
    dispatch(chain.BeginCompute("FastGiDenoise", MTL::StageDispatch), main.FastGiDenoise, gi.FilteredSH.Extent, {*gi.SH, *gi.FilteredSH, *gi.NormalMips[0], *gi.DepthMips[0]});
    dispatch(chain.BeginCompute("FastGiResolve", MTL::StageDispatch), main.FastGiResolve, rt.Guide.Extent, {
                                                                                                               *gi.FilteredSH,
                                                                                                               *gi.NormalMips[0],
                                                                                                               *gi.DepthMips[0],
                                                                                                               *rt.Guide,
                                                                                                               *rt.TransmissionWeight,
                                                                                                               *rt.ReflectionWeight,
                                                                                                               *rt.ClosureNormal,
                                                                                                               *screen.SceneColorImage,
                                                                                                               *(rt.CoatWeight ? rt.CoatWeight : rt.ReflectionWeight),
                                                                                                           });
}

// Hash lighting separately and exclude camera and sample from shading inputs.
// Include settings, materials, theme, workspace lights, instance states and links, textures, anisotropy and primitive assignments.
std::pair<store::Hash128, store::Hash128> ShadingHashes(const state::Registry &r, const Viewport &viewport, const SceneBuffers &shown, const GpuBuffers &buffers, const MeshStore &meshes, const SceneViewUBO &view, std::span<const PBRMaterial> materials, std::span<const std::byte> settings) {
    auto signature_view = view;
    signature_view.ViewProj = mat4{1};
    signature_view.ViewRotation = mat3{1};
    signature_view.CameraPosition = {};
    signature_view.CameraNear = signature_view.CameraFar = signature_view.ScreenPixelScale = signature_view.TargetDepth = signature_view.EarlyDepthOffset = 0.f;
    signature_view.CameraSlope = {};
    signature_view.ClipPlaneOffset = 0;
    signature_view.Volumes = {.Count = view.Volumes.Count};
    signature_view.VolumeShutter = {};
    signature_view.RayFrame = 0;
    signature_view.EditingPositions = 0;
    // Exclude transient pattern offsets, queue and list capacities and buffer addresses because resizing preserves shading inputs.
    signature_view.PatternCapacity = signature_view.PatternBase = signature_view.PatternWordSlot = signature_view.PatternFragmentWords = signature_view.FragmentListSlot = signature_view.FragmentEntries = signature_view.FragmentCapacity = 0u;
    store::Hash128 hash{};
    const auto append = [&](const auto &value) {
        const auto h = store::HashBytes(BytesOf(value));
        hash = {store::Mix64(hash.A ^ h.A), store::Mix64(hash.B ^ h.B)};
    };
    append(signature_view);
    append(settings);
    append(materials);
    if (view.SampleLighting && !view.RayInstanceCount) append(buffers.Instances.TransformBuffer.GetSpan<Affine>());
    append(buffers.ViewportThemeUBO.GetSpan<std::byte>());
    append(viewport.WorkspaceLightsUBO.GetSpan<std::byte>());
    append(shown.States.GetSpan<std::byte>());
    append(buffers.LightGroups.GetSpan<std::byte>());
    for (const auto &texture : r.Resources.get<const TextureStore>().Textures) {
        append(std::array{uint64_t(texture.Slot), texture.Texture ? (*texture.Texture)->gpuResourceID()._impl : 0u, texture.View ? (*texture.View)->gpuResourceID()._impl : 0u});
    }
    append(r.Resources.get<const ActiveSamplerAnisotropy>().Value);
    append(meshes.Arenas().PrimitiveMaterials.Buffer.GetSpan<std::byte>());
    append(buffers.InstanceMaterialHash);
    const auto &patterns = r.Resources.get<const MaterialPatterns>();
    append(patterns.Hash);
    if (const auto &textures = r.Resources.get<const TextureStore>(); textures.Frames) append(textures.FrameRevision);
    const auto &values = ShadingRegistry(r).Resources.get<const GpuBuffers>().OpValues;
    for (const auto range : patterns.Values) append(values.Get(range));
    const auto shading_hash = std::exchange(hash, {});
    if (view.MeshLightCount) {
        append(r.Epoch);
        append(buffers.RayLayoutRevision);
        append(PositionRevision(*buffers.RayGeometry));
        append(view.MeshLightCount);
        append(view.LightOffset);
    }
    append(buffers.LightSources.GetSpan<std::byte>());
    const auto transforms = buffers.Instances.TransformBuffer.GetSpan<Affine>();
    const auto lights = buffers.LightBindings.GetSpan<LightBinding>(shown.Lights);
    append(lights);
    for (const auto &light : lights) append(transforms[light.Transform]);
    return {shading_hash, hash};
}

// Keep light bindings in slot order for surface hits. Partition only the placement leaves,
// splitting on the largest translation extent at a boundary between complete subtrees.
void OrderMeshLights(std::span<uint32_t> order, std::span<const LightBinding> lights, std::span<const Affine> transforms) {
    if (order.size() <= 4) return;
    const auto position = [&](uint32_t i) { return transforms[lights[i].Transform].P; };
    auto lo = position(order.front()), hi = lo;
    for (auto i : order) {
        lo = Min(lo, position(i));
        hi = Max(hi, position(i));
    }
    const auto d = hi - lo;
    const int axis = d.x >= d.y && d.x >= d.z ? 0 : d.y >= d.z ? 1 :
                                                                 2;
    if (!(d[axis] > 0)) return;
    const auto split = std::bit_floor(order.size() - 1);
    std::ranges::nth_element(order, order.begin() + split, {}, [&](uint32_t i) { return position(i)[axis]; });
    OrderMeshLights(order.first(split), lights, transforms);
    OrderMeshLights(order.subspan(split), lights, transforms);
}

// Invert only complete, sparse, include-only groups. Empty rows then prove exclusion.
// Store indices in spatial order so a short row uses the same weights as a tree node.
using MeshLightLink = std::array<uint32_t, 2>;
std::optional<std::vector<MeshLightLink>> MeshLightLinks(std::span<const uint32_t> order, std::span<const LightBinding> lights, std::span<const uint32_t> groups) {
    std::vector<MeshLightLink> edges;
    for (uint32_t i = 0; i < order.size(); ++i) {
        const uint32_t group = lights[order[i]].Receivers;
        if (group == InvalidOffset) continue;
        if (!group || !groups[group] || (groups[group] & 1u)) return {};
        const auto bounds = groups.subspan(group + 1u, groups[group] >> 1u);
        for (size_t j = 0; j < bounds.size(); j += 2) {
            if (edges.size() + (bounds[j + 1] - bounds[j]) > 4 * order.size()) return {};
            for (auto slot = bounds[j]; slot < bounds[j + 1]; ++slot) edges.push_back({slot, i});
        }
    }
    std::ranges::sort(edges);
    return edges;
}

void PrepareMeshLights(state::Registry &r, Viewport &viewport, mtl::PassChain &chain, SceneViewUBO &ray_view, uint32_t ubo_offset, uint32_t canonical_view_index, const mtl::ComputePipeline &leaves, std::optional<store::Hash128> inputs) {
    auto &targets = viewport.Targets;
    auto &trees = targets.MeshLightTrees;
    if (trees.size() <= canonical_view_index) trees.resize(canonical_view_index + 1u);
    auto &storage = trees[canonical_view_index];
    if (storage && inputs && targets.MeshLightInputs == inputs) {
        ray_view.MeshLightSlot = storage->Slot;
        return;
    }
    targets.MeshLightInputs = inputs;
    const auto &slots = r.Resources.get<const mtl::BindlessSet>();
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &main = GetPipelines(r).Main;
    const uint32_t count = ray_view.MeshLightCount;
    const auto *pose = buffers.RenderPoseFor(ray_view);
    const auto lights = (pose ? *pose->Lights : buffers.LightBindings).GetSpan<LightBinding>({ray_view.LightOffset, count});
    const auto instances = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>();
    const auto &triangles = meshes.Arenas().Triangles;
    const auto sources = (pose ? *pose->Sources : buffers.LightSources).GetSpan<LightSource>();
    const auto materials = MaterialsFor(r, ray_view);
    const auto patterns = PatternRecords(r.Resources.get<const MaterialPatterns>());
    std::vector<MeshLightTree> headers(count);
    std::vector<std::vector<MeshLightBuild>> levels;
    uint64_t size = count + 1;
    const auto allocate = [&](uint64_t blocks) {
        const auto first = uint32_t(size);
        size += blocks;
        if (size > InvalidOffset) throw std::length_error("Mesh light sampling exceeds its address space");
        return first;
    };
    // Build all geometry trees side by side, then the placement tree. Only successive levels need a barrier.
    const auto build_tree = [&](uint32_t n, uint32_t binding = InvalidOffset) {
        const bool world = binding == InvalidOffset;
        size_t level = world ? levels.size() : 0;
        auto children = allocate((n + 3ull) / 4); // Patch weights or placement indices.
        auto nodes = world ? n : (n - 1) / 4 + 1;
        for (;;) {
            if (level == levels.size()) levels.emplace_back();
            const auto first = allocate(2ull * nodes);
            levels[level++].push_back({first, n, children, triangles.Live.Buffer.Slot, binding});
            if (nodes == 1) return first;
            children = first;
            n = nodes;
            nodes = (n - 1) / 4 + 1;
        }
    };

    // Share the posed triangle tree and its estimate across placements. Material overrides
    // still evaluate at the sampled endpoint. Only small textured meshes need finer patches.
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> roots;
    for (uint32_t i = 0; i < count; ++i) {
        const auto &instance = instances[lights[i].Transform];
        if (instance.Mesh == InvalidOffset) continue;
        auto &tree = headers[i];
        const auto &samples = viewport.Surfaces;
        const auto draw_id = samples ? samples->DrawId(lights[i].Transform, instance.Mesh) : instance.Mesh;
        const auto [it, added] = roots.try_emplace({draw_id, instance.FirstPosition}, i);
        if (!added) {
            tree = headers[it->second];
            continue;
        }
        const auto *record = meshes.TryGet(instance.Mesh);
        if (!record || !record->TriangleData.Count) continue;
        const auto *draw = samples && samples->Records.Slot() == ray_view.SurfaceMeshes ? samples->Sampled(draw_id) : nullptr;
        tree.Count = draw ? draw->Triangles.Count : triangles.LiveBound(record->TriangleData);
        if (!tree.Count) continue;
        if (tree.Count <= 1024 && MaterialSync(sources[lights[i].Source].Pole) == MaterialSync::TintByMaterialGlow) {
            bool textured = false;
            ForEachTriangleMaterial(meshes, buffers, *record, instance.MaterialOffset, [&](uint32_t m) {
                textured |= (m < materials.size() && materials[m].EmissiveTexture.Slot != InvalidSlot) || (m < patterns.size() && patterns[m].Glow.Index != InvalidOffset);
            });
            while (textured && tree.Count <= 1024 && tree.Subdivision < 5) {
                tree.Count *= 4;
                ++tree.Subdivision;
            }
        }
        tree.Root = build_tree(tree.Count, i);
    }

    std::vector<uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0u);
    OrderMeshLights(order, lights, (pose ? *pose->Transforms : buffers.Instances.TransformBuffer).GetSpan<Affine>());
    const auto place = levels.size();
    const auto root = build_tree(count);
    MeshLightWorld world{root, levels[place].front().Children, 0, 0};
    const auto edges = MeshLightLinks(order, lights, (pose ? *pose->Links : buffers.LightGroups).GetSpan<uint32_t>());
    if (edges) {
        world.Links = allocate((edges->size() + 1) / 2);
        world.LinkCount = uint32_t(edges->size());
    }
    const uint64_t bytes = size * sizeof(MeshLightTree);
    if (!storage) storage = std::make_unique<mtl::Buffer>(buffers.Ctx, bytes);
    storage->SetUsedSize(bytes);
    ray_view.MeshLightSlot = storage->Slot;
    storage->GetMutableSpan<MeshLightWorld>()[0] = world;
    std::ranges::copy(headers, storage->GetMutableSpan<MeshLightTree>().begin() + 1);
    std::ranges::copy(order, storage->GetMutableSpan<uint32_t>().begin() + world.Order * 4u);
    if (edges) std::ranges::copy(*edges, storage->GetMutableSpan<MeshLightLink>().begin() + world.Links * 2u);
    const auto build = chain.BeginCompute("MeshLightPrepare", MTL::StageAll);
    encode::BindScene(build, slots, buffers, viewport, ubo_offset);
    for (size_t i = 0; i < levels.size(); ++i) {
        if (i) mtl::ComputeBarrier(build);
        (i == place ? main.MeshLightPlace : i == 0 ? leaves :
                                                     main.MeshLightReduce)
            .Bind(build);
        for (const auto &job : levels[i]) {
            encode::SetPushConstants(build, job);
            if (i == place) build->dispatchThreadgroups({count, 1, 1}, {32, 1, 1});
            else build->dispatchThreads({(job.Count - 1u) / 4u + 1u, 1, 1}, {64, 1, 1});
        }
    }
    profile::RecordCounter("MeshLightTreeBytes", bytes);
}

void EncodeRenderVars(state::Registry &r, state::Entity e, mtl::PassChain &chain, const OutputLayout &layout, bool preview, uint32_t first, uint32_t rows, uint32_t ubo_offset = 0) {
    auto &viewport = r.edit<Viewport>(e);
    const auto &screen = *viewport.Targets.Screen;
    const auto width = screen.SceneColorImage.Extent.Width;
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &slots = r.Resources.get<const mtl::BindlessSet>();
    auto &main = GetPipelines(r).Main;
    const auto &choice = r.get<const ViewCameraState>(e).Output;
    const auto &patterns = r.Resources.get<const MaterialPatterns>();
    const auto &view = *reinterpret_cast<const SceneViewUBO *>(viewport.SceneViewUBO.Contents().data() + ubo_offset);
    const auto mask = layout.Mask;
    const bool motion = (mask & OutputBit(OutputChannel::Motion)) && viewport.Motion;
    const bool attributes = mask & (MaterialPlanes | OutputBit(OutputChannel::Primvar) | OutputBit(OutputChannel::Uv) | OutputBit(OutputChannel::Uv1));
    std::vector<RenderVarField> fields;
    fields.reserve(layout.Fields.size());
    for (const auto &[f, word] : layout.Fields) {
        uint32_t column = InvalidOffset;
        if (!f.Name.empty()) {
            const auto it = std::ranges::find(patterns.Columns, AttributeColumn{f.Name, f.Type});
            if (it != patterns.Columns.end()) column = uint32_t(it - patterns.Columns.begin());
        }
        fields.push_back({f.Source, f.Type, RenderVarPresets[size_t(f.Source)].Diagnostic, word, column});
    }
    auto &pixels = viewport.OutputPixels;
    const uint64_t bytes = layout.RowBytes(width) * rows;
    if (!pixels) pixels = std::make_unique<mtl::Buffer>(buffers.Ctx, bytes);
    pixels->SetUsedSize(bytes);
    pixels->CaptureWrite(0, bytes);
    const auto compute = chain.BeginCompute("RenderVars", MTL::StageAll);
    const auto features = viewport.Shading.Features;
    const auto *pipeline = &main.RenderVars;
    if ((mask & MaterialPlanes) && HasFeature(features, PbrFeature::MaterialOutput)) {
        pipeline = &*main.Compiler.Variant(features, chain.Cmd).MaterialOutput;
        if ((mask & LightingPlanes) && HasFeature(features, PbrFeature::Shadows) && viewport.Rays)
            viewport.Rays->Bind(chain.Cmd, viewport.OutputInstances);
    }
    encode::BindCompute(compute, *pipeline, slots, buffers, viewport, ubo_offset);
    encode::SetPushConstants(compute, RenderVarPushConstants{
                                          {encode::VisibilityDecodePc(buffers), motion ? Inverse(view.ViewProj) : mat4{}, motion && OutputMotionView(viewport).ViewProj != view.ViewProj, motion ? SurfaceMotionSlot(viewport) : InvalidSlot},
                                          pixels->Slot,
                                          layout.Words,
                                          uint32_t(fields.size()),
                                          first,
                                          layout.Color,
                                          bool(mask & SurfacePlanes),
                                          preview,
                                          attributes,
                                          patterns.HasBindings ? patterns.Records->Slot : InvalidSlot,
                                          patterns.BindingStart,
                                          layout.Display ? width * rows * layout.Words : InvalidOffset,
                                          bool(mask & LightingPlanes),
                                          choice.Near,
                                          choice.Far,
                                      });
    chain.Cmd.SetBytes(BytesOf(fields), 7);
    if (motion) chain.Cmd.SetBytes(OutputMotionView(viewport), 9);
    else chain.Cmd.SetBuffer(*viewport.SceneViewUBO, ubo_offset, 9);
    BindTextures(chain.Cmd, 0, {*screen.VisibilityImage, *screen.SceneColorImage, *screen.VisibilityDepth});
    compute->dispatchThreads({width, rows, 1}, ThreadgroupSize::Tile8);
}

mtl::ComputeDriver &PatternDriver(mtl::Gpu &gpu, mtl::FunctionRef function) {
    auto &libraries = gpu.get<mtl::LibraryCache>();
    function.BinaryLinking = true;
    return mtl::AddDriver(gpu.emplace<mtl::ProgramRegistry>(libraries.Ctx), [&libraries, function = std::move(function)](const NS::Array *functions) {
        return mtl::ComputePipeline{libraries, function, functions};
    });
}

void RecordPhase(state::Registry &r, state::Entity viewport_entity, mtl::PassChain &chain, const PreludeSource &prelude, RenderPhase phase, uint32_t ubo_offset, uint32_t sample_weight = 1u, uint32_t sequence = 0, uint32_t max_lights = 0, bool same_scene = false) {
    const profile::CpuScope scope{"RecordRenderCommandBuffer"};
    const bool draw_scene = phase != RenderPhase::BlurResolve;
    const bool draw_overlays = !IsBlurAccumulate(phase);

    const auto &slots = r.Resources.get<const mtl::BindlessSet>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &meshes = r.Resources.get<MeshStore>();
    const auto scene = SceneOf(r, viewport_entity);
    const auto &scene_buffers = ViewBuffers(r, viewport_entity);
    const auto instance_states = scene_buffers.States.GetSpan<uint8_t>();
    auto &pipelines = GetPipelines(r);
    const auto logical_extent = r.get<const ViewportPanel>(viewport_entity).Extent;
    auto &viewport = r.edit<Viewport>(viewport_entity);
    const auto &settings = viewport.FrameView.Display;
    const auto preview = viewport.FrameView.Output.Valid && !viewport.Writing ? PreviewField(r, viewport_entity) : OutputField{};
    const auto output_mask = viewport.Writing ? viewport.Writing->Mask : preview.Mask();
    if (!output_mask) viewport.OutputPixels.reset();
    auto &targets = viewport.Targets;
    const auto interaction_mode = r.get<const Interaction>(state::Document).Mode;
    const auto edit_mode = r.get<const EditMode>(state::Document).Value;
    const bool is_edit_mode = interaction_mode == InteractionMode::Edit;
    const bool is_excite_mode = interaction_mode == InteractionMode::Excite;
    const bool is_wireframe_mode = settings.ViewportShading == ViewportShadingMode::Wireframe;
    const bool show_rendered = !WorkbenchShading(settings.ViewportShading);
    const bool show_fill = !is_wireframe_mode;
    const bool xray = XRayActive(settings);
    const float overlay_behind = OverlayBehindOpacity(settings, interaction_mode);
    const bool overlays_through = overlay_behind > 0.f;
    const bool overlay_scene_depth = overlay_behind < 1.f;
    const bool show_overlays = viewport.Overlays && settings.ShowOverlays;
    auto &scene_state = r.Resources.get<GpuSceneState>();
    const auto pbr_features = viewport.Shading.Features;
    const auto &usage = scene_buffers.Materials;
    const auto view_at = [&](uint32_t offset) -> SceneViewUBO & { return *reinterpret_cast<SceneViewUBO *>(viewport.SceneViewUBO.Contents().data() + offset); };
    auto &canonical = view_at(ubo_offset);
    const auto materials = MaterialsFor(r, canonical);
    const bool ray_tracing = HasFeature(pbr_features, PbrFeature::RayTracing);
    // Volumes inside meshes end where rays cross the meshes.
    const bool traces = ray_tracing || HasFeature(pbr_features, PbrFeature::Shadows) || HasFeature(pbr_features, PbrFeature::Interiors);
    if (!settings.RayTracing.Enabled) targets.RayTracing.reset();
    if (!traces) viewport.Rays.reset();
    if (!HasFeature(pbr_features, PbrFeature::TiledLights)) targets.LightTiles.reset();
    const bool ray_glass = HasFeature(pbr_features, PbrFeature::Transmission);
    const bool traced_diffuse = settings.RayTracing.Diffuse == DiffuseLighting::RayTraced;
    const uint32_t canonical_ubo_offset = ubo_offset;
    const uint32_t canonical_view_index = uint32_t(canonical_ubo_offset / GpuBuffers::ViewUboStride());
    if (ray_tracing && draw_scene && phase != RenderPhase::Prepare) {
        canonical.RayActive = true;
        ubo_offset = GpuBuffers::RayViewUboOffset(canonical_view_index);
        std::memcpy(&view_at(ubo_offset), &canonical, sizeof(SceneViewUBO));
    }
    auto &ray_view = view_at(ubo_offset);
    ray_view.LightTileSlot = InvalidSlot;
    ray_view.RayAreaLightSlot = InvalidSlot;
    // The samples of a shutter share one list, which is the same for all of them.
    const bool lists_volumes = show_fill && settings.DebugChannel == DebugChannel::None;
    auto *const listed = !lists_volumes ? nullptr : same_scene ? targets.Volumes.get() :
                                                                 ListVolumes(r, chain.Cmd.Ctx, targets, ray_view, instance_states, settings, ray_tracing, max_lights);
    if (listed) ray_view.Volumes = listed->Slots;
    auto *const volumes = draw_scene ? listed : nullptr;
    if (volumes && phase == RenderPhase::BlurFast) {
        // The volumes show the motion themselves. Others follow the motion vectors.
        const auto open = view_at(GpuBuffers::SceneViewUboOffset(1)).ModelSlot, close = view_at(GpuBuffers::SceneViewUboOffset(2)).ModelSlot;
        const auto models = [&](uint32_t slot) { return std::ranges::find(buffers.BlurPoses, slot, [](const auto &pose) { return pose.Transforms->Slot; })->Transforms->GetSpan<Affine>(); };
        const auto from = models(open), to = models(close);
        if (std::ranges::any_of(volumes->Draws.GetSpan<VolumeDraw>(), [&](const auto &draw) { return from[draw.Instance] != to[draw.Instance]; })) {
            ray_view.Volumes.OpenModels = open;
            ray_view.Volumes.CloseModels = close;
        }
    }
    canonical.Volumes = ray_view.Volumes;
    if (!volumes && phase == RenderPhase::Full) targets.Volumes.reset();
    const bool has_splats = buffers.FlagWork(uint32_t(MeshletInstanceFlag::Splats)).Meshlets > 0u;
    const bool fill_splats = has_splats && lists_volumes; // Of an earlier shutter sample when the frame draws no scene
    if (!fill_splats) targets.Splats.reset();
    if (!has_splats) buffers.Splats.reset();
    const bool prepare_lights = (canonical.SampleLighting && canonical.LightCount) || HasFeature(pbr_features, PbrFeature::AreaLights);
    if (!prepare_lights && phase == RenderPhase::Full) targets.PreparedAreaLights.reset();
    const bool real_transmission = !ray_tracing && RealTransmission(r, viewport_entity, settings, pbr_features);
    const auto &samplers = viewport.Samplers;
    if (std::exchange(scene_state.OverlayJobsDirty, false)) BuildOverlayJobs(r, buffers, scene_state.Displays.BoundingBoxes);
    const bool render_silhouette = show_overlays && settings.Overlays.OutlineSelected && !is_excite_mode &&
        (buffers.FlagWork(uint32_t(MeshletInstanceFlag::Silhouette)).Meshlets > 0u ||
         (listed && std::ranges::any_of(listed->Draws.GetSpan<VolumeDraw>(), [&](const VolumeDraw &draw) { return draw.Interior == VolumeInterior::None && (instance_states[draw.Instance] & ElementStateSelected) != 0u; })));

    if (phase == RenderPhase::Full) RecordSceneCounters(buffers, viewport);

    const bool transmission_active = real_transmission && targets.Transmission;
    const bool meshlet_fill = buffers.MeshletInstanceCount > 0;

    auto &gpu = r.Resources.get<mtl::Gpu>();
    const auto pattern_driver = [&](mtl::FunctionRef function) -> mtl::ComputeDriver & { return PatternDriver(gpu, std::move(function)); };

    // Update changed poses and bounds before culling and all poses at every blur sample.
    const bool prelude_work = !prelude.Empty();
    if (prelude_work) {
        const auto compute = chain.BeginCompute("Prelude", MTL::StageVertex | MTL::StageFragment | MTL::StageDispatch);
        if (prelude.Displacement.Count && !pipelines.Displace) pipelines.Displace = &pattern_driver({"Displacement.metal", "Displace"});
        // Subdivision and displacement depend on the neighborhood at each shutter endpoint.
        if (phase == RenderPhase::BlurFast && (prelude.SurfaceSteps || prelude.Displacement.Count)) {
            for (uint32_t i = 0; i < 2; ++i) {
                const auto offset = GpuBuffers::SceneViewUboOffset(i + 1);
                auto &positions = buffers.ShutterPositions[i];
                if (!positions) positions.emplace(buffers.Ctx, 0);
                positions->SetUsedSize(buffers.PosedPositions.Buffer.UsedSize);
                view_at(offset).PosedPositionSlot = positions->Slot;
                encode::BindScene(compute, slots, buffers, viewport, offset);
                RecordPosePrepass(compute, pipelines, GetMeshPipelines(r), buffers, prelude, positions->Slot);
            }
        }
        encode::BindScene(compute, slots, buffers, viewport, ubo_offset);
        RecordPrelude(compute, pipelines, GetMeshPipelines(r), buffers, prelude);
        for (const auto [_, other] : r.view<Viewport>().each()) other.OcclusionStale = true;
    }
    if (is_edit_mode && std::exchange(scene_state.EditPositionsPending, false))
        for (const auto [_, work] : r.view<const MeshEditWork>().each()) InvalidateRayPositions(*buffers.RayGeometry, work.StoreId, true);
    if (phase == RenderPhase::Prepare) {
        if (listed) PlaceVolumes(r, chain, viewport, *listed, ubo_offset);
        return;
    }
    auto &envs = r.Resources.get<EnvironmentStore>();
    if (!envs.PendingDistributions.empty()) {
        const auto pass = chain.BeginCompute("RayEnvironment", MTL::StageFragment | MTL::StageDispatch);
        chain.Cmd.SetBuffer(buffers.Ctx.Slots.Table(), 0, 0);
        for (const auto slot : envs.PendingDistributions) {
            pipelines.Main.RayEnvironmentRows.Bind(pass);
            chain.Cmd.SetBytes(slot, 1);
            chain.Cmd.SetBuffer(*envs.Distributions.at(slot), 0, 8);
            pass->dispatchThreads({DistributionRows(slot), 1, 1}, {64, 1, 1});
        }
        mtl::ComputeBarrier(pass);
        pipelines.Main.RayEnvironmentMarginal.Bind(pass);
        for (const auto slot : envs.PendingDistributions) {
            chain.Cmd.SetBytes(DistributionRows(slot), 1);
            chain.Cmd.SetBuffer(*envs.Distributions.at(slot), 0, 8);
            pass->dispatchThreads({1, 1, 1}, {1, 1, 1});
        }
        envs.PendingDistributions.clear();
    }
    uint64_t hit_instances{};
    if (traces && (draw_scene || (output_mask & LightingPlanes))) {
        if (!viewport.Rays) viewport.Rays = std::make_unique<RayTracingScene>(chain.Cmd.Ctx, buffers.RayGeometry);
        hit_instances = viewport.Rays->Build(chain, meshes, buffers, ray_view, materials, instance_states, r, pipelines.Main, viewport.Surfaces);
        ray_view.RayInstanceCount = viewport.Rays->InstanceCount();
    }
    if (output_mask & LightingPlanes) viewport.OutputInstances = hit_instances;
    ray_view.RayActive = ray_tracing;
    if (!ray_tracing && targets.RayTracing) targets.RayTracing->Frames = 0;
    const auto step = uint32_t(settings.RayTracing.Resolution);
    const uint32_t ray_lobes = RayLightingLobeCount(ray_glass, traced_diffuse);
    // Trace coat with reflection, diffuse transmission with diffuse and sheen with diffuse when available or reflection otherwise.
    const bool trace_coat = HasFeature(pbr_features, PbrFeature::Clearcoat) && settings.RayTracing.Reflections;
    const bool trace_diffuse_transmission = HasFeature(pbr_features, PbrFeature::DiffuseTrans) && traced_diffuse;
    const bool trace_sheen = HasFeature(pbr_features, PbrFeature::Sheen) && (settings.RayTracing.Reflections || traced_diffuse);
    const bool trace_surface = ray_tracing && draw_scene && meshlet_fill;
    const bool trace_lights = (draw_scene || (output_mask & LightingPlanes)) && (meshlet_fill || volumes) && show_rendered;
    if (IsBlurAccumulate(phase)) {
        ray_view.LightStrata = sample_weight;
        ray_view.RayFrame = sequence;
    }
    // Raster fragments trace shadow rays without ray-traced lighting.
    const bool raster_shadows = !ray_tracing && hit_instances != 0u && HasFeature(pbr_features, PbrFeature::Shadows);
    // Filter sized and area light separately across stationary frames.
    const bool filter_shadows = !ray_tracing && HasFeature(pbr_features, PbrFeature::FilteredShadows) && draw_scene && meshlet_fill && show_fill && show_rendered;
    if (!filter_shadows && phase != RenderPhase::BlurResolve) targets.Shadows.reset();
    // Draw filtered opaque surfaces only in the scene pass.
    // The light in volumes includes the splats behind glass.
    const bool composite_transmission = transmission_active && phase == RenderPhase::Full && !is_edit_mode && settings.DebugChannel == DebugChannel::None && !filter_shadows && !(volumes && fill_splats);
    auto *const ray_targets = trace_surface ? &targets.EnsureRayTracingResources(chain.Cmd.Ctx, step, ray_lobes, ray_view.RayFastGI != 0u, ray_glass, trace_coat, trace_diffuse_transmission, trace_sheen) : nullptr;
    auto &patterns = r.Resources.get<MaterialPatterns>();
    const auto main_extent = targets.Screen->SceneColorImage.Extent;
    const bool xray_fill = xray && show_fill && meshlet_fill;
    const bool transparent = xray_fill || (!ray_tracing && show_rendered && (real_transmission || std::ranges::any_of(r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>(), [](const auto &m) { return LayeredCoverage(m); })));
    const bool shade_transparent = transparent && show_fill && meshlet_fill && draw_scene && show_rendered;
    const bool patterned = HasFeature(pbr_features, PbrFeature::Patterns) && usage.PatternWords != 0u;
    // Supply pattern inputs for ray hits behind blended surfaces.
    // List both the front blended fragments and the covered surface.
    const bool ray_lists = ray_tracing && usage.Coverage && patterned && show_rendered && show_fill && meshlet_fill;
    const bool sharp_patterns = draw_overlays && (output_mask & SurfacePlanes) && meshlet_fill && patterned && usage.Coverage;
    // Retain fragment lists through motion blur resolve.
    auto *const lists = targets.EnsureFragmentLists(r.Resources.get<const mtl::Context>(), buffers.Ctx, shade_transparent || sharp_patterns || ray_lists || (phase == RenderPhase::BlurResolve && targets.Fragments));
    // The ray kernels list at most one sample for each entry of the ray queue.
    auto *const pattern_targets = targets.EnsurePatternResources(r.Resources.get<const mtl::Context>(), buffers.Ctx, patterned ? usage.PatternWords : 0u, ray_targets ? ray_targets->RayCapacity * ray_lobes : 0u);
    const bool timed_displacement = scene_state.DisplacementNeeds & OpNeedsTime;
    const bool pattern_time = pattern_targets || timed_displacement;
    const double timeline_frame = timed_displacement && IsBlurAccumulate(phase) ? r.get<const PlaybackFrame>(state::Document).Value : r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const float seconds = pattern_time ? animation::FrameSeconds(r, timeline_frame) : 0.f;
    for (auto *view : {&canonical, &ray_view}) {
        view->PixelWidth = main_extent.Width;
        view->PatternWordSlot = pattern_targets ? pattern_targets->Words->Slot : InvalidSlot;
        view->PatternBase = pattern_targets ? pattern_targets->Base : 0u;
        view->PatternCapacity = pattern_targets ? pattern_targets->Capacity : 0u;
        view->PatternStride = view->PatternBase ? 1u : pattern_targets ? usage.PatternWords :
                                                                         0u;
        view->PatternFrame = pattern_time ? float(timeline_frame) : 0.f;
        view->PatternTime = seconds;
        view->PatternRing = pattern_targets ? pattern_targets->Ring : 0u;
        view->PatternFragmentWords = pattern_targets ? pattern_targets->FragmentWords : 0u;
        view->FragmentListSlot = lists ? lists->Words->Slot : InvalidSlot;
        view->FragmentEntries = lists ? lists->Entries : 0u;
        view->FragmentCapacity = lists ? lists->Capacity : 0u;
    }
    if (pattern_targets && !gpu.find<PatternPasses>()) {
        const auto kernel = [&](const char *name) { return mtl::ComputePipeline{gpu.get<mtl::LibraryCache>(), {"SurfacePattern.metal", name}}; };
        gpu.emplace<PatternPasses>(
            kernel("SurfacePatternClassify"), kernel("SurfacePatternArguments"), kernel("SurfacePatternHitArguments"), kernel("SurfacePatternUnderList"),
            pattern_driver({"SurfacePattern.metal", "SurfacePatternHitDriver"}), pattern_driver({"SurfacePattern.metal", "SurfacePatternFragmentDriver"})
        );
    }
    const auto *pbr = show_rendered ? &pipelines.Main.Compiler.Variant(pbr_features, chain.Cmd) : nullptr;
    const auto &main = pipelines.Main;
    // Schedule caching from the previous medium state and validate each lookup against current GPU state.
    const bool opaque_layer = pbr && pbr->OpaqueLayer && viewport.Rays->PreviousCameraInsideMedium();
    mtl::RenderEncoder encoder;
    const auto draw_quad = [&] { encoder->drawPrimitives(MTL::PrimitiveTypeTriangleStrip, NS::UInteger(0), NS::UInteger(4)); };
    const auto list_transparent_fragments = [&] {
        lists->Listed = true;
        auto *words = **lists->Words;
        const auto blit = chain.BeginBlit(MTL::StageFragment | MTL::StageDispatch);
        blit->fillBuffer(words, NS::Range::Make(0, sizeof(uint32_t)), 0);
        blit->fillBuffer(words, NS::Range::Make(FragmentListHeader * sizeof(uint32_t), uint64_t(lists->Entries - FragmentListHeader) * sizeof(uint32_t)), 0xFF);
        const auto pass = mtl::MakePassDescriptor({}, mtl::LoadDepth(*targets.Screen->VisibilityDepth));
        encoder = encode::BeginScenePass(chain, pass.get(), "TransparentList", {{MTL::StageBlit | MTL::StageDispatch, MTL::StageMesh | MTL::StageFragment}}, main_extent, slots, buffers, viewport, ubo_offset);
        main.TransparentList.Bind(encoder);
        if (real_transmission) DrawMeshlets(encoder, buffers, uint32_t(MeshletRoute::Transmission));
        DrawMeshlets(encoder, buffers, uint32_t(MeshletRoute::Blend));
    };
    const auto listed_arguments = [&] { return (**lists->Words)->gpuAddress() + sizeof(uint32_t); };
    // Generate fragment dispatch arguments before evaluating pattern inputs.
    // Require scene bindings and visibility decode push constants.
    const auto compute_listed_patterns = [&](mtl::ComputeEncoder compute) {
        main.FragmentListArguments.Bind(compute);
        compute->dispatchThreads({1, 1, 1}, {1, 1, 1});
        mtl::ComputeBarrier(compute);
        if (!pattern_targets) return;
        mtl::Bind(compute, gpu.get<const PatternPasses>().FragmentDriver, BufferIndex_Programs);
        compute->dispatchThreadgroups(listed_arguments(), {FragmentThreadgroup, 1, 1});
        mtl::ComputeBarrier(compute);
    };
    const auto decode_visibility = [&] {
        encoder.Cmd->SetTexture(*targets.Screen->VisibilityImage, 0u);
        encode::SetPushConstants(encoder, encode::VisibilityDecodePc(buffers));
        draw_quad();
    };

    const mat4 camera_view_proj = ray_view.ViewProj;
    const bool denoise = settings.RayTracing.Denoise;
    const uint32_t samples = denoise ? ray_view.RaySamples : 1u;
    const bool quincunx_glass = ray_glass && denoise && step >= 4u;
    bool history_valid = false, object_motion = false, scene_changed = false, shading_changed = false;
    vec2 film_jitter{};
    const auto [shading_hash, light_hash] = [&] -> std::pair<store::Hash128, store::Hash128> {
        if (!trace_surface && !filter_shadows && !volumes && !ray_view.MeshLightCount) return {};
        const std::array refined{
            uint32_t(denoise), uint32_t(traced_diffuse), ray_view.RayFastGI ? uint32_t(settings.RayTracing.FastGiResolution) : 0u,
            uint32_t(settings.Shadows.Samples), ray_tracing ? 0u : settings.Shadows.RefinementFrames
        };
        return ShadingHashes(r, viewport, scene_buffers, buffers, meshes, ray_view, materials, BytesOf(refined));
    }();
    const auto shading_key = store::HashBytes(BytesOf(std::tuple{shading_hash, light_hash, viewport.Rays ? viewport.Rays->Revision() : 0u, viewport.Rays ? viewport.Rays->GeometryRevision() : 0u}));
    const VolumeFrame volume_frame{
        .Shading = shading_key,
        .Phase = phase,
        .Sequence = sequence,
        .Samples = sample_weight,
        .Studio = !show_rendered,
        .OccludedByDepth = !xray,
        .Refractions = shade_transparent && real_transmission ? lists->Capacity : 0u,
    };
    if (volumes) AdvanceVolumes(r, viewport, *volumes, ray_view, volume_frame);
    if (trace_surface) {
        auto &rt = *ray_targets;
        object_motion = rt.SceneRevision != viewport.Rays->Revision();
        const bool lighting_changed = rt.LightHash != light_hash;
        shading_changed = rt.ShadingHash != shading_hash;
        scene_changed = object_motion || rt.PreviousCameraProj != camera_view_proj || lighting_changed || (volumes && volumes->Work.Relit);
        if (!denoise || IsBlurAccumulate(phase) || lighting_changed || shading_changed || rt.GeometryRevision != viewport.Rays->GeometryRevision()) rt.Frames = rt.SampleIndex = rt.JitterIndex = 0;
        history_valid = rt.Frames > 0;
        if (scene_changed) rt.Frames = 0;
        if (rt.Frames == 0) rt.FilmWeight = 0.f;
        ray_view.RayFrame = 0;
        if (denoise) {
            ray_view.RayFrame = rt.SampleIndex + (IsBlurAccumulate(phase) ? sequence * samples : 0u);
            rt.SampleIndex += samples;
            film_jitter = RayFilmJitter(IsBlurAccumulate(phase) ? sequence : rt.JitterIndex++);
            for (uint32_t column = 0; column < 4; ++column) {
                ray_view.ViewProj[column].x += 2.f * film_jitter.x / float(main_extent.Width) * camera_view_proj[column].w;
                ray_view.ViewProj[column].y -= 2.f * film_jitter.y / float(main_extent.Height) * camera_view_proj[column].w;
            }
        }
        rt.ShadingHash = shading_hash;
        rt.LightHash = light_hash;
        rt.SceneRevision = viewport.Rays->Revision();
        rt.GeometryRevision = viewport.Rays->GeometryRevision();
    }
    // Volumes average the splats with their own light.
    const bool jitter_splats = fill_splats && trace_surface && denoise && !volumes && !IsBlurAccumulate(phase);
    auto &refinement = targets.Refinement;
    const bool refines = filter_shadows || volumes || jitter_splats;
    if (!refines) refinement = {};
    float shadow_radius = 0.f;
    bool shadow_restart = false;
    if (refines) {
        const auto &slots = ray_view.Volumes;
        const auto shown = store::HashBytes(BytesOf(std::tuple{camera_view_proj, slots.SliceAxis, slots.SlicePosition, uint32_t(filter_shadows), uint32_t(xray)}));
        const auto inputs = store::HashBytes(BytesOf(std::array{shading_key, shown, volumes ? volumes->Lit : store::Hash128{}}));
        // The mean of volumes starts once the light of their cells is final, and has one frame while the scene moves.
        if (std::exchange(refinement.Inputs, inputs) != inputs || IsBlurAccumulate(phase) || ((volumes || fill_splats) && (phase != RenderPhase::Full || viewport.OcclusionStale)) || (volumes && volumes->Work.Steps)) refinement.Frames = 0;
        if (filter_shadows) {
            auto &shadow = targets.EnsureShadowResources(chain.Cmd.Ctx);
            if (!transparent) shadow.Transparent.reset();
            else if (!shadow.Transparent) {
                shadow.Transparent.emplace(mtl::CreateTexture2D(chain.Cmd.Ctx, mtl::Format::HdrColor, main_extent, MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite));
                refinement.Frames = 0;
            }
        }
        // Stop averaging after the final refinement sample.
        const uint32_t frames = std::clamp(ray_tracing ? settings.RayTracing.RefinementFrames : settings.Shadows.RefinementFrames, 1u, 4096u), frame = std::min(refinement.Frames, frames);
        ray_view.SampleWeight = frame < frames ? 1.f / float(frame + 1u) : 0.f;
        refinement.Frames = frame + 1u;
        // Use blur steps as samples and skip refinement.
        refinement.Active = phase == RenderPhase::Full && (refinement.Frames < frames || (volumes && volumes->StepsLeft));
        if (volumes) volumes->Constants.Frame = IsBlurAccumulate(phase) ? sequence : frame;
        if (filter_shadows) {
            shadow_restart = frame == 0u;
            if (!IsBlurAccumulate(phase)) ray_view.RayFrame = std::min(frame, frames - 1u);
            // Narrow the filter as sample count increases to reduce blur.
            shadow_radius = 2.f / std::sqrt(float(ray_view.RayFrame + 1u));
        }
    }

    const bool film_layer = trace_surface && history_valid && scene_changed && usage.BlendedTransmission;
    max_lights = std::max(max_lights, ray_view.LightCount);
    const auto reserve_lighting = [&](std::unique_ptr<mtl::Buffer> &buffer, uint64_t bytes) {
        if (!buffer) buffer = std::make_unique<mtl::Buffer>(buffers.Ctx, bytes, mtl::BufferLifetime::Workspace);
        buffer->SetUsedSize(std::max(bytes, buffer->UsedSize));
        return buffer->Slot;
    };
    if (trace_lights && ray_view.MeshLightCount) {
        const bool settled = phase == RenderPhase::Full && !is_edit_mode && !canonical_view_index;
        PrepareMeshLights(r, viewport, chain, ray_view, ubo_offset, canonical_view_index, *pbr->MeshLightLeaves, settled ? std::optional{shading_key} : std::nullopt);
    } else if (phase == RenderPhase::Full && !ray_view.MeshLightCount && !canonical_view_index) {
        targets.MeshLightTrees.clear();
        targets.MeshLightInputs.reset();
    }
    if (trace_lights && prepare_lights) {
        auto &prepared = targets.PreparedAreaLights;
        const uint64_t bytes = uint64_t(max_lights) * sizeof(PreparedAreaLight) + sizeof(AreaShadowBounds);
        ray_view.RayAreaLightSlot = reserve_lighting(prepared, bytes);
        const auto prepare = chain.BeginCompute("LightPrepare", MTL::StageAll);
        encode::BindCompute(prepare, main.LightPrepare, slots, buffers, viewport, ubo_offset);
        prepare.Cmd->SetBuffer(**prepared, 0, 1);
        // A reused feature mask may enable lighting in an unlit frame.
        if (ray_view.LightCount) prepare->dispatchThreads({ray_view.LightCount, 1, 1}, {32, 1, 1});
        if (HasFeature(pbr_features, PbrFeature::BoundedAreaShadows)) {
            const AreaShadowBoundsParams params{uint32_t(usage.ComplexCasterSlots.size()), buffers.Instances.BoundsBuffer.Slot, ray_view.ModelSlot, uint32_t(usage.CullOpaqueBackfaces)};
            profile::RecordCounter("AreaShadowBoundedInstances", usage.ComplexCasterSlots.size());
            main.RayShadowBounds.Bind(prepare);
            prepare.Cmd->SetBuffer(**prepared, uint64_t(ray_view.LightCount) * sizeof(PreparedAreaLight), 1);
            prepare.Cmd->SetBytes(params, 2);
            prepare.Cmd->SetBytes(std::as_bytes(std::span{usage.ComplexCasterSlots}), 3);
            prepare->dispatchThreadgroups({1, 1, 1}, {32, 1, 1});
        }
        profile::RecordCounter("PreparedAreaLightBytes", bytes);
    }
    if (trace_lights && ray_view.DomeStart && HasFeature(pbr_features, PbrFeature::TiledLights)) {
        auto &words = targets.LightTiles;
        const uint64_t tiles = uint64_t((main_extent.Width + LightTileSize - 1u) / LightTileSize) * ((main_extent.Height + LightTileSize - 1u) / LightTileSize);
        const uint64_t bytes = tiles * ((max_lights + 31u) / 32u) * sizeof(uint32_t);
        ray_view.LightTileSlot = reserve_lighting(words, bytes);
        ray_view.LightTileViewport = ray_view.ViewportSize;
        const auto cull = chain.BeginCompute("LightCull", MTL::StageAll);
        encode::BindCompute(cull, main.LightCull, slots, buffers, viewport, ubo_offset);
        cull.Cmd->SetBuffer(**words, 0, 1);
        cull->dispatchThreadgroups({tiles * ((ray_view.DomeStart + 31u) / 32u), 1, 1}, {32, 1, 1});
        profile::RecordCounter("LightTileBytes", bytes);
    }
    // The sharp hit reads the settled view, even when the color pass jittered its own copy.
    if ((output_mask & LightingPlanes) && ubo_offset != canonical_ubo_offset) {
        canonical.RayAreaLightSlot = ray_view.RayAreaLightSlot;
        canonical.MeshLightSlot = ray_view.MeshLightSlot;
        canonical.LightTileSlot = ray_view.LightTileSlot;
        canonical.LightTileViewport = ray_view.LightTileViewport;
        canonical.RayInstanceCount = ray_view.RayInstanceCount;
        canonical.RayFrame = ray_view.RayFrame;
    }
    const bool has_silhouette = render_silhouette && (meshlet_fill || listed);
    const bool need_visibility = meshlet_fill && (show_fill || has_silhouette || overlay_scene_depth);
    if (pattern_targets && pattern_targets->Base && need_visibility) {
        pattern_targets->Recorded = true;
        chain.BeginBlit(MTL::StageDispatch)->fillBuffer(**pattern_targets->Words, NS::Range::Make(0, PatternWordsHeader * sizeof(uint32_t)), 0);
    }
    const auto wire_flag = uint32_t(WireFlagOf(settings));
    const bool wire_meshlets = draw_overlays && viewport.Overlays && buffers.FlagWork(wire_flag).Meshlets > 0u;
    const uint64_t bone_meshlets = draw_overlays && show_overlays && settings.Overlays.Bones ?
        buffers.FlagWork(uint32_t(MeshletInstanceFlag::Bone)).Meshlets +
            buffers.FlagWork(uint32_t(MeshletInstanceFlag::BoneJoint)).Meshlets :
        0u;
    const uint64_t normal_meshlets = draw_overlays && show_overlays && settings.Selection.FaceNormals ? buffers.FlagWork(uint32_t(MeshletInstanceFlag::FaceNormal)).Meshlets : 0u;
    const uint64_t element_overlay_meshlets = draw_overlays && show_overlays ? buffers.FlagWork(uint32_t(MeshletInstanceFlag::EdgeOverlay)).Meshlets : 0u;
    const bool vertex_overlays = draw_overlays && viewport.Overlays && !r.view<const MeshVertexOverlays>().empty();
    const bool cull_scene_meshlets =
        (need_visibility || wire_meshlets || bone_meshlets > 0u || normal_meshlets > 0u ||
         element_overlay_meshlets > 0u);
    const auto &current_view_proj = ray_view.ViewProj;
    const bool disocclusion_possible = viewport.OcclusionStale ||
        std::memcmp(&current_view_proj, &targets.Screen->DepthPyramidViewProj, sizeof(mat4)) != 0; // NOLINT(bugprone-suspicious-memory-comparison)
    // Cached occlusion is valid only for the pose that produced it.
    // Reordering opaque surfaces across temporal phases changes the winner of equal-depth raster ties.
    const auto record_cull = [&](uint32_t pyramid) {
        RecordMeshletCull(
            chain, slots, pipelines, buffers, viewport,
            {
                .Mode = !show_rendered ? MeshletRouteMode::Visibility : real_transmission ? MeshletRouteMode::Transmission :
                                                                                            MeshletRouteMode::Material,
                .RequiredInstanceFlags = show_fill || overlay_scene_depth || wire_meshlets || bone_meshlets > 0u ||
                        normal_meshlets > 0u || element_overlay_meshlets > 0u ?
                    0u :
                    uint32_t(MeshletInstanceFlag::Silhouette),
                .UboOffset = ubo_offset,
                .PyramidSamplerSlot = pyramid,
            }
        );
    };
    // Later refinement frames of a raster view keep the layers, and those of a jittered view draw them until the final sample.
    const bool draw_splats = fill_splats && draw_scene && !(targets.Splats && refinement.Frames > 1u && (jitter_splats || (volumes && trace_surface) ? ray_view.SampleWeight == 0.f : true));
    // Outlines show through surfaces.
    const auto list_splats = [&](uint32_t pyramid) { ListSplats(r, chain, viewport, instance_states, ubo_offset, has_silhouette ? InvalidSlot : pyramid); };
    if (cull_scene_meshlets) {
        const uint32_t pyramid = !opaque_layer && !film_layer && show_fill && !xray && phase == RenderPhase::Full && targets.Screen->DepthPyramidValid && !disocclusion_possible ? samplers.DepthPyramid : InvalidSlot;
        record_cull(pyramid);
        if (draw_splats || (has_splats && has_silhouette)) list_splats(pyramid);
    }
    const auto pattern_pass = [&](const char *name, MTL::Stages after) {
        const auto compute = chain.BeginCompute(name, after);
        encode::BindScene(compute, slots, buffers, viewport, ubo_offset);
        encode::SetPushConstants(compute, encode::VisibilityDecodePc(buffers));
        return compute;
    };
    // Evaluate pattern words before shading the visibility image.
    const auto evaluate_patterns = [&] {
        if (!pattern_targets) return;
        auto &passes = gpu.get<PatternPasses>();
        auto &primary = passes.Primary[usage.CommonNeeds];
        if (!primary) primary = &pattern_driver({"SurfacePattern.metal", "SurfacePatternDriver", {{PrimaryNeedsConstant, MTL::DataTypeUInt, usage.CommonNeeds}}});
        const auto &work = pattern_targets->Work;
        chain.BeginBlit(MTL::StageFragment)->fillBuffer(*work, NS::Range::Make(0, sizeof(uint32_t)), 0);
        const auto compute = pattern_pass("SurfacePattern", MTL::StageFragment | MTL::StageBlit);
        compute.Cmd->SetTexture(*targets.Screen->VisibilityImage, 0u);
        compute.Cmd->SetBuffer(*work, 0, BufferIndex_PatternWork);
        passes.Classify.Bind(compute);
        compute->dispatchThreads({main_extent.Width, main_extent.Height, 1}, ThreadgroupSize::Tile8);
        mtl::ComputeBarrier(compute);
        passes.Arguments.Bind(compute);
        compute->dispatchThreads({1, 1, 1}, {1, 1, 1});
        mtl::ComputeBarrier(compute);
        mtl::Bind(compute, *primary, BufferIndex_Programs);
        compute->dispatchThreadgroups(work.Address() + sizeof(uint32_t), {64, 1, 1});
    };
    const auto extract = [&] {
        if (!preview || viewport.Compiling) return;
        OutputLayout layout;
        layout.Add(preview);
        EncodeRenderVars(r, viewport_entity, chain, layout, true, 0, main_extent.Height, ubo_offset);
    };
    const bool ray_blends = ray_tracing && usage.Coverage;
    // Overlay depth needs a cleared visibility depth even without meshlets.
    const auto sharp_visibility = [&] {
        if (sharp_patterns) {
            RecordMeshletVisibilityPass(chain, slots, pipelines, viewport, buffers, real_transmission, false, ubo_offset, {});
            list_transparent_fragments();
            if (pattern_targets->Base)
                chain.BeginBlit(MTL::StageDispatch | MTL::StageFragment)->fillBuffer(**pattern_targets->Words, NS::Range::Make(0, PatternWordsHeader * sizeof(uint32_t)), 0);
            const auto compute = pattern_pass("RenderVarOpacity", MTL::StageFragment | MTL::StageBlit);
            compute_listed_patterns(compute);
        }
        RecordMeshletVisibilityPass(chain, slots, pipelines, viewport, buffers, real_transmission, true, ubo_offset, {}, true);
        if (meshlet_fill && (output_mask & MaterialPlanes)) evaluate_patterns();
    };
    if (viewport.Writing && !(output_mask & (ColorPlanes | LightingPlanes)) && phase == RenderPhase::Full && film_jitter == vec2{}) {
        sharp_visibility();
        refinement.Active = false;
        return;
    }
    if (need_visibility || overlay_scene_depth || volumes || phase == RenderPhase::BlurFast) {
        RecordMeshletVisibilityPass(chain, slots, pipelines, viewport, buffers, real_transmission, ray_blends && !ray_lists, ubo_offset, {});
    }
    if (ray_lists) {
        auto &behind = pattern_targets->OpaqueVisibility;
        if (!behind) behind = mtl::CreateTexture2D(chain.Cmd.Ctx, mtl::Format::Uint, main_extent, MTL::TextureUsageShaderRead);
        chain.BeginBlit(MTL::StageFragment)->copyFromTexture(*targets.Screen->VisibilityImage, 0, 0, MTL::Origin(0, 0, 0), MTL::Size(main_extent.Width, main_extent.Height, 1), *behind, 0, 0, MTL::Origin(0, 0, 0));
        list_transparent_fragments();
        {
            // Wait for earlier depth tests before writing visibility depth.
            const auto &screen = *targets.Screen;
            const std::array colors{mtl::LoadColor(*screen.VisibilityImage)};
            const auto pass = mtl::MakePassDescriptor(colors, mtl::LoadDepth(*screen.VisibilityDepth));
            const auto blend = encode::BeginScenePass(chain, pass.get(), "MeshletVisibilityBlend", {{MTL::StageDispatch, MTL::StageMesh | MTL::StageFragment}, {MTL::StageFragment, MTL::StageFragment}}, screen.VisibilityImage.Extent, slots, buffers, viewport, ubo_offset);
            main.MeshletVisibilityCoverage.Bind(blend);
            SetCullMode(blend, MTL::CullModeNone);
            DrawMeshletList(blend, buffers, uint32_t(MeshletRoute::Blend), 0u, false, true);
        }
        const auto compute = pattern_pass("SurfacePatternUnder", MTL::StageFragment);
        BindTextures(chain.Cmd, 0, {*targets.Screen->VisibilityImage, *behind});
        gpu.get<const PatternPasses>().UnderList.Bind(compute);
        compute->dispatchThreads({main_extent.Width, main_extent.Height, 1}, ThreadgroupSize::Tile8);
        mtl::ComputeBarrier(compute);
        compute_listed_patterns(compute);
    }
    if (need_visibility) evaluate_patterns();
    const bool build_pyramid = show_fill && phase == RenderPhase::Full && cull_scene_meshlets;
    const auto record_pyramid = [&] {
        const auto compute = chain.BeginCompute("DepthPyramidFinal", MTL::StageFragment);
        RecordDepthPyramid(
            compute, slots, buffers, viewport, pipelines, targets.Screen->DepthPyramid, samplers.DepthPyramid, 0u,
            samplers.SceneDepth, targets.Screen->VisibilityDepth.Extent, false, ubo_offset
        );
    };
    // Skip jittered depth pyramids because frame jitter varies and overlays require unjittered depth.
    if (build_pyramid && film_jitter == vec2{}) {
        targets.Screen->DepthPyramidViewProj = current_view_proj;
        record_pyramid();
        targets.Screen->DepthPyramidValid = true;
    }
    if (shade_transparent) list_transparent_fragments();
    const bool holdouts = fill_splats && HasFeature(pbr_features, PbrFeature::Matte);
    // Product alpha and matte coverage must survive averaging. Composite each sample before the film or shutter accumulates it.
    const bool composite_splats = output_mask || holdouts;
    const SplatLayerUse splat_use{
        .Distances = volumes || phase == RenderPhase::BlurFast || (show_overlays && overlay_scene_depth),
        .Split = shade_transparent,
        .Transmission = real_transmission,
        .Ids = phase == RenderPhase::BlurFast,
        .Holdouts = holdouts,
        .Occluded = !xray,
    };
    if (draw_splats) {
        DrawSplats(r, chain, viewport, ubo_offset, splat_use);
        auto &splats = *targets.Splats;
        std::optional<float> mean;
        if (!volumes && !composite_splats) {
            if (IsBlurAccumulate(phase)) {
                if (phase == RenderPhase::BlurAccumulateFirst) splats.MeanWeight = 0.f;
                splats.MeanWeight += float(sample_weight);
                mean = float(sample_weight) / splats.MeanWeight;
            } else if (jitter_splats) mean = ray_view.SampleWeight;
        }
        ResolveSplats(r, chain, splats, mean);
    }
    const auto *const splats = fill_splats ? targets.Splats.get() : nullptr;
    // Volumes blend both layers with the light between them, and the scene color then holds the splats.
    const auto *const separate_splats = volumes ? nullptr : splats;
    const auto blend_front = [&] {
        const std::array colors{mtl::LoadColor(*targets.Screen->SceneColorImage)};
        const auto pass = mtl::MakePassDescriptor(colors, mtl::LoadDepth(*targets.Screen->VisibilityDepth));
        const auto blend = encode::BeginScenePass(chain, pass.get(), "SplatPass", {{MTL::StageDispatch | MTL::StageBlit, MTL::StageVertex | MTL::StageFragment}, {MTL::StageFragment, MTL::StageFragment}}, main_extent, slots, buffers, viewport, ubo_offset);
        BlendSplats(r, blend, *splats, splats->Shown(), 1.f, show_rendered);
    };
    const auto *const back_splats = splats && splats->Back && draw_scene ? &splats->Back : nullptr;
    const bool shade_volumes = volumes && ray_view.SampleWeight > 0.f;
    if (volumes) volumes->SplatLayers = splats ? (splats->Back ? 2u : 1u) | (holdouts ? 4u : 0u) : 0u;
    if (shade_volumes) RecordVolumes(r, chain, viewport, *volumes, ray_view, ubo_offset, pbr, hit_instances);
    else if (listed && !volumes) PlaceVolumes(r, chain, viewport, *listed, ubo_offset);
    if (has_silhouette) RecordSilhouetteDepthPass(r, chain, slots, pipelines, viewport, buffers, ubo_offset);

    if (transmission_active && draw_scene) {
        const std::array colors{mtl::ClearColor(*targets.Transmission->Mip0View)};
        const auto pass = mtl::MakePassDescriptor(colors, mtl::LoadDepth(*targets.Screen->VisibilityDepth));
        encoder = encode::BeginScenePass(chain, pass.get(), "TransmissionPrepass", {{MTL::StageDispatch, MTL::StageVertex | MTL::StageMesh}, {MTL::StageFragment, MTL::StageFragment}, {MTL::StageAccelerationStructure, MTL::StageFragment}}, main_extent, slots, buffers, viewport, ubo_offset);
        main.PrepassBackground.Bind(encoder);
        draw_quad();
        if (meshlet_fill && show_fill) {
            if (raster_shadows) viewport.Rays->Bind(chain.Cmd, hit_instances);
            pbr->Prepass->Bind(encoder);
            decode_visibility();
        }
        if (back_splats) BlendSplats(r, encoder, *splats, *back_splats, ray_view.Exposure, show_rendered);

        if (targets.Transmission->Image.MipLevels > 1) mtl::RecordMipmaps(chain.BeginCompute("TransmissionMips", MTL::StageFragment), pipelines.MipDownsample, targets.Transmission->Mips);
    }

    // Compute patterned inputs and per-fragment shading before storing transparent layers.
    if (shade_transparent) {
        const auto compute = pattern_pass("TransparentShade", MTL::StageFragment | MTL::StageDispatch | MTL::StageAccelerationStructure);
        compute_listed_patterns(compute);
        pbr->TransparentShade->Bind(compute);
        if (raster_shadows) viewport.Rays->Bind(chain.Cmd, hit_instances);
        compute->dispatchThreadgroups(listed_arguments(), {FragmentThreadgroup, 1, 1});
    }
    if (shade_volumes) ShadeVolumes(r, chain, viewport, *volumes, ubo_offset, lists ? listed_arguments() : 0u);

    // Blend transparent surfaces after filtering opaque shadows.
    auto *const shadow = filter_shadows ? targets.Shadows.get() : nullptr;
    const auto draw_transparent = [&] {
        main.TransparencyInit.Bind(encoder);
        draw_quad();
        main.TransparentComposite.Bind(encoder);
        SetCullMode(encoder, MTL::CullModeNone);
        if (real_transmission) DrawMeshletList(encoder, buffers, uint32_t(MeshletRoute::Transmission), 0u, false, true);
        DrawMeshletList(encoder, buffers, uint32_t(MeshletRoute::Blend), 0u, false, true);
        if (shadow) {
            pbr->TransparencyResolveMean->Bind(encoder);
            encoder.Cmd->SetTexture(**shadow->Transparent, 0u);
        } else main.TransparencyResolve.Bind(encoder);
        draw_quad();
    };
    const auto set_transparency_tiles = [&](MTL4::RenderPassDescriptor *pass) {
        pass->setImageblockSampleLength(std::max(main.TransparencyInit.ImageblockSampleLength(), main.TransparencyResolve.ImageblockSampleLength()));
        pass->setTileWidth(16);
        pass->setTileHeight(16);
    };
    // Draw over the scene's color and depth.
    const auto resume_scene = [&](std::string_view name, MTL::Stages written, bool transparency_tiles = false) {
        const std::array colors{mtl::LoadColor(*targets.Screen->SceneColorImage)};
        const auto pass = mtl::MakePassDescriptor(colors, mtl::LoadDepth(*targets.Screen->VisibilityDepth));
        if (transparency_tiles) set_transparency_tiles(pass.get());
        encoder = encode::BeginScenePass(chain, pass.get(), name, {{written, MTL::StageVertex | MTL::StageFragment}, {MTL::StageFragment, MTL::StageFragment}}, main_extent, slots, buffers, viewport, ubo_offset);
    };
    {
        const std::array colors{
            mtl::ClearColor(*targets.Screen->SceneColorImage),
            shadow ? (shadow_restart ? mtl::ClearColor(*shadow->Shadowed) : mtl::LoadColor(*shadow->Shadowed)) : mtl::ColorAttachment{},
            shadow ? mtl::ClearColor(*shadow->Unshadowed) : mtl::ColorAttachment{},
        };
        const auto depth = show_fill && meshlet_fill && !xray ? mtl::LoadDepth(*targets.Screen->VisibilityDepth) : ScratchDepth(*targets.Screen);
        const auto pass = mtl::MakePassDescriptor(std::span{colors}.first(shadow ? 3u : 1u), depth);
        if (transparent && !shadow && !(volumes && shade_transparent)) set_transparency_tiles(pass.get());
        encoder = encode::BeginScenePass(
            chain, pass.get(), draw_scene ? "ScenePass" : "SceneDepthPass",
            {{MTL::StageAccelerationStructure, MTL::StageFragment}, {MTL::StageDispatch, MTL::StageVertex | MTL::StageMesh | MTL::StageFragment}, {MTL::StageFragment | MTL::StageBlit, MTL::StageFragment}},
            main_extent, slots, buffers, viewport, ubo_offset
        );

        if (composite_transmission) {
            main.TransmissionComposite.Bind(encoder);
            draw_quad();
        } else if (show_rendered && draw_scene) {
            (shadow ? *pbr->FilteredBackground : main.Background).Bind(encoder);
            draw_quad();
        }
        if (phase == RenderPhase::BlurResolve) {
            main.MotionBlurResolve.Bind(encoder);
            const MotionBlurResolvePushConstants resolve_pc{.AccumSamplerSlot = samplers.MotionBlurOutput, .InvSteps = 1.f / float(viewport.IntegrationWeight)};
            encode::SetPushConstants(encoder, resolve_pc);
            draw_quad();
        }

        if (show_fill && draw_scene) {
            if (meshlet_fill && show_rendered && !composite_transmission && !ray_tracing) {
                if (raster_shadows) viewport.Rays->Bind(chain.Cmd, hit_instances);
                pbr->Visibility.Bind(encoder);
                decode_visibility();
            } else if (meshlet_fill && !show_rendered && !xray_fill) {
                main.WorkspaceVisibility.Bind(encoder);
                decode_visibility();
            }
            if (back_splats && !shadow && !volumes && !composite_transmission) BlendSplats(r, encoder, *splats, *back_splats, 1.f, show_rendered);
            if (volumes && !shadow && !trace_surface) CompositeVolumes(r, encoder, *volumes);
            if (show_rendered) {
                if (shade_transparent && !shadow && !volumes) draw_transparent();
            } else if (xray_fill) {
                main.TransparencyInit.Bind(encoder);
                draw_quad();
                main.WorkspaceTransparent.Bind(encoder);
                for (const auto [route, cull] : VisibilityRoutes) {
                    SetCullMode(encoder, cull);
                    DrawMeshletList(encoder, buffers, uint32_t(route), 0u, false, true);
                }
                main.TransparencyResolve.Bind(encoder);
                draw_quad();
            }
        }
    }
    if (shadow) {
        if (!ray_view.SampleLighting) {
            const auto filter = chain.BeginCompute("ShadowFilter", MTL::StageFragment);
            pbr->ShadowFilter->Bind(filter);
            BindTextures(chain.Cmd, 0, {*shadow->Shadowed, *shadow->Unshadowed, *targets.Screen->VisibilityDepth, *targets.Screen->SceneColorImage});
            filter.Cmd->SetBytes(ShadowFilterPushConstants{Inverse(camera_view_proj), shadow_radius}, BufferIndex_PushConstants);
            filter->dispatchThreadgroups({(main_extent.Width + 15u) / 16u, (main_extent.Height + 15u) / 16u, 1}, {16, 16, 1});
        }
        if (transparent && !volumes) {
            // Load scene color after the scene pass writes it, which the shadow filter does not wait for when lighting is sampled.
            resume_scene("TransparentPass", MTL::StageDispatch, true);
            if (back_splats) BlendSplats(r, encoder, *splats, *back_splats, 1.f, show_rendered);
            draw_transparent();
        }
    }

    if (trace_surface) {
        auto &rt = *targets.RayTracing;
        const auto visibility_pc = encode::VisibilityDecodePc(buffers);
        const auto clip_to_world = Inverse(current_view_proj);
        const auto copy_image = [&](MTL::Stages after, const mtl::Texture &source, const mtl::Texture &destination) {
            chain.BeginBlit(after)->copyFromTexture(*source, 0, 0, MTL::Origin(0, 0, 0), MTL::Size(main_extent.Width, main_extent.Height, 1), *destination, 0, 0, MTL::Origin(0, 0, 0));
        };
        if (const auto words = viewport.Rays->UpdateCameraMedia(ray_view, shading_changed)) {
            const auto media = chain.BeginCompute("RayCameraMedia", MTL::StageAccelerationStructure | MTL::StageDispatch);
            encode::BindScene(media, slots, buffers, viewport, ubo_offset);
            pbr->CameraMedia->Bind(media);
            // Upload storage is private to this dispatch, including other shutter samples.
            if (words == 1) chain.Cmd.SetBytes(0u, 1);
            else chain.Cmd.SetBytes(BytesOf(std::vector<uint32_t>(words)), 1);
            viewport.Rays->Bind(chain.Cmd, hit_instances);
            media->dispatchThreads({1, 1, 1}, {1, 1, 1});
        }
        if (!usage.BlendedTransmission) rt.FilmLayer.reset();
        const auto draw_visibility_layer = [&](const RenderTargets::RayTracingResourcesT::VisibilityLayer &layer, const mtl::RenderPipeline &pipeline, std::string_view name, uint32_t offset) {
            const std::array colors{mtl::ClearColor(*layer.Visibility, MTL::ClearColor{double(UINT32_MAX), 0, 0, 0})};
            const auto pass = mtl::MakePassDescriptor(colors, mtl::ClearDepth(*layer.Depth));
            const auto visible = encode::BeginScenePass(chain, pass.get(), name, {{MTL::StageDispatch, MTL::StageMesh}}, layer.Visibility.Extent, slots, buffers, viewport, offset);
            pipeline.Bind(visible);
            for (const auto [route, cull] : VisibilityRoutes) {
                SetCullMode(visible, cull);
                DrawMeshletList(visible, buffers, uint32_t(route), 0u, false, true);
            }
        };
        if (film_layer) {
            if (!rt.FilmLayer) rt.FilmLayer = std::make_unique<RenderTargets::RayTracingResourcesT::VisibilityLayer>(chain.Cmd.Ctx, main_extent);
            draw_visibility_layer(*rt.FilmLayer, main.MeshletVisibilityMotion, "RayFilmVisibility", ubo_offset);
        }
        const auto bind_opaque_layer = [&] {
            const auto &layer = *rt.OpaqueLayer;
            chain.Cmd.SetTexture(*layer.Radiance, 3);
            BindTextures(chain.Cmd, 9, {*layer.Geometry, *layer.Normal, *layer.Identity});
        };
        if (opaque_layer) {
            const auto layer_extent = main_extent.Blocks(std::max(step, 4u));
            if (!rt.OpaqueLayer) rt.OpaqueLayer = std::make_unique<RenderTargets::RayTracingResourcesT::OpaqueLayerT>(chain.Cmd.Ctx, layer_extent);
            const auto &layer = *rt.OpaqueLayer;
            const auto extent = layer.Visibility.Extent;
            const uint32_t layer_offset = ubo_offset + GpuBuffers::ViewUboStride();
            auto &layer_view = view_at(layer_offset);
            layer_view = ray_view;
            layer_view.ViewportSize = {float(extent.Width), float(extent.Height)};
            draw_visibility_layer(layer, main.MeshletVisibilityLayer, "RayOpaqueVisibility", layer_offset);
            const auto shade = chain.BeginCompute("RayOpaqueLighting", MTL::StageFragment | MTL::StageAccelerationStructure);
            encode::BindScene(shade, slots, buffers, viewport, layer_offset);
            pbr->OpaqueLayer->Bind(shade);
            viewport.Rays->Bind(chain.Cmd, hit_instances);
            BindTextures(chain.Cmd, 0, {*layer.Visibility, *targets.Screen->VisibilityImage});
            chain.Cmd.SetTexture(*layer.Depth, 20);
            bind_opaque_layer();
            const RayLightingPushConstants layer_pc{visibility_pc, clip_to_world};
            shade.Cmd->SetBytes(layer_pc, BufferIndex_PushConstants);
            shade->dispatchThreads({extent.Width, extent.Height, 1}, ThreadgroupSize::Tile8);
        }
        if (samples > 1u) {
            if (!rt.SampleBase) rt.SampleBase = mtl::CreateTexture2D(chain.Cmd.Ctx, mtl::Format::HdrColor, main_extent, MTL::TextureUsageShaderRead);
            copy_image(MTL::StageDispatch | MTL::StageFragment, targets.Screen->SceneColorImage, rt.SampleBase);
        }
        const auto glass_direct = [&] {
            if (HasFeature(pbr_features, PbrFeature::SceneLights) && (ray_view.LightCount || ray_view.MeshLightCount)) return true;
            if (canonical.MaterialSlot == r.Resources.get<const MaterialRecords>().Slot) return usage.GlassDirect;
            // A captured shutter sample can have different material values.
            const auto records = PatternRecords(patterns);
            for (size_t i = 0; i < materials.size(); ++i)
                if (NeedsGlassLighting(materials[i], i < records.size() ? records[i].Inputs : 0)) return true;
            return false;
        };
        const uint32_t lobes = ray_lobes + uint32_t(ray_glass && glass_direct());
        const auto tiles = RayTileOffset(main_extent.Width, main_extent.Height);
        const auto diffuse_tiles = !ray_glass && ray_lobes == 2u ? RayTileEnd(main_extent.Width, main_extent.Height) : 0u;
        // Reuse queue storage for one deformed surface per pixel between shading and accumulation.
        const auto queue_bytes = std::max(uint64_t(rt.RayCapacity) * ray_lobes * sizeof(RayLightingSample), viewport.Rays->HasDeformationHistory() ? uint64_t(main_extent.Width) * main_extent.Height * sizeof(RayDeformedSurface) : 0u);
        if (!rt.RayQueue || rt.RayQueue.Length() != queue_bytes) rt.RayQueue = mtl::ResidentBuffer{chain.Cmd.Ctx, queue_bytes};
        const auto gi_step = uint32_t(settings.RayTracing.FastGiResolution);
        if (ray_view.RayFastGI) {
            if (!rt.FastGI || rt.FastGI->Radiance.Extent != main_extent.Blocks(gi_step))
                rt.FastGI = std::make_unique<RenderTargets::RayTracingResourcesT::FastGiT>(chain.Cmd.Ctx, main_extent, gi_step);
        } else rt.FastGI.reset();
        rt.Sampled = true;
        for (uint32_t sample = 0; sample < samples; ++sample) {
            if (sample) {
                copy_image(MTL::StageDispatch | MTL::StageBlit, rt.SampleBase, targets.Screen->SceneColorImage);
            }
            // Later samples reuse geometry produced at this frame's jittered projection.
            const mat4 previous_view_proj = sample ? current_view_proj : rt.PreviousViewProj;
            const auto &previous = rt.History[rt.HistoryIndex];
            const auto &next = rt.History[rt.HistoryIndex ^ 1u];
            const auto trace = chain.BeginCompute("RayDirect", MTL::StageAccelerationStructure | MTL::StageFragment | MTL::StageDispatch | MTL::StageBlit);
            encode::BindScene(trace, slots, buffers, viewport, ubo_offset);
            viewport.Rays->Bind(chain.Cmd, hit_instances);
            trace.Cmd->SetBuffer(*rt.Work, 0, 9);
            BindTextures(chain.Cmd, 0, {*targets.Screen->VisibilityImage, *targets.Screen->SceneColorImage, *rt.Radiance, *rt.Guide, *next.MaterialValidity});
            BindTextures(chain.Cmd, 10, {*rt.ReflectionWeight, *rt.TransmissionWeight});
            BindTextures(chain.Cmd, 16, {*rt.ClosureNormal, *next.Geometry, *next.Normal});
            BindTextures(chain.Cmd, 20, {*targets.Screen->VisibilityDepth, *(rt.GlassShape ? rt.GlassShape : rt.ClosureNormal)});
            if (HasFeature(pbr_features, PbrFeature::MeshLights)) chain.Cmd.SetTexture(*(rt.FastGI ? rt.FastGI->RadianceMips[0] : rt.SpatialInfo), 9);
            // Each kernel reads the extra lobes' weights at its own slots.
            const auto bind_extra_lobes = [&](uint32_t coat, uint32_t diffuse_transmission, uint32_t sheen) {
                if (rt.CoatWeight) BindTextures(chain.Cmd, coat, {*rt.CoatWeight, *rt.CoatNormal});
                if (rt.DiffuseTransmissionWeight) chain.Cmd.SetTexture(*rt.DiffuseTransmissionWeight, diffuse_transmission);
                if (rt.SheenWeight) chain.Cmd.SetTexture(*rt.SheenWeight, sheen);
            };
            bind_extra_lobes(5, 7, 8);
            const RayLightingPushConstants ray_pc{visibility_pc, clip_to_world, sample, uint32_t(denoise), previous_view_proj, uint32_t(denoise && (sample || history_valid)), uint32_t(sample == 0 && object_motion), Inverse(previous_view_proj), 0u, uint32_t(opaque_layer), uint32_t(quincunx_glass), diffuse_tiles, gi_step};
            trace.Cmd->SetBytes(ray_pc, BufferIndex_PushConstants);
            if (pbr->PreparePrimary) {
                main.RayReset.Bind(trace);
                trace->dispatchThreads({1, 1, 1}, {1, 1, 1});
                mtl::ComputeBarrier(trace);
                pbr->PreparePrimary->Bind(trace);
                trace->dispatchThreads({main_extent.Width, main_extent.Height, 1}, ThreadgroupSize::Tile8);
                mtl::ComputeBarrier(trace);
                main.RayDispatch.Bind(trace);
                trace->dispatchThreads({1, 1, 1}, {1, 1, 1});
                mtl::ComputeBarrier(trace);
                pbr->RayDirect->Bind(trace);
                trace->dispatchThreadgroups(rt.Work.Address() + sizeof(uint32_t), {64, 1, 1});
                mtl::ComputeBarrier(trace);
                main.RayReset.Bind(trace);
                trace->dispatchThreads({1, 1, 1}, {1, 1, 1});
            } else {
                const bool filter_shadows = pbr->RayDirectFiltered && history_valid && scene_changed;
                (filter_shadows ? pbr->RayDirectFiltered : pbr->RayDirect)->Bind(trace);
                trace->dispatchThreads({main_extent.Width, main_extent.Height, 1}, ThreadgroupSize::Tile8);
            }
            if (ray_glass) {
                const auto weights = chain.BeginCompute("RayGlassWeights", MTL::StageDispatch);
                pbr->GlassWeights->Bind(weights);
                weights->dispatchThreads({main_extent.Width, main_extent.Height, 1}, ThreadgroupSize::Tile8);
            }
            const auto classify = chain.BeginCompute("RayClassify", MTL::StageDispatch);
            main.RayClassify.Bind(classify);
            classify.Cmd->SetTexture(*rt.Guide, 1);
            classify.Cmd->SetTexture(*targets.Screen->VisibilityDepth, 3);
            classify.Cmd->SetBuffer(*rt.Work, 0, 9);
            auto queue_pc = ray_pc;
            queue_pc.RayCapacity = rt.RayCapacity;
            classify.Cmd->SetBytes(queue_pc, BufferIndex_PushConstants);
            BindTextures(chain.Cmd, 4, {*next.Radiance, *next.Moments, *next.Transmission, *next.TransmissionMoments});
            classify->dispatchThreads({main_extent.Width, main_extent.Height, 1}, ThreadgroupSize::Tile8);
            mtl::ComputeBarrier(classify);
            main.RayDispatch.Bind(classify);
            classify->dispatchThreads({1, 1, 1}, {1, 1, 1});
            const auto indirect = chain.BeginCompute(pbr->Special ? "RaySpecial" : "RayGenerate", MTL::StageDispatch);
            if (opaque_layer) bind_opaque_layer();
            BindTextures(chain.Cmd, 4, {*rt.Hit, *rt.RayData, *rt.Incident, *rt.Transmission, *rt.TransmissionHit});
            BindTextures(chain.Cmd, 12, {*rt.TransmissionRayData, *rt.TransmissionIncident, *rt.GlassDirect});
            BindTextures(chain.Cmd, 16, {*rt.Feedback, *previous.Geometry, *previous.Normal, *previous.MaterialValidity});
            if (pbr->Special) {
                if (HasFeature(pbr_features, PbrFeature::Matte)) chain.Cmd.SetTexture(*targets.Screen->SceneColorImage, 21);
                pbr->Special->Bind(indirect);
                indirect->dispatchThreadgroups(rt.Work.Address() + sizeof(uint32_t), {64, 1, 1});
            }
            indirect.Cmd->SetBuffer(*rt.RayQueue, 0, 11);
            const uint32_t staged_samples = denoise ? 1u : ray_view.RaySamples;
            for (uint32_t staged_sample = 0; staged_sample < staged_samples; ++staged_sample) {
                auto staged_pc = ray_pc;
                staged_pc.StagedSample = staged_sample;
                const auto generate = staged_sample == 0u && !pbr->Special ? indirect : chain.BeginCompute("RayGenerate", MTL::StageDispatch);
                generate.Cmd->SetBytes(staged_pc, BufferIndex_PushConstants);
                // Read diffuse ray weight from the radiance slot during generation and restore the binding during shading.
                BindTextures(chain.Cmd, 2, {*rt.TransmissionWeight, *rt.ReflectionWeight});
                chain.Cmd.SetTexture(*rt.ClosureNormal, 21);
                bind_extra_lobes(9, 11, 20);
                pbr->Generate->Bind(generate);
                generate->dispatchThreadgroups(rt.Work.Address() + sizeof(uint32_t), {64, 1, 1});
                const auto shade = chain.BeginCompute("RayShade", MTL::StageDispatch);
                chain.Cmd.SetTexture(*rt.Radiance, 2);
                if (opaque_layer) bind_opaque_layer();
                if (pattern_targets) {
                    shade.Cmd->SetBuffer(**pattern_targets->Hits, 0, BufferIndex_PatternHits);
                    shade.Cmd->SetBuffer(*rt.RayQueue, 0, BufferIndex_PatternQueue);
                }
                (opaque_layer ? pbr->ShadeOpaque : pbr->Shade)->Bind(shade);
                shade->dispatchThreadgroups(rt.Work.Address() + sizeof(uint32_t), {64, ray_lobes, 1});
                // Resume first-hit shading after the hit driver writes computed inputs.
                if (pattern_targets) {
                    const auto &passes = gpu.get<const PatternPasses>();
                    const auto hits_arguments = pattern_targets->Hits->Address() + sizeof(uint32_t);
                    mtl::ComputeBarrier(shade);
                    passes.HitArguments.Bind(shade);
                    shade->dispatchThreads({1, 1, 1}, {1, 1, 1});
                    mtl::ComputeBarrier(shade);
                    mtl::Bind(shade, passes.HitDriver, BufferIndex_PatternPrograms);
                    shade->dispatchThreadgroups(hits_arguments, {64, 1, 1});
                    mtl::ComputeBarrier(shade);
                    (opaque_layer ? pbr->ShadeOpaqueResume : pbr->ShadeResume)->Bind(shade);
                    shade->dispatchThreadgroups(hits_arguments, {64, 1, 1});
                }
            }
            if (sample == 0 && history_valid && object_motion && viewport.Rays->HasDeformationHistory()) {
                // Reuse the queue until ray generation for the next sample.
                const auto deformation = chain.BeginCompute("RayDeformation", MTL::StageDispatch);
                main.RayDeformation.Bind(deformation);
                deformation.Cmd->SetBytes(visibility_pc, 1);
                viewport.Rays->BindPreviousPositions(chain.Cmd);
                deformation->dispatchThreads({main_extent.Width, main_extent.Height, 1}, ThreadgroupSize::Tile8);
            }
            rt.HistoryIndex ^= 1u;
            // For a single lobe reuse the traced texture for filtered radiance after reconstruction and the first history for prior radiance.
            const bool reuse_radiance = ray_lobes == 1u;
            const auto &previous_radiance = reuse_radiance ? rt.History[0].Radiance : previous.Radiance;
            const auto &filtered_radiance = reuse_radiance ? rt.Radiance : next.Radiance;
            for (uint32_t lobe = 0; lobe < lobes; ++lobe) {
                const auto &radiance = lobe ? rt.Transmission : rt.Radiance;
                const auto &filtered = lobe ? next.Transmission : filtered_radiance;
                const auto &moments = lobe ? next.TransmissionMoments : next.Moments;
                const RayReconstructPushConstants reconstruction{
                    .ClipToWorld = clip_to_world,
                    .Denoise = uint32_t(denoise && lobe < 2u),
                    .Step = step,
                    .Frame = ray_view.RayFrame + sample,
                    .HistoryValid = ray_pc.HistoryValid,
                    .Moving = uint32_t(sample == 0),
                    .PreviousViewProj = previous_view_proj,
                    .Visibility = visibility_pc,
                    .Lobe = lobe,
                    .ApplyMotion = ray_pc.ApplyMotion,
                    .PreviousClipToWorld = ray_pc.PreviousClipToWorld,
                    .FastGI = ray_view.RayFastGI,
                    .Reflections = ray_view.RayReflections,
                    .MaxRoughness = ray_view.RayMaxRoughness,
                    .QuincunxGlass = uint32_t(quincunx_glass),
                    .SplitTiles = uint32_t(diffuse_tiles != 0u),
                };
                const auto compute = chain.BeginCompute("RayReconstruct", MTL::StageDispatch);
                const bool diffuse_list = lobe == 1u && diffuse_tiles != 0u;
                const auto dispatch = rt.Work.Address() + (diffuse_list ? diffuse_tiles : 5u) * sizeof(uint32_t);
                compute.Cmd->SetBuffer(*rt.Work, (diffuse_list ? diffuse_tiles + 3u : tiles) * sizeof(uint32_t), 9);
                pbr->Reconstruct->Bind(compute);
                BindTextures(chain.Cmd, 0, {*(lobe == 2u ? rt.GlassDirect : radiance), *rt.Guide, *targets.Screen->VisibilityDepth, *rt.Spatial});
                BindTextures(chain.Cmd, 4, {*(lobe ? rt.TransmissionHit : rt.Hit), *(lobe ? rt.TransmissionRayData : rt.RayData), *(lobe ? rt.TransmissionIncident : rt.Incident)});
                BindTextures(chain.Cmd, 7, {*rt.Radiance, *rt.SpatialInfo, *targets.Screen->VisibilityImage, *(lobe ? rt.TransmissionWeight : rt.ReflectionWeight), *rt.ClosureNormal, *(rt.GlassShape ? rt.GlassShape : rt.ClosureNormal)});
                bind_extra_lobes(13, 16, 17);
                compute.Cmd->SetBytes(reconstruction, 1);
                compute->dispatchThreadgroups(dispatch, ThreadgroupSize::Tile8);
                if (lobe < 2u) {
                    const auto temporal = chain.BeginCompute("RayTemporal", MTL::StageDispatch);
                    main.RayTemporal.Bind(temporal);
                    chain.Cmd.SetTexture(*rt.Spatial, 0);
                    BindTextures(chain.Cmd, 3, {*rt.SpatialInfo, *(lobe ? previous.Transmission : previous_radiance), *previous.MaterialValidity, *(lobe ? previous.TransmissionMoments : previous.Moments), *filtered});
                    chain.Cmd.SetTexture(*moments, 9);
                    BindTextures(chain.Cmd, 11, {*next.Geometry, *previous.Geometry, *previous.Normal});
                    temporal->dispatchThreadgroups(dispatch, ThreadgroupSize::Tile8);
                }
                {
                    const auto bilateral = chain.BeginCompute("RayBilateral", MTL::StageDispatch);
                    main.RayBilateral.Bind(bilateral);
                    bilateral.Cmd->SetTexture(*(lobe == 2u ? rt.Spatial : filtered), 0);
                    bilateral.Cmd->SetTexture(*moments, 6);
                    bilateral.Cmd->SetTexture(*targets.Screen->SceneColorImage, 3);
                    bilateral->dispatchThreadgroups(dispatch, ThreadgroupSize::Tile8);
                }
            }
            if (reuse_radiance) std::swap(rt.Radiance, rt.History[0].Radiance);
            if (ray_view.RayFastGI) {
                auto world_to_view = numeric::ToMat4(ray_view.ViewRotation);
                world_to_view[3] = vec4{-(ray_view.ViewRotation * ray_view.CameraPosition), 1};
                const mat4 projection = current_view_proj * Inverse(world_to_view);
                const float radius = Length(vec2{2.f / (projection[0].x * main_extent.Width), 2.f / (projection[1].y * main_extent.Height)});
                const FastGiPushConstants gi_pc{clip_to_world, previous_view_proj, ray_pc.PreviousClipToWorld, projection, Inverse(projection), world_to_view, gi_step, ray_view.RayFrame + sample, ray_pc.HistoryValid, ray_pc.ApplyMotion, radius};
                RecordFastGi(chain, main, rt, *targets.Screen, previous, next, gi_pc);
            }
            if (denoise) copy_image(MTL::StageDispatch, targets.Screen->SceneColorImage, rt.Feedback);
            if (jitter_splats) {
                if (composite_splats) blend_front();
                else WeighScene(r, chain, viewport, ubo_offset, draw_splats ? splats->Front : splats->Shown(), show_rendered);
            }
            if (denoise) {
                const auto accumulate = chain.BeginCompute("RayAccumulate", MTL::StageDispatch | MTL::StageBlit | MTL::StageFragment);
                const bool reproject_film = sample == 0 && history_valid && scene_changed;
                (reproject_film ? (film_layer ? main.RayFilmReprojectLayer : main.RayFilmReproject) : main.RayAccumulate).Bind(accumulate);
                // Overwrite each guide pixel with film after reprojection reads it.
                BindTextures(chain.Cmd, 0, {*targets.Screen->SceneColorImage, *rt.Film, *rt.Spatial, *rt.Guide});
                const auto film = RayFilmFilter(film_jitter, rt.FilmWeight);
                if (reproject_film) {
                    if (film_layer) {
                        encode::BindScene(accumulate, slots, buffers, viewport, ubo_offset);
                        BindTextures(chain.Cmd, 11, {*rt.FilmLayer->Visibility, *rt.FilmLayer->Depth});
                        if (viewport.Rays->HasDeformationHistory()) viewport.Rays->BindPreviousPositions(chain.Cmd);
                        else accumulate.Cmd->SetBuffer(*rt.RayQueue, 0, 12);
                    }
                    accumulate.Cmd->SetBytes(RayFilmReprojectPushConstants{film, camera_view_proj, rt.PreviousCameraProj, rt.PreviousViewProj, clip_to_world, Inverse(rt.PreviousViewProj), uint32_t(object_motion), visibility_pc, uint32_t(viewport.Rays->HasDeformationHistory()), uint32_t(ray_glass || usage.BlendedTransmission)}, 1);
                    BindTextures(chain.Cmd, 4, {*next.Geometry, *previous.Geometry, *next.Normal, *previous.Normal, *targets.Screen->VisibilityDepth, *next.MaterialValidity, *previous.MaterialValidity});
                } else accumulate.Cmd->SetBytes(film, 1);
                rt.FilmWeight += film.Weight;
                accumulate->dispatchThreads({main_extent.Width, main_extent.Height, 1}, ThreadgroupSize::Tile8);
                std::swap(rt.Guide, rt.Film);
                copy_image(MTL::StageDispatch, rt.Spatial, targets.Screen->SceneColorImage);
                if (jitter_splats && !composite_splats) UnweighScene(r, chain, viewport);
            }
        }
        rt.PreviousViewProj = current_view_proj;
        rt.PreviousCameraProj = camera_view_proj;
        if (denoise) rt.Frames += samples;
    }
    if (volumes && (shadow || trace_surface)) {
        resume_scene("VolumePass", MTL::StageDispatch | MTL::StageBlit);
        CompositeVolumes(r, encoder, *volumes);
    }
    if (separate_splats) {
        if (composite_splats) {
            if (draw_scene && !jitter_splats) blend_front();
        } else if (phase == RenderPhase::BlurResolve) UnweighScene(r, chain, viewport);
        else if (phase == RenderPhase::BlurFast) blend_front();
    }

    if (ray_tracing && draw_scene) viewport.Rays->CapturePositions(chain, buffers);

    const bool meshlet_edit_overlay_drawn = show_overlays &&
        buffers.FlagWork(uint32_t(MeshletInstanceFlag::EditOverlay)).Meshlets > 0;
    const bool any_volume = UsesOfVolumes(r).Grids;
    const bool overlay_jobs = show_overlays && buffers.OverlayJobs.UsedSize > 0u &&
        (settings.Overlays.Extras || settings.Selection.BoundingBoxes || settings.Selection.TetWireframe || any_volume);
    const bool volume_bricks = show_overlays && any_volume && settings.Volumes.Boxes == VolumeBoxes::Bricks;
    const bool draw_origins = show_overlays && settings.Overlays.Origins && (!r.view<const Selected>().empty() || !r.view<const Active>().empty());
    const bool overlay_pass_needed = has_silhouette ||
        (show_overlays && settings.Overlays.Grid) ||
        meshlet_edit_overlay_drawn || element_overlay_meshlets > 0u || vertex_overlays || wire_meshlets ||
        overlay_jobs || volume_bricks ||
        normal_meshlets > 0u || bone_meshlets > 0u || draw_origins;
    if (ubo_offset != canonical_ubo_offset) {
        ubo_offset = canonical_ubo_offset;
        if (film_jitter != vec2{}) {
            // Restore unjittered visibility and depth for overlays and fast motion blur after jittered ray tracing.
            if ((draw_overlays && overlay_pass_needed) || phase == RenderPhase::BlurFast) {
                if (cull_scene_meshlets) record_cull(InvalidSlot);
                if (need_visibility || overlay_scene_depth) RecordMeshletVisibilityPass(chain, slots, pipelines, viewport, buffers, real_transmission, ray_blends, ubo_offset, {});
                if (cull_scene_meshlets && has_splats && (has_silhouette || phase == RenderPhase::BlurFast)) list_splats(InvalidSlot);
                if (splats && phase == RenderPhase::BlurFast) DrawSplats(r, chain, viewport, ubo_offset, splat_use);
                if (has_silhouette) RecordSilhouetteDepthPass(r, chain, slots, pipelines, viewport, buffers, ubo_offset);
                // Cull edit and vertex overlays against the unjittered depth pyramid.
                if (build_pyramid && !overlays_through && !xray && (meshlet_edit_overlay_drawn || vertex_overlays)) record_pyramid();
            }
            targets.Screen->DepthPyramidValid = false;
        }
    }

    if (draw_overlays && output_mask) {
        if ((output_mask & SurfacePlanes) && (!need_visibility || transparent || real_transmission || ray_blends || film_jitter != vec2{})) {
            if (film_jitter != vec2{} && cull_scene_meshlets) record_cull(InvalidSlot);
            sharp_visibility();
        }
        extract();
    }
    if (!draw_overlays) {
        if (ray_tracing && targets.RayTracing) targets.RayTracing->Frames = 0;
        refinement.Frames = 0;
        if (separate_splats && !composite_splats) WeighScene(r, chain, viewport, ubo_offset, splats->Front, show_rendered);
        const std::array colors{
            phase == RenderPhase::BlurAccumulateFirst ? mtl::ClearColor(*targets.MotionBlur->OutputImage) : mtl::LoadColor(*targets.MotionBlur->OutputImage)
        };
        const auto pass = mtl::MakePassDescriptor(colors);
        encoder = encode::BeginScenePass(chain, pass.get(), "BlurAccumulate", {{MTL::StageFragment | MTL::StageDispatch | MTL::StageBlit, MTL::StageFragment}}, main_extent, slots, buffers, viewport, ubo_offset);
        main.MotionBlurAccumulate.Bind(encoder);
        const MotionBlurAccumulatePushConstants accum_pc{.SceneSamplerSlot = samplers.SceneColor, .Weight = float(sample_weight)};
        encode::SetPushConstants(encoder, accum_pc);
        draw_quad();
        return;
    }

    if (wire_meshlets) {
        buffers.WireCoverageBuffer.SetCount<uint32_t>(main_extent.Width * main_extent.Height);
        { // Four independent 8-bit coverage maxima share one word.
            const auto blit = chain.BeginBlit(MTL::StageDispatch);
            blit->fillBuffer(*buffers.WireCoverageBuffer, NS::Range::Make(0, buffers.WireCoverageBuffer.UsedSize), 0);
        }
        // Atomic accumulation by canonical edge owners allows unordered threadgroups.
        const auto wire = chain.BeginCompute("WireRaster", MTL::StageBlit | MTL::StageFragment);
        encode::BindCompute(wire, pipelines.WireRaster, slots, buffers, viewport, ubo_offset);
        WireRasterPushConstants wire_pc{
            .Meshlet = encode::MeshletDrawPc(
                buffers, buffers.SceneCull,
                uint32_t(MeshletRoute::Wire), wire_flag,
                false, InvalidSlot
            ),
            .CoverageSlot = buffers.WireCoverageBuffer.Slot,
        };
        for (uint32_t chunk = 0; chunk < buffers.SceneCull.ChunkCount; ++chunk) {
            wire_pc.Meshlet.VisibleOffset = chunk * GpuBuffers::MeshletDispatchChunkSize;
            encode::SetPushConstants(wire, wire_pc);
            const auto args_offset = (uint32_t(MeshletRoute::Wire) * buffers.SceneCull.ChunkCount + chunk) *
                sizeof(MeshDispatchArgs);
            wire->dispatchThreadgroups((*buffers.SceneCull.DispatchArgs)->gpuAddress() + args_offset, MTL::Size(160, 1, 1));
        }
    }
    if (overlay_jobs) RecordOverlayJobCull(chain, slots, pipelines, buffers, viewport, false, ubo_offset);
    const uint32_t overlay_pyramid = show_fill && !overlays_through && !xray &&
            phase == RenderPhase::Full && cull_scene_meshlets ?
        samplers.DepthPyramid :
        InvalidSlot;
    if (meshlet_edit_overlay_drawn) {
        RecordMeshletCull(chain, slots, pipelines, buffers, viewport, {
                                                                          .Mode = MeshletRouteMode::Visibility,
                                                                          .RequiredInstanceFlags = uint32_t(MeshletInstanceFlag::EditOverlay),
                                                                          .RouteMask = 1u << uint32_t(MeshletRoute::EditOverlay),
                                                                          .UboOffset = ubo_offset,
                                                                          .PyramidSamplerSlot = overlay_pyramid,
                                                                          .ExactEditGeometry = true,
                                                                          .MinEditOverlayDiameterPixels = MinEditOverlayDiameterPixels,
                                                                          .EditOverlayHasSharpEdges = buffers.SharpEditMeshes > 0u,
                                                                          .EditOutput = true,
                                                                      });
    }

    // Overlays and motion vectors see opaque enough splats as a surface.
    if (splats && splats->Distance && ((overlay_pass_needed && overlay_scene_depth) || phase == RenderPhase::BlurFast)) CoverSplats(r, chain, viewport, ubo_offset, bool(splats->Ids));

    if (overlay_pass_needed) {
        const std::array overlay_colors{
            has_silhouette ? mtl::DiscardColor(*targets.Screen->OverlayColorImage) : mtl::ClearColor(*targets.Screen->OverlayColorImage),
        };
        // Reject hidden overlays early against scene and outline depth before testing scene depth in each overlay shader.
        const auto overlay_depth = has_silhouette ? mtl::DepthAttachment{*targets.Screen->ScratchDepth, MTL::LoadActionDontCare, MTL::StoreActionDontCare} :
            overlays_through                      ? ScratchDepth(*targets.Screen) :
                                                    mtl::LoadDepth(*targets.Screen->VisibilityDepth);
        const auto overlay_pass = mtl::MakePassDescriptor(overlay_colors, overlay_depth);
        encoder = encode::BeginScenePass(chain, overlay_pass.get(), "OverlayPass", {{MTL::StageDispatch, MTL::StageVertex | MTL::StageMesh | MTL::StageFragment}, {MTL::StageFragment, MTL::StageFragment}}, main_extent, slots, buffers, viewport, ubo_offset);

        if (has_silhouette) {
            main.SilhouetteEdgeColor.Bind(encoder);
            const auto active_entity = FindActiveEntity(r, scene);
            const auto active_bone = FindActiveBone(r);
            const bool armature_mode = FindArmatureObject(r, active_entity) != state::Null;
            uint32_t active_object_id = 0;
            if (armature_mode && active_bone != state::Null) {
                if (r.all_of<RenderInstance>(active_bone)) active_object_id = ObjectId(active_bone);
            } else if (!is_edit_mode && active_entity != state::Null && r.all_of<RenderInstance>(active_entity)) {
                active_object_id = ObjectId(active_entity);
            }
            encode::SetPushConstants(encoder, SilhouetteEdgeColorPushConstants{
                                                  r.Resources.get<const FrameState>().GizmoActive && interaction_mode == InteractionMode::Object,
                                                  samplers.Silhouette,
                                                  active_object_id,
                                                  overlays_through ? InvalidSlot : samplers.SceneDepth,
                                              });
            draw_quad();
        }

        if (show_overlays && settings.Overlays.Grid) {
            main.Grid.Bind(encoder);
            encoder->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(9));
        }

        const auto draw_meshlet_overlay = [&](
                                              const mtl::RenderPipeline &pipeline, MeshletRoute route, MeshletInstanceFlag flag,
                                              uint32_t threads, uint32_t corner = 0u,
                                              const MeshletCullOutput *cull = nullptr
                                          ) {
            pipeline.Bind(encoder);
            DrawMeshletList(
                encoder, buffers,
                uint32_t(route), uint32_t(flag), false, false, threads, corner, cull
            );
        };

        if (meshlet_edit_overlay_drawn) {
            const auto &edit_edges = buffers.SharpEditMeshes > 0u ? main.MeshletEditEdges : main.MeshletEditSmoothEdges;
            for (uint32_t corner = 0u; corner < 3u; ++corner) {
                draw_meshlet_overlay(
                    edit_edges, MeshletRoute::EditOverlay, MeshletInstanceFlag::EditOverlay,
                    160u, corner, &buffers.EditCull
                );
            }
        }
        if (element_overlay_meshlets > 0u) {
            for (uint32_t corner = 0u; corner < 3u; ++corner) {
                draw_meshlet_overlay(
                    main.MeshletEditSmoothEdges, MeshletRoute::Overlay,
                    MeshletInstanceFlag::EdgeOverlay, 160u, corner
                );
            }
        }
        if (wire_meshlets) {
            main.WireResolve.Bind(encoder);
            encode::SetPushConstants(encoder, WireResolvePushConstants{buffers.WireCoverageBuffer.Slot});
            draw_quad();
        }
        if (overlay_jobs) {
            main.OverlayJobLines.Bind(encoder);
            DrawOverlayJobs(encoder, buffers, meshes);
        }
        if (volume_bricks) DrawVolumeBricks(r, encoder, instance_states);

        if (normal_meshlets > 0u) draw_meshlet_overlay(main.FaceNormalMesh, MeshletRoute::Overlay, MeshletInstanceFlag::FaceNormal, 64u);
        const auto &surfaces = viewport.Surfaces;
        if (show_overlays && surfaces && surfaces->Fixed && surfaces->Indicators.UsedSize) {
            main.VertexNormalMesh.Bind(encoder);
            for (const auto &[mesh, draw] : surfaces->Draws) {
                if (!draw.Meshlets.Count) continue;
                const auto flags = meshes.Render().MeshRecords.Get({draw.Input->StoreId, 1u})[0].Display.Flags;
                const auto emit = [&](Range range, bool faces) {
                    if (!(flags & uint32_t(faces ? MeshletInstanceFlag::FaceNormal : MeshletInstanceFlag::VertexNormal))) return;
                    constexpr uint32_t lanes = MeshElementBlockSize / VertexBlockGroups;
                    for (uint32_t i = 0; i < range.Count; i += lanes * GpuBuffers::MeshletDispatchChunkSize) {
                        const auto count = std::min(lanes * GpuBuffers::MeshletDispatchChunkSize, range.Count - i);
                        for (const auto slot : draw.Slots) {
                            encode::SetMeshPushConstants(encoder, VertexBlockPushConstants{.Instance = slot, .Indicators = {surfaces->Indicators.Slot, range.Offset + i}, .IndicatorCount = count, .FaceIndicators = faces});
                            encoder->drawMeshThreadgroups(MTL::Size(TileCount(count, lanes), 1, 1), MTL::Size(1, 1, 1), MTL::Size(lanes, 1, 1));
                        }
                    }
                };
                emit(draw.FaceNormals, true);
                emit(draw.VertexNormals, false);
            }
        }
        if (vertex_overlays) {
            const auto &primaries = r.get<const EditPrimaries>(state::Document).Drawn;
            const auto shows = [&](VertexOverlay kind, state::Entity mesh_entity) {
                switch (kind) {
                    case VertexOverlay::Normals: return show_overlays && settings.Selection.VertexNormals;
                    case VertexOverlay::EditPoints:
                    case VertexOverlay::SoundPoints: return show_overlays;
                    case VertexOverlay::Points: return !show_rendered || RecordOf(r, mesh_entity).PrimitiveMaterials.Count == 0u;
                }
                return false;
            };
            const auto draw_vertex_overlays = [&](const mtl::RenderPipeline &pipeline, VertexOverlay kind) {
                bool bound = false;
                const auto draw = [&](state::Entity mesh_entity, uint32_t slot) {
                    if (!std::exchange(bound, true)) pipeline.Bind(encoder);
                    DrawVertexBlocks(
                        encoder, r, mesh_entity, slot, kind == VertexOverlay::SoundPoints, overlay_pyramid,
                        kind == VertexOverlay::EditPoints ? MinEditOverlayDiameterPixels : 0.0f
                    );
                };
                for (const auto [mesh_entity, overlays] : r.view<const MeshVertexOverlays>().each()) {
                    if (!(overlays.Mask & (1u << uint32_t(kind))) || !shows(kind, mesh_entity)) continue;
                    if (kind == VertexOverlay::Normals && surfaces && surfaces->Depth &&
                        surfaces->Records.Find<MeshRecord>(RecordOf(r, mesh_entity).StoreId)) continue;
                    if (kind == VertexOverlay::EditPoints) {
                        const auto primary = primaries.find(mesh_entity);
                        if (primary != primaries.end()) draw(mesh_entity, r.get<const RenderInstance>(primary->second).BufferIndex);
                    } else if (const auto *models = r.try_get<const ModelsBuffer>(mesh_entity)) {
                        for (uint32_t i = 0u; i < models->InstanceCount; ++i) draw(mesh_entity, models->InstanceRange.Offset + i);
                    }
                }
            };
            draw_vertex_overlays(main.VertexNormalMesh, VertexOverlay::Normals);
            // Selected vertices composite above strokes.
            if (edit_mode == Element::Vertex) draw_vertex_overlays(main.VertexBlockPoints, VertexOverlay::EditPoints);
            draw_vertex_overlays(main.VertexBlockPoints, VertexOverlay::Points);
            draw_vertex_overlays(main.VertexBlockPoints, VertexOverlay::SoundPoints);
        }
        if (bone_meshlets > 0u) {
            const std::array bone_colors{
                mtl::LoadColor(*targets.Screen->OverlayColorImage),
            };
            const auto bone_pass = mtl::MakePassDescriptor(bone_colors, ScratchDepth(*targets.Screen));
            encoder = encode::BeginScenePass(chain, bone_pass.get(), "BoneXRay", {{MTL::StageDispatch, MTL::StageMesh | MTL::StageFragment}, {MTL::StageFragment, MTL::StageFragment}}, main_extent, slots, buffers, viewport, ubo_offset);

            const auto draw_bones = [&](const mtl::RenderPipeline &pipeline, MeshletInstanceFlag flag, uint32_t threads) {
                if (buffers.FlagWork(uint32_t(flag)).Meshlets == 0u) return;
                pipeline.Bind(encoder);
                DrawMeshlets(encoder, buffers, uint32_t(MeshletRoute::Overlay), uint32_t(flag), threads);
            };

            const bool object_wireframe = is_wireframe_mode && interaction_mode == InteractionMode::Object;
            if (!object_wireframe) {
                draw_bones(main.BoneFillMesh, MeshletInstanceFlag::Bone, 24u);
                draw_bones(main.BoneSphereFillMesh, MeshletInstanceFlag::BoneJoint, uint32_t(OverlayDispatch::BoneSphereVertices));
            }
            const bool hide_bone_outlines = !is_wireframe_mode && interaction_mode == InteractionMode::Object &&
                (!show_overlays || !settings.Overlays.OutlineSelected);
            if (!hide_bone_outlines) {
                draw_bones(main.BoneWireMesh, is_wireframe_mode ? MeshletInstanceFlag::Bone : MeshletInstanceFlag::BoneWire, 24u);
                draw_bones(main.BoneSphereWireMesh, is_wireframe_mode ? MeshletInstanceFlag::BoneJoint : MeshletInstanceFlag::BoneJointWire, 64u);
            }
        }
        if (draw_origins) {
            const float scale = float(main_extent.Width) / float(std::max(logical_extent.x, 1u));
            main.ObjectOrigins.Bind(encoder);
            encode::SetPushConstants(encoder, ObjectOriginPushConstants{
                                                  .InstanceMapSlot = buffers.GpuInstanceSlots.Slot,
                                                  .RadiusPx = 4.f * scale,
                                                  .OutlinePx = scale,
                                              });
            encoder->drawPrimitives(MTL::PrimitiveTypeTriangleStrip, NS::UInteger(0), NS::UInteger(4), NS::UInteger(buffers.GpuInstanceSlots.Count<uint32_t>()));
        }
    }

    if (phase == RenderPhase::BlurFast) {
        // Refraction and overlays have finished reading opaque visibility.
        if (real_transmission && meshlet_fill) {
            const std::array colors{mtl::LoadColor(*targets.Screen->VisibilityImage)};
            const auto pass = mtl::MakePassDescriptor(colors, mtl::LoadDepth(*targets.Screen->VisibilityDepth));
            const auto visibility = encode::BeginScenePass(chain, pass.get(), "BlurTransmissionVisibility", {{MTL::StageFragment, MTL::StageFragment}}, main_extent, slots, buffers, viewport, ubo_offset);
            main.MeshletVisibilityCoverage.Bind(visibility);
            SetCullMode(visibility, MTL::CullModeNone);
            DrawMeshletList(visibility, buffers, uint32_t(MeshletRoute::Transmission), 0u, false, true);
        }
        RecordMotionBlurPostFx(r, viewport, chain, ubo_offset);
    }

    {
        const std::array colors{mtl::ClearColor(*targets.Screen->FinalColorImage, {0, 0, 0, 1})};
        const auto pass = mtl::MakePassDescriptor(colors);
        encoder = encode::BeginScenePass(chain, pass.get(), "Composite", {{MTL::StageFragment | MTL::StageDispatch | MTL::StageBlit, MTL::StageFragment}}, targets.Screen->FinalColorImage.Extent, slots, buffers, viewport, ubo_offset);
        if (separate_splats && !composite_splats && phase != RenderPhase::BlurFast) {
            main.ViewportCompositeSplats.Bind(encoder);
            encoder.Cmd->SetTexture(*splats->Shown(), 0);
        } else main.ViewportComposite.Bind(encoder);
        const uint32_t view_transform = (preview && preview.Source != OutputChannel::Color) || settings.DebugChannel != DebugChannel::None ? 2u : show_rendered ? 1u :
                                                                                                                                                                  0u;
        const uint32_t scene_sampler = phase == RenderPhase::BlurFast ? samplers.MotionBlurOutput : samplers.SceneColor;
        const ViewportCompositePushConstants composite_pc{
            .SceneColorSamplerSlot = scene_sampler,
            .OverlayColorSamplerSlot = samplers.OverlayColor,
            .ViewTransform = view_transform,
            .HasOverlay = overlay_pass_needed,
        };
        encode::SetPushConstants(encoder, composite_pc);
        draw_quad();
    }
}

// Allow one entry per material path plus one for wire and one per overlay flag.
uint64_t SceneCullVisibleBound(const GpuBuffers &buffers, uint64_t meshlets, bool transmission, uint64_t surface_wires) {
    // The scene flag tallies count the cage. A viewport surface can emit many more wire entries.
    uint64_t bound = meshlets * (1u + transmission) + surface_wires;
    for (const auto flag : {MeshletInstanceFlag::Wire, MeshletInstanceFlag::Bone, MeshletInstanceFlag::BoneJoint, MeshletInstanceFlag::FaceNormal, MeshletInstanceFlag::EdgeOverlay}) {
        bound += buffers.FlagWork(uint32_t(flag)).Meshlets;
    }
    return bound;
}

} // namespace

void RecordOverlayJobCull(
    mtl::PassChain &chain, const mtl::BindlessSet &slots, const Pipelines &pipelines,
    GpuBuffers &buffers, const Viewport &viewport, bool extras_only, uint32_t ubo_offset
) {
    const uint32_t job_count = buffers.OverlayJobs.Count<OverlayJob>();
    if (job_count == 0u) return;
    const OverlayJobCullPushConstants pc{
        .JobsSlot = buffers.OverlayJobs.Slot,
        .JobCount = job_count,
        .BlockStateSlot = buffers.OverlayJobBlocks.Slot,
        .VisibleSlot = buffers.VisibleOverlayJobs.Slot,
        .DispatchArgsSlot = buffers.OverlayJobDispatchArgs.Slot,
        .ExtrasOnly = extras_only,
    };
    const auto encoder = chain.BeginCompute("OverlayJobCull", MTL::StageDispatch | MTL::StageFragment);
    encode::BindScene(encoder, slots, buffers, viewport, ubo_offset);
    encode::SetPushConstants(encoder, pc);
    const auto blocks = MTL::Size(
        (job_count + GpuBuffers::OverlayJobBlockSize - 1u) / GpuBuffers::OverlayJobBlockSize, 1, 1
    );
    pipelines.OverlayJobBlockCount.Bind(encoder);
    encoder->dispatchThreadgroups(blocks, ThreadgroupSize::Linear256);
    mtl::ComputeBarrier(encoder);
    pipelines.OverlayJobPrefix.Bind(encoder);
    encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), ThreadgroupSize::Linear256);
    mtl::ComputeBarrier(encoder);
    pipelines.OverlayJobEmit.Bind(encoder);
    encoder->dispatchThreadgroups(blocks, ThreadgroupSize::Linear256);
}

void DrawOverlayJobs(
    mtl::RenderEncoder encoder, const GpuBuffers &buffers, const MeshStore &meshes
) {
    encode::SetMeshPushConstants(encoder, OverlayJobDrawPushConstants{
                                              .JobsSlot = buffers.OverlayJobs.Slot,
                                              .VisibleSlot = buffers.VisibleOverlayJobs.Slot,
                                              .InstanceSlot = buffers.Instances.RecordBuffer.Slot,
                                              .BoundsSlot = buffers.Instances.BoundsBuffer.Slot,
                                              .TetPositionSlot = meshes.Slots().TetPosition,
                                              .TetEdgeIndexSlot = meshes.Slots().TetEdgeIndex,
                                          });
    encoder->drawMeshThreadgroups((*buffers.OverlayJobDispatchArgs)->gpuAddress(), MTL::Size(1, 1, 1), MTL::Size(uint32_t(OverlayDispatch::LineGroupLines) * 2u, 1, 1));
}

// Wait for earlier fragment reads before clearing visibility and depth.
void RecordMeshletVisibilityPass(
    mtl::PassChain &chain, const mtl::BindlessSet &slots, const Pipelines &pipelines, const Viewport &viewport,
    GpuBuffers &buffers, bool transmission, bool blended, uint32_t ubo_offset, std::optional<PixelRect> scissor, bool surface_data
) {
    const auto &main = pipelines.Main;
    const auto &targets = viewport.Targets;
    const std::array colors{
        mtl::ClearColor(*targets.Screen->VisibilityImage, MTL::ClearColor{double(UINT32_MAX), 0, 0, 0})
    };
    const auto pass = mtl::MakePassDescriptor(colors, mtl::ClearDepth(*targets.Screen->VisibilityDepth));
    const auto encoder = encode::BeginScenePass(
        chain, pass.get(), "MeshletVisibility", {{MTL::StageDispatch, MTL::StageMesh | MTL::StageFragment}, {MTL::StageFragment, MTL::StageFragment}},
        targets.Screen->VisibilityImage.Extent, slots, buffers, viewport, ubo_offset
    );
    if (scissor) encoder->setScissorRect({scissor->Origin.x, scissor->Origin.y, scissor->Extent.x, scissor->Extent.y});
    if (buffers.MeshletInstanceCount > 0) {
        const auto &view = *reinterpret_cast<const SceneViewUBO *>(viewport.SceneViewUBO.Contents().data() + ubo_offset);
        const auto &opaque = view.SurfaceMeshes == InvalidSlot ? main.MeshletVisibilityOpaque : main.MeshletVisibilitySurface;
        for (const auto [route, cull] : VisibilityRoutes) {
            (view.ClipPlaneCount || route == MeshletRoute::Coverage ? main.MeshletVisibilityCoverage : opaque).Bind(encoder);
            SetCullMode(encoder, cull);
            DrawMeshletList(encoder, buffers, uint32_t(route), 0u, transmission, true);
        }
        if (blended) {
            main.MeshletVisibilityCoverage.Bind(encoder);
            SetCullMode(encoder, MTL::CullModeNone);
            DrawMeshletList(encoder, buffers, uint32_t(MeshletRoute::Blend), 0u, surface_data ? 2u : uint32_t(transmission), true);
            if (surface_data && transmission) DrawMeshletList(encoder, buffers, uint32_t(MeshletRoute::Transmission), 0u, 2u, true);
        }
    }
    buffers.VisibilityGeneration = buffers.MeshletVisibleGeneration;
}

void RecordMeshletCull(
    mtl::PassChain &chain, const mtl::BindlessSet &slots, const Pipelines &pipelines,
    GpuBuffers &buffers, const Viewport &viewport, MeshletCullConfig config
) {
    auto &output = config.EditOutput ? buffers.EditCull : buffers.SceneCull;
    if (!config.EditOutput) ++buffers.MeshletVisibleGeneration;
    // Read instance bounds and posed geometry after their compute writes.
    const auto encoder = chain.BeginCompute("MeshletCull", MTL::StageDispatch | MTL::StageMesh | MTL::StageFragment);
    const bool transmission = config.Mode == MeshletRouteMode::Transmission;
    auto primary = config.RequiredInstanceFlags == 0u ?
        GpuBuffers::MeshletFlagWork{buffers.LodNodeCount, buffers.MeshletInstanceCount} :
        buffers.FlagWork(config.RequiredInstanceFlags);
    if (viewport.Surfaces) {
        primary.Meshlets += viewport.Surfaces->ExtraMeshlets;
        primary.Nodes += viewport.Surfaces->ExtraNodes;
    }
    buffers.EnsureMeshletVisibilityCapacity(
        output,
        config.EditOutput ? primary.Meshlets : SceneCullVisibleBound(buffers, primary.Meshlets, transmission, viewport.Surfaces ? viewport.Surfaces->ExtraWireMeshlets : 0u),
        primary.Nodes, primary.Meshlets
    );
    const auto pc = [&] {
        auto pc = MakeMeshletCullSlotsPc(buffers, viewport, output);
        pc.InstanceCount = buffers.GpuInstanceSlots.Count<uint32_t>();
        pc.WorkBlockCount = (pc.InstanceCount + GpuBuffers::MeshletCullBlockSize - 1u) / GpuBuffers::MeshletCullBlockSize;
        pc.LodFrontierStateSlot = buffers.LodFrontierStates.Slot;
        pc.RouteMode = uint32_t(config.Mode);
        pc.RequiredInstanceFlags = config.RequiredInstanceFlags;
        pc.RouteMask = config.RouteMask;
        pc.PyramidSamplerSlot = config.PyramidSamplerSlot;
        pc.ExactEditGeometry = config.ExactEditGeometry;
        pc.PickFaces = config.PickFaces;
        pc.MinEditOverlayDiameterPixels = config.MinEditOverlayDiameterPixels;
        pc.EditOverlayHasSharpEdges = config.EditOverlayHasSharpEdges;
        if (config.Scissor.Extent.x) {
            // Map the selection rectangle to clip space with a pixel of slack on each side.
            const auto [origin, extent] = config.Scissor;
            const auto [w, h] = viewport.Targets.Screen->ScratchDepth.Extent;
            const float dx = extent.x + 2.f, dy = extent.y + 2.f;
            pc.Scissor = {w / dx, h / dy, (w - 2.f * origin.x - extent.x) / dx, (2.f * origin.y + extent.y - h) / dy};
        }
        if (config.EditOutput) pc.CoarseCountSlot = InvalidSlot;
        return pc;
    }();
    encode::BindScene(encoder, slots, buffers, viewport, config.UboOffset);
    constexpr uint32_t simd_groups = GpuBuffers::MeshletCullBlockSize / 32u;
    constexpr uint32_t prefix_stride = simd_groups + 1u;
    // Seed every root, then expand one level of nodes at a time and list the meshlets below the last one.
    const uint32_t level_count = std::max(buffers.MeshletLodDepth, viewport.Surfaces ? viewport.Surfaces->Depth : 0u) + 1u;
    for (uint32_t level = 0; level < level_count; ++level) {
        const uint32_t index = level & 1u;
        auto level_pc = pc;
        level_pc.LodFrontierSlot = buffers.LodFrontiers[index].Slot;
        level_pc.LodFrontierAltSlot = buffers.LodFrontiers[index ^ 1u].Slot;
        level_pc.LodFrontierIndex = index;
        level_pc.LodSeedLevel = level == 0u;
        level_pc.LodFinalLevel = level + 1u == level_count;
        encode::SetPushConstants(encoder, level_pc);
        const auto dispatch_level = [&](const mtl::ComputePipeline &pipeline) {
            if (level == 0u && pc.WorkBlockCount == 0u) return;
            pipeline.Bind(encoder);
            SetThreadgroupMemoryLength(encoder, AlignedThreadgroupBytes(2u * prefix_stride * sizeof(uint32_t)), 0);
            if (level == 0u) encoder->dispatchThreadgroups(MTL::Size(pc.WorkBlockCount, 1, 1), MTL::Size(GpuBuffers::MeshletCullBlockSize, 1, 1));
            else encoder->dispatchThreadgroups((*buffers.LodExpandArgs)->gpuAddress() + index * sizeof(MeshDispatchArgs), MTL::Size(GpuBuffers::MeshletCullBlockSize, 1, 1));
        };
        dispatch_level(pipelines.LodFrontierCount);
        mtl::ComputeBarrier(encoder);
        pipelines.LodFrontierPrefix.Bind(encoder);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), ThreadgroupSize::Linear256);
        mtl::ComputeBarrier(encoder);
        dispatch_level(pipelines.LodFrontierEmit);
        mtl::ComputeBarrier(encoder);
    }
    encode::SetPushConstants(encoder, pc);
    RecordMeshletCompaction(encoder, pipelines, buffers);
}

void RecordSilhouetteDepthPass(
    state::Registry &r, mtl::PassChain &chain, const mtl::BindlessSet &slots, const Pipelines &pipelines, const Viewport &viewport,
    GpuBuffers &buffers, uint32_t ubo_offset
) {
    const auto &screen = *viewport.Targets.Screen;
    const std::array colors{mtl::ClearColor(*screen.SilhouetteImage)};
    const auto pass = mtl::MakePassDescriptor(colors, ScratchDepth(screen));
    const auto begin = [&] {
        return encode::BeginScenePass(
            chain, pass.get(), "SilhouetteDepth", {{MTL::StageDispatch, MTL::StageVertex | MTL::StageMesh | MTL::StageFragment}, {MTL::StageFragment, MTL::StageFragment}},
            screen.SilhouetteImage.Extent, slots, buffers, viewport, ubo_offset
        );
    };
    const auto outline_volumes = [&](mtl::RenderEncoder encoder) {
        if (buffers.Splats) OutlineSplats(r, encoder);
        const auto &view = *reinterpret_cast<const SceneViewUBO *>(viewport.SceneViewUBO.Contents().data() + ubo_offset);
        if (view.Volumes.Count) OutlineVolumes(r, encoder, *viewport.Targets.Volumes);
    };
    if (!buffers.MeshletInstanceCount) {
        outline_volumes(begin());
        return;
    }
    const auto &samplers = viewport.Samplers;
    auto decode_pc = encode::VisibilityDecodePc(buffers);
    const auto compute = chain.BeginCompute("SilhouetteCull", MTL::StageFragment);
    const auto &occluders = screen.OutlineOccluderPyramid;
    encode::BindCompute(compute, pipelines.OutlineOccluderSeed, slots, buffers, viewport, ubo_offset);
    compute.Cmd->SetTexture(*screen.VisibilityImage, 0u);
    compute.Cmd->SetTexture(*screen.VisibilityDepth, 1u);
    compute.Cmd->SetTexture(*occluders.Mips[0].View, 2u);
    encode::SetPushConstants(compute, decode_pc);
    const auto blocks = occluders.Mips[0].Extent;
    compute->dispatchThreadgroups(MTL::Size((blocks.Width + 15u) / 16u, (blocks.Height + 15u) / 16u, 1u), ThreadgroupSize::Tile16);
    mtl::ComputeBarrier(compute);
    RecordDepthPyramid(compute, slots, buffers, viewport, pipelines, occluders, samplers.OutlineOccluderPyramid, 1u, InvalidSlot, {}, true, ubo_offset);
    mtl::ComputeBarrier(compute);

    auto &output = buffers.SilhouetteCull;
    output.Visible.SetCount<VisibleMeshlet>(buffers.SceneCull.Visible.Count<VisibleMeshlet>());
    output.ChunkCount = buffers.SceneCull.ChunkCount;
    output.DispatchArgs.SetCount<MeshDispatchArgs>(GpuBuffers::MeshletRouteCount * output.ChunkCount);
    auto cull_pc = MakeMeshletCullSlotsPc(buffers, viewport, output);
    cull_pc.PyramidSamplerSlot = samplers.OutlineOccluderPyramid;
    cull_pc.SourceVisibleSlot = buffers.SceneCull.Visible.Slot;
    cull_pc.SourceRouteStateSlot = buffers.SceneCull.Routes.Slot;
    encode::SetPushConstants(compute, cull_pc);
    pipelines.SilhouetteCullSize.Bind(compute);
    compute->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
    mtl::ComputeBarrier(compute);
    RecordMeshletCompaction(compute, pipelines, buffers);

    const auto encoder = begin();
    pipelines.SilhouetteSeed.Bind(encoder);
    encoder.Cmd->SetTexture(*screen.VisibilityImage, 0u);
    encoder.Cmd->SetTexture(*screen.VisibilityDepth, 1u);
    encode::SetFragmentPushConstants(encoder, decode_pc);
    encoder->drawPrimitives(MTL::PrimitiveTypeTriangleStrip, NS::UInteger(0), NS::UInteger(4));
    pipelines.Silhouette.Bind(encoder);
    decode_pc.VisibleMeshletSlot = buffers.SilhouetteCull.Visible.Slot;
    encode::SetFragmentPushConstants(encoder, decode_pc);
    const auto draw_route = [&](MeshletRoute route, MTL::CullMode cull) {
        SetCullMode(encoder, cull);
        DrawMeshletList(encoder, buffers, uint32_t(route), 0u, false, false, 160u, 0u, &buffers.SilhouetteCull);
    };
    for (const auto [route, cull] : VisibilityRoutes) draw_route(route, cull);
    draw_route(MeshletRoute::Blend, MTL::CullModeNone);
    draw_route(MeshletRoute::Transmission, MTL::CullModeNone);
    draw_route(MeshletRoute::Overlay, MTL::CullModeNone);
    outline_volumes(encoder);
}

void DrawMeshlets(
    mtl::RenderEncoder encoder, const GpuBuffers &buffers, uint32_t route,
    uint32_t required_instance_flags, uint32_t mesh_threads, uint32_t edit_edge_corner
) {
    DrawMeshletList(
        encoder, buffers,
        route, required_instance_flags, false, false,
        mesh_threads, edit_edge_corner
    );
}

void DrawVertexBlocks(
    mtl::RenderEncoder encoder, const state::Registry &r, state::Entity mesh_entity, uint32_t instance, bool sound_points,
    uint32_t pyramid_slot, float min_diameter_pixels
) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto &record = RecordOf(r, mesh_entity);
    const auto blocks = record.Vertices.Blocks.Values;
    const auto clusters = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>()[instance].FirstBounds;
    VertexBlockPushConstants pc{
        .Instance = instance,
        .LiveSlot = meshes.Arenas().Vertices.Live.Buffer.Slot,
        .Boxes = clusters != InvalidOffset ? SlotOffset{buffers.PosedBounds.Buffer.Slot, clusters - TileCount(blocks.Count, RenderBlockSize) * RenderBlockSize} : SlotOffset{},
        .Leaves = record.SelectionSummary.Count ? SlotOffset{meshes.Arenas().VertexAggregates.Buffer.Slot, blocks.Offset} : SlotOffset{},
        .SoundPoints = sound_points ? 1u : 0u,
        .PyramidSamplerSlot = pyramid_slot,
        .MinDiameterPixels = min_diameter_pixels,
    };
    // Each dispatch stays within the mesh grid's dimension limit.
    constexpr uint32_t BlocksPerDispatch{GpuBuffers::MeshletDispatchChunkSize / VertexBlockGroups};
    for (; pc.FirstBlock < blocks.Count; pc.FirstBlock += BlocksPerDispatch) {
        encode::SetMeshPushConstants(encoder, pc);
        encoder->drawMeshThreadgroups(MTL::Size(std::min(BlocksPerDispatch, blocks.Count - pc.FirstBlock) * VertexBlockGroups, 1, 1), MTL::Size(1, 1, 1), MTL::Size(MeshElementBlockSize / VertexBlockGroups, 1, 1));
    }
}

std::expected<void, std::string> ReadOutputRows(state::Registry &r, state::Entity viewport, uint32_t first, uint32_t rows) {
    const mtl::AutoreleaseScope native_scope;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    auto command = ctx.Begin();
    {
        mtl::PassChain chain{command, nullptr};
        EncodeRenderVars(r, viewport, chain, *r.get<const Viewport>(viewport).Writing, false, first, rows);
    }
    if (const auto done = ctx.Run(std::move(command)); !done.Error.empty()) return std::unexpected{done.Error};
    return {};
}

void RecordRenderCommandBuffer(state::Registry &r, state::Entity viewport, mtl::Command &command, RenderPhase phase, uint32_t sample) {
    const mtl::AutoreleaseScope native_scope;
    profile::BeginRecording();
    mtl::PassChain chain{command, profile::RecordingTimer()};
    RecordPhase(r, viewport, chain, GatherPrelude(r, phase == RenderPhase::BlurFast), phase, GpuBuffers::SceneViewUboOffset(sample), 1, sample ? sample - 1 : 0);
    profile::EndRecording();
}

void RecordBlurStepsCommandBuffer(state::Registry &r, state::Entity viewport, mtl::Command &command, std::span<const uint32_t> sample_weights, bool resolve) {
    const mtl::AutoreleaseScope native_scope;
    profile::BeginRecording();
    mtl::PassChain chain{command, profile::RecordingTimer()};
    const auto prelude = GatherPrelude(r, true);
    // Reserve for this view's largest shutter sample before encoding the first consumer.
    const auto *views = r.get<const Viewport>(viewport).SceneViewUBO.Contents().data();
    uint32_t max_lights = 0;
    for (uint32_t i = 1; i <= sample_weights.size(); ++i)
        max_lights = std::max(max_lights, reinterpret_cast<const SceneViewUBO *>(views + GpuBuffers::SceneViewUboOffset(i))->LightCount);
    uint32_t sequence = 0;
    for (uint32_t i = 0; i < sample_weights.size(); ++i) {
        RecordPhase(r, viewport, chain, prelude, i == 0 ? RenderPhase::BlurAccumulateFirst : RenderPhase::BlurAccumulate, GpuBuffers::SceneViewUboOffset(i + 1), sample_weights[i], sequence, max_lights, i > 0);
        sequence += sample_weights[i];
    }
    r.edit<Viewport>(viewport).IntegrationWeight = sequence;
    if (resolve) RecordPhase(r, viewport, chain, prelude, RenderPhase::BlurResolve, 0, 1u, 0u, 0u, true);
    profile::EndRecording();
}

void ReserveFrameScratch(state::Registry &r) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    uint64_t coverage = 0u, surface_wires = 0u;
    bool transmission = false;
    GpuBuffers::MeshletFlagWork extra;
    for (const auto [viewport, live] : r.view<const Viewport>().each()) {
        if (!ViewportImageReady(live)) continue;
        const auto &display = FrameDisplay(r, viewport);
        if (display.RayTracing.Enabled) r.edit<Viewport>(viewport).SceneViewUBO.SetUsedSize(GpuBuffers::RayViewUboBytes());
        const auto extent = live.Targets.Screen->SceneColorImage.Extent;
        if (live.Overlays) coverage = std::max<uint64_t>(coverage, uint64_t(extent.Width) * extent.Height);
        transmission |= RealTransmission(r, viewport, display, live.Shading.Features);
        if (live.Surfaces) {
            extra.Meshlets = std::max(extra.Meshlets, live.Surfaces->ExtraMeshlets);
            surface_wires = std::max(surface_wires, live.Surfaces->ExtraWireMeshlets);
            extra.Nodes = std::max(extra.Nodes, live.Surfaces->ExtraNodes);
        }
    }
    buffers.WireCoverageBuffer.Reserve(coverage * sizeof(uint32_t));
    const GpuBuffers::MeshletFlagWork all{buffers.LodNodeCount + extra.Nodes, buffers.MeshletInstanceCount + extra.Meshlets};
    const auto visible = SceneCullVisibleBound(buffers, all.Meshlets, transmission, surface_wires);
    buffers.EnsureMeshletVisibilityCapacity(buffers.SceneCull, visible, all.Nodes, all.Meshlets);
    buffers.EnsureMeshletVisibilityCapacity(buffers.SilhouetteCull, visible, all.Nodes, all.Meshlets);
    const auto &edit = buffers.FlagWork(uint32_t(MeshletInstanceFlag::EditOverlay));
    buffers.EnsureMeshletVisibilityCapacity(buffers.EditCull, edit.Meshlets + extra.Meshlets, edit.Nodes + extra.Nodes, edit.Meshlets + extra.Meshlets);
}

SceneViewUBO SceneViewOf(state::Registry &r, state::Entity viewport_entity, const RenderView &render_view, uint32_t sample, const CameraOptics *optics, double seconds) {
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &render = meshes.Render();
    const auto &environments = r.Resources.get<const EnvironmentStore>();
    const auto &viewport = r.get<const Viewport>(viewport_entity);
    const auto &settings = render_view.Display;
    const auto &output = render_view.Output;
    const auto look_through = output.Fields.Camera;
    const auto &targets = viewport.Targets;
    const auto interaction_mode = r.get<const Interaction>(state::Document).Mode;
    const bool is_pbr_mode = !WorkbenchShading(settings.ViewportShading);
    const auto &active_lighting = ActivePbrLighting(r, viewport_entity, settings);
    const bool use_scene_lights = is_pbr_mode && active_lighting.UseSceneLights;
    const bool use_scene_world = is_pbr_mode && active_lighting.UseSceneWorld;
    const auto scene = SceneOf(r, viewport_entity);
    const auto *image_light = r.try_get<const ImageLight>(scene);
    const auto ibl = use_scene_world ? MakeIblSamplers(SceneWorld(environments, image_light)) : StudioIbl(r, r.get<const StudioEnvironment>(viewport_entity).Name);
    const auto &scene_buffers = ViewBuffers(r, viewport_entity);
    const auto visible = scene_buffers.VisibleLights(use_scene_lights, use_scene_world);
    const auto mesh_lights = use_scene_lights ? scene_buffers.MeshCount : 0u;
    const vec3 env_intensity = use_scene_world && image_light ? image_light->Intensity * image_light->Tint :
        use_scene_world && scene_buffers.HasDome              ? vec3{} :
                                                                vec3{active_lighting.EnvIntensity};
    const mat3 env_rotation = [&]() -> mat3 {
        if (use_scene_world) return image_light ? ToMat3(image_light->Rotation) : mat3{1.f};
        const float radians = active_lighting.EnvRotationDegrees * (Pi / 180.f);
        const float s = std::sin(radians), c = std::cos(radians);
        return {c, 0, -s, 0, 1, 0, s, 0, c};
    }();
    const auto &mesh_slots = meshes.Slots();
    const auto &patterns = r.Resources.get<const MaterialPatterns>();
    SceneViewUBO view{
        .RayMaxRoughness = settings.RayTracing.MaxRoughness,
        .RaySamples = std::clamp(uint32_t(settings.RayTracing.Samples), 1u, 64u),
        .RayStep = uint32_t(settings.RayTracing.Resolution),
        .RayFastGI = uint32_t(settings.RayTracing.Diffuse == DiffuseLighting::FastGI),
        .RayGiDistance = settings.RayTracing.FastGiDistance,
        .RayGiThickness = settings.RayTracing.FastGiThickness,
        .RayReflections = settings.RayTracing.Reflections,
        .RayTransmissionShadows = settings.Shadows.Transmission,
        .LightCount = visible.Count - mesh_lights,
        .DomeStart = use_scene_lights ? scene_buffers.DomeStart - mesh_lights : 0u,
        .MeshLightCount = mesh_lights,
        .LightSlot = buffers.LightBindings.Slot,
        .LightSourceSlot = buffers.LightSources.Slot,
        .SampleLighting = mesh_lights || std::ranges::any_of(buffers.LightBindings.GetSpan<LightBinding>(visible), [&](const auto &l) { return buffers.LightSources.GetSpan<LightSource>()[l.Source].Sampled; }),
        .InstanceLinkSlot = buffers.LightGroups.Slot,
        .WorldDistribution = settings.RayTracing.Enabled && is_pbr_mode ? EnvironmentDistribution(r, ibl.SpecularEnvSamplerSlot) : InvalidSlot,
        .LightOffset = visible.Offset,
        .BackfaceCulling = is_pbr_mode                                                         ? BackfaceCullingMode::Material :
            settings.ViewportShading == ViewportShadingMode::Solid && settings.BackfaceCulling ? BackfaceCullingMode::Always :
                                                                                                 BackfaceCullingMode::None,
        .EnvIntensity = env_intensity,
        .Exposure = std::exp2(active_lighting.ExposureEV),
        .EnvRotation = env_rotation,
        // Blur only studio backgrounds to match the world sampled by rays.
        .BackgroundBlur = use_scene_world ? 0.f : active_lighting.BackgroundBlur,
        .WorldOpacity = is_pbr_mode ? active_lighting.WorldOpacity : 0.f,
        .Ibl = ibl,
        .InteractionMode = interaction_mode,
        .EditElement = r.get<const EditMode>(state::Document).Value,
        .EditingPositions = r.all_of<PendingTransform>(state::Document),
        .LodErrorPixels = (settings.RayTracing.Enabled && is_pbr_mode) || (output.Valid && (RequestedOutputs(r, viewport_entity) & SurfacePlanes)) ? 0.f : settings.LodErrorPixels,
        .BaseVertexNormalSlot = mesh_slots.BaseVertexNormal,
        .BaseFaceNormalSlot = mesh_slots.BaseFaceNormal,
        .FaceTriangleStartSlot = mesh_slots.FaceTriangleStart,
        .ArmatureDeformSlot = buffers.ArmatureDeformBuffer.Buffer.Slot,
        .MorphWeightsSlot = buffers.ActiveShapes.Slot,
        .PosedPositionSlot = buffers.PosedPositions.Buffer.Slot,
        .PosedNormalSlot = buffers.PosedNormals.Buffer.Slot,
        .PosedBoundsSlot = buffers.PosedBounds.Buffer.Slot,
        .ModelSlot = buffers.Instances.TransformBuffer.Slot,
        .MaterialSlot = r.Resources.get<const MaterialRecords>().Slot,
        .InstanceMaterialSlot = buffers.InstanceMaterials.Buffer.Slot,
        .PrimitiveMaterialSlot = mesh_slots.PrimitiveMaterial,
        .MeshRecordSlot = render.MeshRecords.Buffer.Slot,
        .AttributeRowSlot = patterns.Rows->Slot,
        .AttributeColumns = uint32_t(patterns.Columns.size()),
        .TextureUv = patterns.TextureUv,
        .InstanceRecordSlot = buffers.Instances.RecordBuffer.Slot,
        .InstanceStateSlot = scene_buffers.States.Slot,
        .BoneXRay = settings.ViewportShading == ViewportShadingMode::Wireframe ? 1u : 0u,
        .XRayAlpha = XRayActive(settings) && settings.ViewportShading == ViewportShadingMode::Solid ? XRayOpacity(settings) : 1.f,
        .OverlayBehindOpacity = OverlayBehindOpacity(settings, interaction_mode),
        .SceneDepthSamplerSlot = viewport.Samplers.SceneDepth,
        .ShowOverlays = settings.ShowOverlays ? 1u : 0u,
        .ShowExtras = settings.Overlays.Extras ? 1u : 0u,
        .ShowBoundingBoxes = settings.Selection.BoundingBoxes ? 1u : 0u,
        .ShowTetWireframe = settings.Selection.TetWireframe ? 1u : 0u,
        .ShowVolumeBounds = settings.Volumes.Boxes == VolumeBoxes::Bounds || settings.ViewportShading == ViewportShadingMode::Wireframe,
        .TransmissionFramebufferSamplerSlot = viewport.Samplers.Transmission,
        .TransmissionFramebufferMipCount = targets.Transmission ? targets.Transmission->Image.MipLevels : 1u,
        .UseRealTransmission = (is_pbr_mode && active_lighting.RealTransmission && targets.Transmission) ? 1u : 0u,
        .DebugChannel = is_pbr_mode ? settings.DebugChannel : DebugChannel::None,
        .LookThroughObjectId = look_through != state::Null ? ObjectId(look_through) : 0u,
        .LodPinFlags = LodPinFlagsOf(settings),
        .RayShadowSamples = std::clamp(uint32_t(settings.Shadows.Samples), 1u, 64u),
        .PatternSlot = patterns.Records ? patterns.Records->Slot : InvalidSlot,
    };
    if (look_through != state::Null && is_pbr_mode) {
        const auto &c = r.get<const CameraOptics>(look_through);
        if (output.Valid) {
            const auto y = int64_t((*output.Fields.Resolution)[1]) - int64_t(output.Origin.y) - output.Extent.y;
            view.NoiseOrigin = {uint32_t(int64_t(output.Origin.x)) % 64u, uint32_t(y) % 64u};
        }
        const bool black = !sample && c.Close < c.Open && EffectiveMotionBlur(settings).Shutter > 0 && output.Fields.Shutter.value_or(ShutterMode::Camera) == ShutterMode::Camera;
        const float gain = optics ? optics->Gain() : c.Gain();
        view.Exposure = (output.Exact ? 1.f : view.Exposure) * (black ? 0.f : std::isfinite(gain) ? std::max(gain, 0.f) :
                                                                                                    1.f);
    }
    if (look_through != state::Null)
        if (const auto *clip = r.try_get<const CameraPlanes>(look_through)) {
            const double now = animation::CurrentSeconds(r);
            const auto planes = clip->At(sample ? seconds : now);
            auto &storage = r.edit<Viewport>(viewport_entity).ClipPlanes;
            // Keep the sharp slice at zero and append only the planes active at each sampled time.
            if (sample == 1 && storage) storage->SetUsedSize(0);
            if (!planes.A.empty()) {
                if (!storage) storage.emplace(buffers.Ctx, 0, mtl::BufferLifetime::Workspace);
                uint32_t offset = 0;
                if (sample && clip->Keys.size() > 1) {
                    offset = storage->Count<vec4>();
                    if (!offset) offset = uint32_t(clip->At(now).A.size());
                }
                const auto n = uint32_t(planes.A.size());
                auto target = storage->SetCount<vec4>(std::max(storage->Count<vec4>(), offset + n)).subspan(offset, n);
                for (uint32_t i = 0; i < n; ++i) target[i] = planes[i];
                view.ClipPlaneSlot = storage->Slot;
                view.ClipPlaneOffset = offset;
                view.ClipPlaneCount = n;
                view.ClipOrigin = WorldTransformOf(r, look_through)->P;
            }
        }
    render_view.ApplyTo(view);
    return view;
}

namespace {
bool AsksRays(const ViewportDisplay &display) { return !WorkbenchShading(display.ViewportShading) && display.RayTracing.Enabled && display.DebugChannel == DebugChannel::None; }

FrameShading ShadingOf(const state::Registry &r, state::Entity viewport_entity, const ViewportDisplay &display) {
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto &scene_buffers = ViewBuffers(r, viewport_entity);
    const auto &lighting = ActivePbrLighting(r, viewport_entity, display);
    const auto sources = buffers.LightSources.GetSpan<LightSource>();
    const auto lights = buffers.LightBindings.GetSpan<LightBinding>(scene_buffers.VisibleLights(lighting.UseSceneLights, lighting.UseSceneWorld));
    const bool is_edit_mode = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit;
    const bool show_rendered = !WorkbenchShading(display.ViewportShading);
    FrameShading shading{.Display = display, .Features = r.Resources.get<const GpuSceneState>().TextureFeatures};
    auto &features = shading.Features;
    const auto &usage = scene_buffers.Materials;
    // Enable visible material lobes and read computed inputs from pattern words.
    if (show_rendered) features |= usage.Features;
    if (r.view<const graph::SubdivisionSurface>().size()) features |= PbrFeature::SurfaceOverrides;
    if (display.DebugChannel != DebugChannel::None) features |= PbrFeature::Debug;
    else if (show_rendered) {
        const auto uses = UsesOfVolumes(r);
        if (uses.Grids || uses.Fills) features |= PbrFeature::Volumes;
        if (uses.Fills) features |= PbrFeature::Interiors;
    }
    if (display.DebugChannel != DebugChannel::None || buffers.DrawsNonTriangles()) features &= ~FeatureBit(PbrFeature::UnlitOnly);
    // Visibility can vary across the shutter. Compile for the possible shapes and
    // relationships once. Each sample supplies its own visible bindings and counts.
    const bool animated = r.Resources.get<const AnimationChanges>().SceneAnimated && EffectiveMotionBlur(display).Shutter > 0;
    const bool possible = animated && ((lighting.UseSceneWorld && scene_buffers.HasDome) || (lighting.UseSceneLights && !sources.empty()));
    if (lighting.UseSceneLights || possible || !lights.empty()) features |= PbrFeature::SceneLights;
    const auto mesh_lights = lighting.UseSceneLights ? scene_buffers.MeshCount : 0u;
    if (mesh_lights || (animated && lighting.UseSceneLights && scene_buffers.HasMeshLight)) {
        features |= PbrFeature::MeshLights;
        if (usage.ComputedGlow) features |= PbrFeature::GraphCoverage;
        features &= ~FeatureBit(PbrFeature::UnlitOnly);
        if (scene_buffers.MeshLinks) features |= PbrFeature::LightLinks;
    }
    bool sampled = mesh_lights != 0, sized_lights = false;
    for (const auto &binding : lights.subspan(mesh_lights)) {
        const auto &light = sources[binding.Source];
        sampled |= light.Sampled != 0;
        sized_lights |= IsAreaLight(light.Type) || light.ShadowSize > 0;
        if (light.Type == LightType::Dome) features |= PbrFeature::DomeSampling;
        if (light.Profile != InvalidSlot) features |= PbrFeature::EmitterSampling;
        if (IsAreaLight(light.Type)) features |= PbrFeature::AreaLights;
        if (binding.Receivers || binding.Casters) features |= PbrFeature::LightLinks;
        if (lights.size() - mesh_lights >= 32 && light.Type != LightType::Directional && light.Range > 0 && std::isfinite(light.Range)) features |= PbrFeature::TiledLights;
    }
    if (animated && lighting.UseSceneWorld && scene_buffers.HasDome) features |= PbrFeature::DomeSampling;
    if (possible || sampled) features |= PbrFeature::EmitterSampling;
    if (possible && !r.view<const LightLinks>().empty()) features |= PbrFeature::LightLinks;
    if (animated && lighting.UseSceneLights && std::ranges::any_of(sources, [](const auto &s) { return IsAreaLight(s.Type); })) features |= PbrFeature::AreaLights;
    if (buffers.DrawsNonTriangles()) features |= PbrFeature::NonTriangleTopology;
    const bool shadows = show_rendered && display.Shadows.Enabled && display.DebugChannel == DebugChannel::None && (possible || !lights.empty());
    const bool ray_tracing = AsksRays(display);
    const bool many_shadow_samples = display.Shadows.Samples > 1;
    if (sampled && !ray_tracing && display.Shadows.RefinementFrames > 1 && display.DebugChannel == DebugChannel::None) features |= PbrFeature::FilteredShadows;
    if ((ray_tracing || shadows) && (usage.Traceable || (usage.Splats && HasFeature(features, PbrFeature::Volumes)))) {
        const bool blended = usage.Coverage || usage.BlendedTransmission || usage.Splats;
        if (ray_tracing) {
            features |= PbrFeature::RayTracing;
            if (usage.Opaque) features |= PbrFeature::OpaqueReceiver;
            if (display.RayTracing.Diffuse == DiffuseLighting::RayTraced) features |= PbrFeature::TraceDiffuse;
            if (display.RayTracing.Reflections) features |= PbrFeature::TraceReflections;
        }
        if (blended) features |= PbrFeature::AlphaBlend;
        if (shadows) {
            features |= PbrFeature::Shadows;
            // Edit-mode hidden faces require per-hit rejection.
            if (!is_edit_mode && !HasFeature(features, PbrFeature::Transmission) && usage.OpaqueShadows) {
                features |= PbrFeature::OpaqueShadows;
                if (usage.CullOpaqueBackfaces) features |= PbrFeature::CullShadowBackfaces;
            }
            // Refine filtered raster shadows of sized and area lights over stationary frames.
            if (!ray_tracing && sized_lights && display.Shadows.RefinementFrames > 1u) features |= PbrFeature::FilteredShadows;
            if (many_shadow_samples && sized_lights) {
                features |= PbrFeature::MultipleShadowSamples;
                if (!is_edit_mode && HasFeature(features, PbrFeature::AreaLights) && (blended || HasFeature(features, PbrFeature::Transmission)) && !usage.ComplexCasterSlots.empty()) features |= PbrFeature::BoundedAreaShadows;
            }
        }
    } else if (!HasFeature(features, PbrFeature::MeshLights)) {
        // Rays and sampled mesh surfaces read computed alpha as data.
        features &= ~(FeatureBit(PbrFeature::TiledAlpha) | PbrFeature::GraphCoverage);
    }
    if (scene_buffers.Queries) {
        const auto &[render, camera, prune, matte] = *scene_buffers.Queries;
        // Coverage rays must also test camera exclusions behind transparent surfaces.
        const bool camera_layers = ray_tracing && HasFeature(features, PbrFeature::AlphaBlend) && (!camera.Root || !camera.Rules.empty() || !camera.Paths.empty());
        if (camera_layers || matte.Root || !matte.Rules.empty() || !matte.Paths.empty()) features |= PbrFeature::Matte;
    }
    const auto outputs = RequestedOutputs(r, viewport_entity);
    if (outputs & MaterialPlanes) features |= PbrFeature::MaterialOutput;
    if (outputs & (OutputBit(OutputChannel::Tangent) | OutputBit(OutputChannel::Bitangent) | OutputBit(OutputChannel::TangentSign)))
        features |= PbrFeature::TangentFrame;
    if (outputs & LightingPlanes) features |= PbrFeature::LightingOutput;
    return shading;
}
} // namespace

void StepShading(state::Registry &r, state::Entity viewport_entity, ViewportDisplay &frame) {
    auto &compiler = GetPipelines(r).Main.Compiler;
    // Request another viewport frame after compilation.
    if (const auto &live = r.get<const Viewport>(viewport_entity); !live.RenderRequested && (!live.Compiling || compiler.Compiling())) return;
    const auto &asked = r.get<const ViewportDisplay>(viewport_entity);
    auto shading = ShadingOf(r, viewport_entity, asked);
    const bool ready = WorkbenchShading(asked.ViewportShading) || compiler.Ready(shading.Features);
    auto &viewport = r.edit<Viewport>(viewport_entity);
    if (viewport.Compiling && ready) RequestFrame(r, viewport_entity);
    viewport.Compiling = !ready;
    if (!ready) {
        // Reuse the previous pipeline only while its function table and hit storage still match and it can shade every volume.
        const auto &previous = viewport.Shading;
        if (previous.Display != asked) shading = ShadingOf(r, viewport_entity, previous.Display);
        constexpr auto storage = FeatureBit(PbrFeature::SurfaceOverrides) | PbrFeature::Matte | PbrFeature::Patterns | PbrFeature::PackedPatterns | PbrFeature::Transmission | PbrFeature::GraphCoverage;
        constexpr auto volumes = FeatureBit(PbrFeature::Volumes) | PbrFeature::Interiors;
        if (compiler.CanReuse(previous.Features) && !((previous.Features ^ shading.Features) & storage) && !(shading.Features & ~previous.Features & volumes)) {
            shading.Features = previous.Features;
        } else {
            shading = {.Display = asked};
            shading.Display.ViewportShading = ViewportShadingMode::Solid;
        }
    }
    frame = shading.Display;
    viewport.Shading = std::move(shading);
}

void SampleSurfaceDisplacement(state::Registry &r, Viewport &viewport, const SceneViewUBO &view, mtl::ComputeChain &chain, std::span<const SurfaceDisplace> jobs) {
    auto &driver = GetPipelines(r).SurfaceDisplacement;
    if (!driver) driver = &PatternDriver(r.Resources.get<mtl::Gpu>(), {"Displacement.metal", "SurfaceDisplacement"});
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    viewport.SceneViewUBO.Update(BytesOf(view));
    chain.Encode([&](mtl::ComputeEncoder compute) { encode::BindScene(compute, buffers.Ctx.Slots, buffers, viewport); });
    const auto count = uint32_t(DisplacementRecords(r.Resources.get<const MaterialPatterns>()).size());
    for (auto job : jobs) {
        job.Patterns = count;
        chain.Lane(job.Instance, [&] { mtl::GatherPass(chain, *driver, job, job.Count); });
    }
    chain.RecordLanes();
}

// Consume each dirty pose once, using the canonical scene bindings before the viewport publishes sampled records.
void PrepareSurfacePoses(state::Registry &r, Viewport &viewport, const SceneViewUBO &view, std::span<const state::Entity> meshes) {
    if (meshes.empty() || std::ranges::none_of(meshes, [&](auto e) { return r.all_of<MeshBoundsDirty>(e); })) return;
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto prelude = GatherPrelude(r, false, meshes);
    if (prelude.Empty()) return;
    viewport.SceneViewUBO.Update(BytesOf(view));
    mtl::ComputeChain chain{buffers.Ctx};
    chain.Encode([&](mtl::ComputeEncoder compute) {
        encode::BindScene(compute, buffers.Ctx.Slots, buffers, viewport);
        RecordPrelude(compute, GetPipelines(r), GetMeshPipelines(r), buffers, prelude);
        mtl::ComputeBarrier(compute);
    });
    chain.Submit();
    for (const auto [_, other] : r.view<Viewport>().each()) other.OcclusionStale = true;
}

void WriteViewUniforms(state::Registry &r, state::Entity viewport_entity, const RenderView &view, SceneViewUBO *sample, uint32_t lenses, const SurfaceShutter *common) {
    auto scene_view = sample ? *sample : SceneViewOf(r, viewport_entity, view);
    auto &viewport = r.edit<Viewport>(viewport_entity);
    viewport.WorkspaceLightsUBO.Update(BytesOf(r.get<const WorkspaceLights>(viewport_entity)));
    PrepareSurfaceFrame(r, viewport, view, scene_view, {.LensCount = lenses, .Common = common});
    if (viewport.Motion && !sample) BindSurfaceMotion(r, viewport);
    viewport.SceneViewUBO.Update(BytesOf(scene_view));
    viewport.FrameView = view;
    if (sample) *sample = scene_view;
}

namespace {
bool PositionsOnly(const MeshStore::Change &change) { return (change.Bits & ~(MeshStore::SelectionChanged | MeshStore::EntryChanged)) == MeshStore::GeometryChanged; }

// Defer position-only changes for meshes in the sorted `deferred` list until the next refresh.
// Return meshes with replaced records in order.
std::vector<state::Entity> ReconcileChanges(state::Registry &r, mtl::ComputeChain &chain, std::span<const MeshStore::Change> changes, std::vector<state::Entity> restored_meshes, std::span<const state::Entity> deferred) {
    const profile::CpuScope scope{"ReconcileChanges"};
    auto &meshes = r.Resources.get<MeshStore>();
    const auto deferred_positions = [&](const MeshStore::Change &change) { return PositionsOnly(change) && std::ranges::binary_search(deferred, MeshEntityOf(r, change.StoreId)); };
    std::vector<MeshStore::Change> reconciled;
    for (const auto &change : changes) {
        if (!deferred_positions(change)) reconciled.push_back(change);
    }
    meshes.ReconcileSelection(r, chain, reconciled);
    auto &buffers = r.Resources.get<GpuBuffers>();
    for (const auto &change : changes) {
        if (change.Bits & (MeshStore::GeometryChanged | MeshStore::TopologyChanged)) InvalidateRayPositions(*buffers.RayGeometry, change.StoreId, true);
        if (!(change.Bits & MeshStore::EntryChanged)) continue;
        RefreshMeshBinding(r, change.StoreId);
        if (!meshes.TryGet(change.StoreId)) buffers.Retally(change.StoreId, {});
        if (const auto entity = MeshEntityOf(r, change.StoreId); entity != state::Null) restored_meshes.push_back(entity);
    }
    for (const auto entity : r.view<const PosedLayout>()) r.emplace_or_replace<MeshBoundsDirty>(entity);
    auto &scene = r.Resources.get<GpuSceneState>();
    SortUnique(restored_meshes);
    for (const auto entity : restored_meshes) {
        r.remove<MeshletPositionsDirty, ClusterLodDirty>(entity);
        const auto *owner = TryRecordOf(r, entity);
        if (!owner || owner->RenderTopologies == 0u) continue;
        if (meshes.HasDirtyPositions(*owner)) r.emplace<MeshletPositionsDirty>(entity);
        if (meshes.HasDirtyGroups(*owner)) r.emplace<ClusterLodDirty>(entity);
        if (!owner->GroupData.Count && ClusterLodApplies(meshes, *owner)) r.emplace_or_replace<ClusterLodDemand>(entity);
    }
    RepointMeshInstances(r, restored_meshes);
    std::vector<MeshVertexChanges> positions;
    for (const auto &change : changes) {
        const auto entity = MeshEntityOf(r, change.StoreId);
        if (entity == state::Null) continue;
        if (!DrawsMesh(r, entity)) {
            r.emplace_or_replace<MeshDisplayDirty>(entity);
            r.emplace_or_replace<MeshLayoutDirty>(entity);
            continue;
        }
        if (change.Bits & ~MeshStore::SelectionChanged) {
            if (!deferred_positions(change)) {
                ReleaseMeshEditWork(r, entity);
                if (PositionsOnly(change) && !change.VertexRanges.empty() && !r.all_of<EvaluatedMesh>(entity)) positions.push_back({entity, change.VertexRanges, {}, false});
            }
            RefreshMeshBinding(r, change.StoreId);
            r.emplace_or_replace<MeshDisplayDirty>(entity);
            r.emplace_or_replace<MeshGeometryDirty>(entity, EditSelectionAfter::Keep, true);
        }
        if (change.Bits & MeshStore::SelectionChanged) scene.EditSelectionDirty = true;
    }
    RefreshEditedPositions(r, chain, positions);
    return restored_meshes;
}
} // namespace

std::vector<state::Entity> ReconcileRestoredMeshes(state::Registry &r, std::vector<state::Entity> restored_meshes) {
    // Skip overlays for identities restored as a different entity kind.
    for (const auto entity : r.view<const MeshVertexOverlays>() | std::ranges::to<std::vector>()) {
        if (!DrawsMesh(r, entity)) r.remove<MeshVertexOverlays>(entity);
    }
    const auto changes = r.Resources.get<MeshStore>().TakeChanges();
    mtl::ComputeChain chain{r.Resources.get<MeshStore>().BufferContext()};
    auto restored = ReconcileChanges(r, chain, changes, std::move(restored_meshes), {});
    chain.Submit();
    for (const auto &change : changes) {
        if (const auto entity = MeshEntityOf(r, change.StoreId); entity != state::Null) restored.push_back(entity);
    }
    SortUnique(restored);
    return restored;
}

void ReconcileRestoredRecords(state::Registry &r, mtl::ComputeChain &chain, std::span<const MeshStore::Change> changes, std::span<const state::Entity> deferred) {
    (void)ReconcileChanges(r, chain, changes, {}, deferred);
}

bool RefreshesRestore(const state::Registry &r, uint32_t store_id, state::Entity mesh_entity) {
    return mesh_entity != state::Null && MeshEntityOf(r, store_id) == mesh_entity && DrawsMesh(r, mesh_entity);
}

MeshStore::Change DeferredRestore(const state::Registry &r, const MeshStore::Change &change, state::Entity mesh_entity) {
    if (!RefreshesRestore(r, change.StoreId, mesh_entity) || !(change.LiveRender || ((change.Bits & ~MeshStore::SelectionChanged) && PositionsOnly(change)))) return {};
    MeshStore::Change deferred{};
    deferred.VertexRanges = change.VertexRanges;
    deferred.Blocks = change.Blocks;
    deferred.LiveRender = change.LiveRender;
    return deferred;
}

MeshStore::Change ReconcileRestoredStore(state::Registry &r, state::Entity mesh_entity) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto changes = meshes.TakeChanges();
    mtl::ComputeChain chain{meshes.BufferContext()};
    (void)ReconcileChanges(r, chain, changes, {}, mesh_entity != state::Null ? std::span{&mesh_entity, 1u} : std::span<const state::Entity>{});
    chain.Submit();
    // A transient read can restore live records in the middle of drawing, after the display pass.
    if (mesh_entity == state::Null) {
        if (!r.view<const MeshDisplayDirty>().empty()) RefreshMeshDisplays(r);
        return {};
    }
    MeshStore::Change deferred{};
    for (const auto &change : changes) {
        const auto part = DeferredRestore(r, change, mesh_entity);
        deferred.VertexRanges.append_range(part.VertexRanges);
        for (uint32_t d = 0u; d < deferred.Blocks.size(); ++d) deferred.Blocks[d].append_range(part.Blocks[d]);
    }
    return deferred;
}

void UpdateAuthoredMorphShading(state::Registry &r, mtl::ComputeChain &chain, std::span<const state::Entity> mesh_entities) {
    auto &meshes = r.Resources.get<MeshStore>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    std::vector<NormalDeriveEntry> entries;
    std::vector<uint32_t> entry_ids;
    std::vector<Range> probes; // Normals of one pose per morph target.
    for (const auto entity : mesh_entities) {
        const auto store_id = *DrawnStoreId(r, entity);
        const Mesh mesh{meshes, store_id};
        const auto &record = meshes.Get(store_id);
        const auto target_count = record.StoredTargets();
        if (target_count == 0 || !record.HasAuthoredNormals) continue;
        const auto entry_inputs = MakeDeriveEntryInputs(meshes, store_id);
        if (!entry_inputs) continue;
        UpdateMorphShadingAuthored(meshes, mesh, {});
        if (meshes.Get(store_id).MorphShadingAuthored) continue;
        const auto blocks = PoseBlocksOf(record);
        const auto &morph = meshes.Arenas().Morph;
        for (uint32_t t = 0; t < target_count; ++t) {
            bool has_position_delta = false;
            meshes.Arenas().Vertices.ForEach(record.Vertices, [&](ElementHandle handle, uint32_t) {
                if (!has_position_delta && morph.Get(record.Morph, handle.Value, t, target_count).PositionDelta != vec3{0}) has_position_delta = true;
            });
            if (!has_position_delta) continue;
            auto entry = *entry_inputs;
            entry.Morph = morph.Ref(record.Morph);
            entry.MorphTargetIndex = t;
            entry.MorphTargetCount = target_count;
            PlaceNormals(entry, blocks, probes.emplace_back(buffers.PosedNormals.Allocate(blocks.Normals())).Offset);
            entries.emplace_back(entry);
            entry_ids.emplace_back(store_id);
        }
    }
    if (entries.empty()) return;

    EncodeDeriveNormals(r, chain, entry_ids, entries, MakeNormalDerivePc(buffers));
    chain.Submit();

    for (size_t i = 0; i < entry_ids.size();) {
        const auto store_id = entry_ids[i];
        const auto blocks = PoseBlocksOf(meshes.Get(store_id));
        const auto normals = [&](uint32_t first, uint32_t count) { return buffers.PosedNormals.Buffer.GetSpan<vec3>({first, count * MeshElementBlockSize}); };
        std::vector<CornerNormalSources> poses;
        for (; i < entry_ids.size() && entry_ids[i] == store_id; ++i) {
            const auto &entry = entries[i];
            poses.push_back({
                .VertexNormals = normals(entry.FirstVertexNormal, blocks.Vertices),
                .FaceNormals = normals(entry.FirstFaceNormal, blocks.Faces),
                .PosedSectorNormals = normals(entry.FirstCornerNormal, blocks.Corners),
            });
        }
        UpdateMorphShadingAuthored(meshes, Mesh{meshes, store_id}, poses);
    }
    buffers.PosedNormals.Release(std::move(probes));
}

void FinalizeAuthoredShading(state::Registry &r, mtl::ComputeChain &chain) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto authored = r.view<const AuthoredCornerNormals>() | std::ranges::to<std::vector>();
    for (const auto entity : authored) {
        const auto &pending = r.get<const AuthoredCornerNormals>(entity);
        ApplyCornerNormals(meshes, GetMesh(r, entity), pending.Corners, pending.Offsets);
    }
    UpdateAuthoredMorphShading(r, chain, authored);
    for (const auto entity : authored) r.remove<AuthoredCornerNormals>(entity);
}

namespace {
// Finalize block lists and prefixes in one pass with one threadgroup per work item.
void FinalizeWork(state::Registry &r, mtl::ComputeChain &chain, std::span<const ElementWork> work) {
    if (work.empty()) return;
    const auto &pipeline = GetPipelines(r).FinalizeElementWork;
    chain.Encode([&](mtl::ComputeEncoder encoder) {
        pipeline.Bind(encoder);
        encoder.Cmd->SetBytes(std::as_bytes(work), BufferIndex_PushConstants);
        encoder->dispatchThreadgroups(MTL::Size(work.size(), 1, 1), ThreadgroupSize::Linear256);
        mtl::ComputeBarrier(encoder);
    });
}

MeshEditWork &PrepareMeshEditWork(state::Registry &r, state::Entity entity) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto mesh = GetMesh(r, entity);
    const auto id = mesh.GetStoreId();
    if (const auto *work = r.try_get<const MeshEditWork>(entity)) {
        if (work->StoreId == id) return r.edit<MeshEditWork>(entity);
        ReleaseMeshEditWork(r, entity);
    }
    r.emplace_or_replace<MeshDisplayDirty>(entity);
    auto work_allocation = buffers.GeometryWork.BeginAllocation();
    MeshEditWork w{.StoreId = id};
    w.Candidates = AllocateElementWork(buffers.GeometryWork, InvalidOffset);
    w.Vertices = AllocateElementWork(buffers.GeometryWork, InvalidOffset);
    w.Faces = AllocateElementWork(buffers.GeometryWork, InvalidOffset);
    w.Normals = AllocateElementWork(buffers.GeometryWork, InvalidOffset);
    w.Meshlets = AllocateElementWork(buffers.GeometryWork, InvalidOffset);
    auto &result = r.emplace<MeshEditWork>(entity, std::move(w));
    work_allocation.Commit();
    return result;
}
} // namespace

void ReleaseMeshEditWork(state::Registry &r, state::Entity entity) {
    if (!r.all_of<MeshEditWork>(entity)) return;
    r.remove<MeshEditWork>(entity);
    r.emplace_or_replace<MeshDisplayDirty>(entity);
}

void ReleaseMeshEditWorkRanges(state::Registry &r, state::Entity entity) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &w = r.get<const MeshEditWork>(entity);
    for (const auto range : {w.Candidates, w.Vertices, w.Faces, w.Normals, w.Meshlets}) buffers.GeometryWork.Release(WorkStorageRange(range));
}

namespace {
using GeometryEditJobs = std::vector<std::pair<state::Entity, GeometryEditJob>>;

// Record reusable topology footprints before geometry writes.
void PrepareGeometryFootprints(state::Registry &r, mtl::ComputeChain &chain, GeometryEditJobs &jobs) {
    struct Footprint {
        MeshEditWork *Work;
        GeometryEditJob *Job;
        uint64_t Candidates{};
    };
    std::vector<Footprint> footprints;
    for (auto &[entity, job] : jobs) {
        if (auto &work = r.edit<MeshEditWork>(entity); !work.FootprintReady) footprints.push_back({&work, &job});
    }
    if (footprints.empty()) return;
    const profile::CpuScope scope{"PrepareGeometryFootprint"};
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &pipelines = GetPipelines(r);
    std::vector<ElementWorkSeedJob> seeds;
    std::vector<ElementWork> seeded;
    for (auto &footprint : footprints) {
        auto &work = *footprint.Work;
        footprint.Candidates = WorkBlockCount(buffers.GeometryWork, work.Candidates);
        if (work.CandidateReady) continue;
        std::vector<uint32_t> blocks;
        meshes.GetSelectedElements(work.StoreId, Element::Vertex).ForEachBlock([&](uint32_t block, uint32_t) { blocks.push_back(block); });
        footprint.Candidates += blocks.size();
        ReserveElementWork(buffers.GeometryWork, work.Candidates, footprint.Candidates + blocks.size());
        seeds.push_back(PrepareBlockMembershipWork(chain.Scratch, meshes.Arenas().Vertices, meshes.Get(work.StoreId).Vertices, blocks, work.Candidates, meshes.GetSelectionSlot(Element::Vertex)));
        seeded.push_back(work.Candidates);
    }
    EncodeElementMembershipWork(r, chain, seeds);
    FinalizeWork(r, chain, seeded);
    std::vector<GeometryEditJob> footprint_jobs;
    // Bound phase tiles by occupied candidate blocks or incident face blocks.
    std::array<std::vector<uint32_t>, 2> tiles;
    for (auto &footprint : footprints) {
        auto &work = *footprint.Work;
        for (const auto item : {work.Faces, work.Normals, work.Meshlets}) ClearElementWork(buffers.GeometryWork, item);
        // Bound distinct block counts by candidate blocks or the mesh face, vertex or meshlet sets.
        const auto &record = meshes.Get(work.StoreId);
        const uint64_t face_blocks = record.FaceData.Blocks.Values.Count;
        const uint64_t vertex_blocks = record.Vertices.Blocks.Values.Count;
        const uint64_t meshlet_blocks = record.MeshletData.Blocks.Values.Count;
        ReserveElementWork(buffers.GeometryWork, work.Vertices, footprint.Candidates);
        ReserveElementWork(buffers.GeometryWork, work.Faces, face_blocks);
        ReserveElementWork(buffers.GeometryWork, work.Normals, vertex_blocks);
        ReserveElementWork(buffers.GeometryWork, work.Meshlets, meshlet_blocks);
        auto &job = *footprint.Job;
        job.Candidates = work.Candidates;
        job.ChangedVertices = work.Vertices;
        job.Faces = work.Faces;
        job.Normals = work.Normals;
        job.Meshlets = work.Meshlets;
        work.CandidateReady = work.FootprintReady = true;
        footprint_jobs.push_back(job);
        tiles[0].push_back(uint32_t(footprint.Candidates));
        tiles[1].push_back(uint32_t(face_blocks));
    }
    for (const auto phase : {1u, 3u}) {
        mtl::GatherJobs(chain, &pipelines.GeometryEdit, std::span{footprint_jobs}, tiles[phase / 2u], [&chain, &pipelines, phase](mtl::JobTable table, auto) {
            table.Constants.Parameter = phase;
            chain.Jobs(pipelines.GeometryEdit, table, 256u);
        });
        std::vector<ElementWork> finished;
        for (const auto &job : footprint_jobs) {
            if (phase == 1u) finished.append_range(std::array{job.Faces, job.Meshlets});
            else finished.append_range(std::array{job.Normals, job.Meshlets});
        }
        FinalizeWork(r, chain, finished);
    }
}

GeometryEditJob PrepareGeometryEdit(state::Registry &r, state::Entity entity, std::span<const Range> changed) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    auto &meshes = r.Resources.get<MeshStore>();
    auto &w = PrepareMeshEditWork(r, entity);
    const auto id = w.StoreId;
    if (changed.empty()) w.RefreshRanges.clear();
    if (!changed.empty()) {
        const bool same_ranges = w.FootprintReady && w.PreviewActive &&
            std::ranges::equal(changed, w.RefreshRanges, [](Range a, Range b) {
                                     return a.Offset == b.Offset && a.Count == b.Count;
                                 });
        if (!same_ranges) {
            w.FootprintReady = false;
            SeedElementWorkRanges(buffers.GeometryWork, w.Candidates, changed, 0u, w.PreviewActive);
            w.RefreshRanges.assign(changed.begin(), changed.end());
        }
        w.CandidateReady = true;
    } else if (!w.CandidateReady || !w.PreviewActive || r.Resources.get<const GpuSceneState>().EditSelectionDirty) {
        w.CandidateReady = w.FootprintReady = false;
        if (!w.PreviewActive) ClearElementWork(buffers.GeometryWork, w.Candidates);
    }
    ClearElementWork(buffers.GeometryWork, w.Vertices);
    return {
        .Candidates = w.Candidates,
        .ChangedVertices = w.Vertices,
        .Faces = w.Faces,
        .Normals = w.Normals,
        .Meshlets = w.Meshlets,
        .Connectivity = meshes.GetConnectivityRef(id),
        .FaceTriangleStartSlot = meshes.Slots().FaceTriangleStart,
        .ElementMeshlets = {meshes.Render().ElementMeshlets[0].Ref(meshes.Get(id).ElementMeshlets[0]), meshes.Render().ElementMeshlets[1].Ref(meshes.Get(id).ElementMeshlets[1]), meshes.Render().ElementMeshlets[2].Ref(meshes.Get(id).ElementMeshlets[2])},
        .Mode = changed.empty() ? GeometryEditMode::Commit : GeometryEditMode::Refresh,
    };
}

// Size batched edit passes from completed footprint counts.
void RecordGeometryEditBatch(state::Registry &r, mtl::ComputeChain &chain, const GeometryEditJobs &commits, std::span<const MeshVertexChanges> changes) {
    const auto &work = r.Resources.get<const GpuBuffers>().GeometryWork;
    const auto &pipelines = GetPipelines(r);
    std::vector<GeometryEditJob> jobs;
    std::vector<uint32_t> tiles;
    std::vector<ElementWork> changed;
    std::vector<LocalNormalWork> normals;
    for (const auto &[entity, job] : commits) {
        jobs.push_back(job);
        tiles.push_back(WorkBlockCount(work, job.Candidates));
        changed.push_back(job.ChangedVertices);
        // Include changed faces and incident vertices in normal derivation.
        normals.push_back({
            .StoreId = r.get<const MeshEditWork>(entity).StoreId,
            .Vertices = job.Normals,
            .VertexCount = work.Get({job.Normals.Storage.Offset + 5u, 1u})[0],
            .Faces = job.Faces,
            .FaceCount = work.Get({job.Faces.Storage.Offset + 5u, 1u})[0],
            .Limit = changes[normals.size()].Limit,
        });
    }
    mtl::GatherJobs(chain, &pipelines.GeometryEdit, std::span{jobs}, tiles, [&chain, &pipelines](mtl::JobTable table, auto) {
        table.Constants.Parameter = 4u;
        chain.Jobs(pipelines.GeometryEdit, table, 256u);
    });
    FinalizeWork(r, chain, changed);
    EncodeDeriveMeshNormals(r, chain, work, normals);
}
// Return an optional polygon repair to record after the next submit reports changed triangles.
std::function<void()> RetessellateGeometry(state::Registry &r, mtl::ComputeChain &chain, const GeometryEditJobs &geometry, std::span<const MeshVertexChanges> changes) {
    const auto &work = r.Resources.get<const GpuBuffers>().GeometryWork;
    std::vector<MeshRetessellation> inputs;
    std::vector<state::Entity> entities;
    for (const auto &[job, change] : std::views::zip(geometry, changes)) {
        if (!change.Retessellate) continue;
        const auto &[entity, edit] = job;
        inputs.push_back({
            .StoreId = *DrawnStoreId(r, entity),
            .Work = &work,
            .Faces = edit.Faces,
            .ChangedVertices = edit.ChangedVertices,
        });
        entities.push_back(entity);
    }
    if (inputs.empty()) return {};
    auto changed = EncodeRetessellation(r, chain, inputs);
    if (std::ranges::none_of(changed, [](const ElementWork &triangles) { return triangles.Storage.Slot != InvalidSlot; })) return {};
    return [&r, &chain, entities = std::move(entities), changed = std::move(changed)] {
        std::vector<std::pair<state::Entity, FaceTriangles>> repairs;
        for (uint32_t i = 0u; i < changed.size(); ++i) {
            if (changed[i].Storage.Slot == InvalidSlot) continue;
            if (const auto count = ElementWorkCount(chain.Scratch, changed[i])) {
                FaceTriangles triangles;
                triangles.Triangles = changed[i];
                triangles.Count = count;
                repairs.emplace_back(entities[i], triangles);
            }
        }
        if (repairs.empty()) return;
        RepairFaceRender(r, chain, repairs);
        for (const auto &[entity, _] : repairs) r.edit<MeshEditWork>(entity).FootprintReady = false;
        chain.Submit();
    };
}

} // namespace

std::function<void()> RefreshEditedPositions(state::Registry &r, mtl::ComputeChain &chain, std::span<const MeshVertexChanges> changes) {
    if (changes.empty()) return {};
    const profile::CpuScope scope{"RefreshEditedPositions"};
    GeometryEditJobs jobs;
    for (const auto &change : changes) jobs.emplace_back(change.Entity, PrepareGeometryEdit(r, change.Entity, change.Ranges));
    const bool footprints_pending = std::ranges::any_of(jobs, [&](const auto &job) { return !r.get<const MeshEditWork>(job.first).FootprintReady; });
    PrepareGeometryFootprints(r, chain, jobs);
    // Complete new footprints before host reads for normal capture and retessellation.
    if (footprints_pending) chain.Submit();
    RecordGeometryEditBatch(r, chain, jobs, changes);
    auto repair = RetessellateGeometry(r, chain, jobs, changes);
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    for (const auto &change : changes) {
        const auto entity = change.Entity;
        InvalidateRayPositions(*buffers.RayGeometry, *DrawnStoreId(r, entity), true);
        auto &work = r.edit<MeshEditWork>(entity);
        work.Modified = work.PreviewActive = true;
        r.emplace_or_replace<MeshLayoutDirty>(entity);
    }
    return repair;
}

void PublishEditedPositions(state::Registry &r, mtl::ComputeChain &chain, std::span<const state::Entity> entities) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto &buffers = r.Resources.get<GpuBuffers>();
    std::vector<state::Entity> changed;
    std::vector<MeshStore::SelectionUpdate> aggregates;
    std::vector<MeshletBoundsRefitJob> refits;
    auto &dirty = meshes.Render().PositionDirty;
    for (const auto entity : entities) {
        auto &w = r.edit<MeshEditWork>(entity);
        const auto candidates = w.Candidates;
        if (!ElementWorkEmpty(buffers.GeometryWork, candidates)) {
            changed.push_back(entity);
            const auto id = *DrawnStoreId(r, entity);
            if (meshes.Get(id).SelectionSummary.Count) {
                auto &update = aggregates.emplace_back(MeshStore::SelectionUpdate{.StoreId = id});
                update.Blocks[0] = WorkBlocks(buffers.GeometryWork, candidates, meshes.Get(id).Vertices.Blocks.Values.Count);
                update.Blocks[2] = WorkBlocks(buffers.GeometryWork, w.Faces, meshes.Get(id).FaceData.Blocks.Values.Count);
            }
            w.Modified = w.PreviewActive = true;
            r.emplace_or_replace<MeshLayoutDirty>(entity);
            const auto &owner = RecordOf(r, entity);
            refits.push_back({&owner, &buffers.GeometryWork, w.Meshlets});
            if (owner.GroupData.Count && !ElementWorkEmpty(buffers.GeometryWork, w.Meshlets)) {
                // Merge the moved clusters into each render block's mask with one capture.
                ForEachWorkBlock(buffers.GeometryWork, w.Meshlets, [&](uint32_t block, auto masks) {
                    constexpr uint32_t BlockMask{(1u << RenderBlockSize) - 1u}, BlocksPerWord{32u / RenderBlockSize}, Blocks{MeshElementBlockSize / RenderBlockSize};
                    for (uint32_t i = 0u; i < Blocks; ++i) {
                        const auto bits = masks[i / BlocksPerWord] >> (i % BlocksPerWord * RenderBlockSize) & BlockMask;
                        const Range word{owner.MeshletData.Blocks.Values.Offset + block * Blocks + i, 1u};
                        if (bits && (bits & ~dirty.Get(word)[0])) dirty.GetMutable(word)[0] |= bits;
                    }
                });
                r.emplace_or_replace<MeshletPositionsDirty>(entity);
                r.emplace_or_replace<MeshDisplayDirty>(entity);
            }
        }
    }
    {
        const profile::CpuScope scope{"PositionRefitPass"};
        RefitCanonicalMeshletBounds(r, chain, refits);
    }
    meshes.UpdateSelection(r, chain, aggregates);
    chain.AfterSubmit([&r, changed] { RefreshElementSelectionSummaries(r, changed); });
}

void LayOutMeshes(state::Registry &r) {
    if (r.view<const MeshLayoutDirty>().empty()) return;
    const profile::CpuScope scope{"LayOutMeshes"};
    const bool edit_mode = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit;
    ForEachDirtyMesh<MeshLayoutDirty>(r, [&](auto mesh) { LayOutMesh(r, edit_mode, mesh); });
    r.clear<MeshLayoutDirty>();
}

void ReleaseMeshLayout(state::Registry &r, state::Entity mesh_entity) {
    const auto &run = r.get<const BoundsRun>(mesh_entity);
    auto &pending = r.Resources.emplace<PendingObjectRemovals>();
    pending.BoundsEntryRanges.push_back(run.Entries);
    pending.DeriveEntryRanges.push_back(run.DeriveEntries);
    pending.PreludeTileRanges.push_back(run.Tiles);
    auto &buffers = r.Resources.get<GpuBuffers>();
    buffers.PosedPositions.Release(run.Positions);
    buffers.PosedNormals.Release(run.Normals);
    buffers.PosedBounds.Release(run.Bounds);
}

void RefreshMeshDisplays(state::Registry &r) {
    const DisplayContext context{r};
    ForEachDirtyMesh<MeshDisplayDirty>(r, [&](auto mesh) {
        if (const auto *mb = TryRecordOf(r, mesh)) RefreshMeshDisplay(r, context, mesh, *mb);
    });
}
