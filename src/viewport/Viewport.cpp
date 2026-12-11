#include "viewport/Viewport.h"
#include "metal/Gpu.h"

#include "render/ViewportSubmission.h"

#include "Panel.h"
#include "Paths.h"
#include "Profile.h"
#include "SortUnique.h"
#include "action/Errors.h"
#include "animation/AnimationData.h"
#include "audio/AudioStores.h"
#include "audio/ContactModel.h"
#include "audio/SurfaceContact.h"
#include "gizmo/GizmoInteraction.h"
#include "graph/Cook.h"
#include "graph/MaterialGraphs.h"
#include "graph/NodeTheme.h"
#include "mesh/MeshCreate.h"
#include "mesh/MeshStores.h"
#include "object/ObjectOps.h"
#include "ops/Evaluate.h"
#include "physics/PhysicsStores.h"
#include "physics/PhysicsSystem.h"
#include "physics/PhysicsTypes.h"
#include "render/GpuSceneState.h"
#include "render/Pipelines.h"
#include "render/RenderStores.h"
#include "render/SceneUpdates.h"
#include "render/Textures.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "snapshot/SnapshotRoles.h"
#include "snapshot/Workspace.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"
#include "timeline/TimelineTheme.h"
#include "ui/InterfaceTheme.h"
#include "viewport/FrameState.h"
#include "viewport/InteractionComponents.h"
#include "viewport/MaterialPreview.h"
#include "viewport/RenderExtent.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportConsumerFence.h"
#include "viewport/ViewportEvents.h"
#include "viewport/ViewportInteractionState.h"
#include "viewport/ViewportScene.h"

#include "render/GpuBufferOps.h"
#include "render/GpuBuffers.h"

Viewport::Viewport(mtl::BufferContext &buffers, mtl::BindlessSet &slots)
    : Samplers(slots),
      SceneViewUBO(buffers, GpuBuffers::ViewUboStride() * (GpuBuffers::MaxBlurSteps + 1), mtl::NoSlot{}),
      WorkspaceLightsUBO(buffers, sizeof(WorkspaceLights), mtl::NoSlot{}),
      MeshletCoarseCount(buffers, sizeof(uint32_t)) {}

bool Displayed(const state::Registry &r, state::Entity viewport) {
    return r.get<const ViewportPanel>(viewport).Open && r.get<const Viewport>(viewport).Shown;
}

namespace {
// The lowest-index viewport that satisfies `accepts`, or null.
state::Entity LowestViewport(const state::Registry &r, auto &&accepts) {
    state::Entity lowest{state::Null};
    for (const auto viewport : r.view<const Viewport>()) {
        if (accepts(viewport) && (lowest == state::Null || state::Index(viewport) < state::Index(lowest))) lowest = viewport;
    }
    return lowest;
}
} // namespace

state::Entity FirstViewport(const state::Registry &r) {
    return LowestViewport(r, [](state::Entity) { return true; });
}

state::Entity FindActiveViewport(const state::Registry &r) {
    const auto *active = r.try_get<const ActiveViewport>(state::Document);
    const auto *live = active ? r.try_get<const Viewport>(active->Viewport) : nullptr;
    if (live && Displayed(r, active->Viewport)) return active->Viewport;
    const auto displayed = LowestViewport(r, [&](state::Entity viewport) { return Displayed(r, viewport); });
    return displayed != state::Null ? displayed : FirstViewport(r);
}

state::Entity SceneOf(const state::Registry &r, state::Entity viewport) {
    return ResolveScene(r, r.get<const ViewportScene>(viewport).Scene);
}

state::Entity ActingScene(const state::Registry &r) {
    const auto viewport = FindActiveViewport(r);
    return viewport == state::Null ? ResolveScene(r, state::Null) : SceneOf(r, viewport);
}

std::vector<state::Entity> ShownScenes(const state::Registry &r) {
    std::vector<state::Entity> scenes;
    for (const auto viewport : r.view<const Viewport>()) {
        if (Displayed(r, viewport)) scenes.push_back(SceneOf(r, viewport));
    }
    if (scenes.empty()) scenes.push_back(ActingScene(r));
    SortUnique(scenes);
    // A document without a scene shows none.
    std::erase(scenes, state::Null);
    return scenes;
}

DisplayUnion VisibleDisplays(const state::Registry &r) {
    DisplayUnion displays;
    for (const auto viewport : r.view<const Viewport>()) {
        if (!Displayed(r, viewport)) continue;
        const auto &display = FrameDisplay(r, viewport);
        const bool overlays = display.ShowOverlays, material = !WorkbenchShading(display.ViewportShading);
        displays.Overlays |= overlays;
        displays.Bones |= overlays && display.Overlays.Bones;
        displays.VertexNormals |= overlays && display.Selection.VertexNormals;
        displays.FaceNormals |= overlays && display.Selection.FaceNormals;
        displays.BoundingBoxes |= display.Selection.BoundingBoxes;
        displays.Wireframe |= display.ViewportShading == ViewportShadingMode::Wireframe;
        displays.AllMaterialShaded &= material;
        if (material && display.DebugChannel != DebugChannel::None) displays.DebugChannels |= 1u << uint32_t(display.DebugChannel);
    }
    return displays;
}

const PBRViewportLighting &ActivePbrLighting(const state::Registry &r, state::Entity viewport, const ViewportDisplay &display) {
    if (display.ViewportShading == ViewportShadingMode::Rendered) return r.get<const RenderedLighting>(viewport).Value;
    return r.get<const MaterialPreviewLighting>(viewport).Value;
}
bool RealTransmission(const state::Registry &r, state::Entity viewport, const ViewportDisplay &display, PbrFeatureMask mesh_features) {
    return !WorkbenchShading(display.ViewportShading) && ActivePbrLighting(r, viewport, display).RealTransmission && HasFeature(mesh_features, PbrFeature::Transmission);
}

void RequestFrame(state::Registry &r, state::Entity viewport) {
    auto &live = r.edit<Viewport>(viewport);
    live.RenderRequested = live.OcclusionStale = true;
}

template<> WorkspaceLights ViewDefault<WorkspaceLights>() { return Defaults::WorkspaceLights; }

namespace {

template<typename C> void EmplaceAbsent(state::Registry &r, state::Entity e) {
    if (!r.all_of<C>(e)) r.emplace<C>(e, ViewDefault<C>());
}

void EmplaceViewport(state::Registry &r, state::Entity viewport) {
    snapshot::ReturnRetained(r, viewport);
    [&]<typename... Cs>(TypeList<Cs...>) { (EmplaceAbsent<Cs>(r, viewport), ...); }(ViewValues{});
    r.emplace<Viewport>(viewport, r.Resources.get<GpuBuffers>().Ctx, r.Resources.get<mtl::BindlessSet>());
}

void RemoveViewport(state::Registry &r, state::Entity viewport) {
    [&]<typename... Cs>(TypeList<Cs...>) { r.remove<Cs..., Viewport>(viewport); }(ViewValues{});
}

// The live UI frame stops sampling the viewport's images before they go.
void WaitForViewportConsumer(state::Registry &r, state::Entity) {
    (void)r.Resources.get<const mtl::Context>().Wait(r.Resources.get<const ViewportConsumerFence>().Value);
}

void RegisterViewportHandlers(state::Registry &r) {
    r.on_construct<ViewportScene, &EmplaceViewport>();
    r.on_destroy<ViewportScene, &RemoveViewport>();
    r.on_destroy<Viewport, &WaitForViewportConsumer>();
}

void ApplyPresentation(ViewportDisplay &display, MaterialPreviewLighting &preview, RenderedLighting &rendered, PresentationLighting lighting) {
    const auto mode = lighting == PresentationLighting::MaterialPreview ? ViewportShadingMode::MaterialPreview : ViewportShadingMode::Rendered;
    display.ViewportShading = display.FillMode = mode;
    display.ShowOverlays = false;
    switch (lighting) {
        case PresentationLighting::MaterialPreview:
            preview.Value.WorldOpacity = 1.f;
            break;
        case PresentationLighting::SceneImageLight:
            rendered.Value.UseSceneWorld = true;
            break;
        case PresentationLighting::SceneLights:
            rendered.Value.UseSceneWorld = false;
            rendered.Value.WorldOpacity = 1.f;
            break;
    }
}
} // namespace

void TakePendingViewSetup(state::Registry &r, state::Entity viewport) {
    const auto *setup = r.try_get<const PendingViewSetup>(state::Document);
    if (!setup) return;
    auto camera = r.get<const ViewCameraState>(viewport);
    auto display = r.get<const ViewportDisplay>(viewport);
    auto preview = r.get<const MaterialPreviewLighting>(viewport);
    auto rendered = r.get<const RenderedLighting>(viewport);
    if (setup->WorldOpacity) rendered.Value.WorldOpacity = *setup->WorldOpacity;
    SetLookThrough(r, camera, setup->LookThroughEntity);
    if (setup->Presentation) ApplyPresentation(display, preview, rendered, *setup->Presentation);
    r.remove<PendingViewSetup>(state::Document);
    r.replace_if_changed(viewport, camera);
    r.replace_if_changed(viewport, display);
    r.replace_if_changed(viewport, preview);
    r.replace_if_changed(viewport, rendered);
}

const ViewportDisplay &FrameDisplay(const state::Registry &r, state::Entity viewport) {
    const auto &live = r.get<const Viewport>(viewport);
    return live.Compiling ? live.Shading.Display : r.get<const ViewportDisplay>(viewport);
}

RenderView CurrentRenderView(const state::Registry &r, state::Entity viewport) {
    return {ViewCameraOf(r, viewport), RenderExtentPx(r, viewport), FrameDisplay(r, viewport)};
}

void ReconcileWorkspace(state::Registry &r) {
    const auto &entries = snapshot::SnapshotTable();
    const auto restore = [&]<typename C>(state::Entity e) {
        entries[state::Type<C>()].Return(r, e, true);
        EmplaceAbsent<C>(r, e);
    };
    for (auto e : r.view<const ViewportScene>()) {
        [&]<typename... Cs>(TypeList<Cs...>) { (restore.template operator()<Cs>(e), ...); }(ViewValues{});
    }
    if (r.valid(state::Document)) {
        restore.template operator()<ActiveViewport>(state::Document);
        restore.template operator()<ActionInputs>(state::Document);
    }
}
namespace {
RenderView StepViewport(state::Registry &r, state::Entity viewport) {
    const auto view = CurrentRenderView(r, viewport);
    if (const auto &live = r.get<const Viewport>(viewport); live.RenderedScene != SceneOf(r, viewport) || live.FrameView != view) RequestFrame(r, viewport);
    StepShading(r, viewport, view.Display);
    if (SyncViewportRenderResources(r, viewport, uvec2{view.Extent.x, view.Extent.y})) RequestFrame(r, viewport);
    return view;
}

} // namespace
void PrepareSelectionViewport(state::Registry &r, state::Entity viewport) {
    WriteViewUniforms(r, viewport, StepViewport(r, viewport));
    if (r.get<const Viewport>(viewport).RenderRequested) {
        RecordAndSubmitFrame(r, viewport, RenderPhase::Prepare);
        WaitForRender(r);
    }
}
namespace {
void SubmitFrame(state::Registry &r, state::Entity viewport, const RenderView &view) {
    WriteViewUniforms(r, viewport, view);
    RecordAndSubmitFrame(r, viewport);
}

bool MotionBlurActive(const state::Registry &r, state::Entity viewport) {
    const auto &display = FrameDisplay(r, viewport);
    if (display.ViewportShading != ViewportShadingMode::MaterialPreview && display.ViewportShading != ViewportShadingMode::Rendered) return false;
    const auto &frame_state = r.Resources.get<const FrameState>();
    if (!display.MotionBlur && !frame_state.Capturing) return false;
    if (EffectiveMotionBlur(display).Shutter <= 0.f) return false;
    return r.get<const TimelinePlayback>(state::Document).Playing || frame_state.Scrubbing || frame_state.Capturing;
}

constexpr bool BlurredPhase(RenderPhase phase) { return phase == RenderPhase::BlurFast || phase == RenderPhase::BlurAccumulate; }

struct BlurSchedule {
    bool Fast;
    uint32_t Count;
    float Lo, Hi;
    bool operator==(const BlurSchedule &) const = default;
};

BlurSchedule ScheduleOf(const state::Registry &r, state::Entity viewport) {
    const auto &display = FrameDisplay(r, viewport);
    const auto mb = EffectiveMotionBlur(display);
    const bool fast = mb.Method == MotionBlurMethod::Fast;
    const auto &range = r.get<const TimelineRange>(state::Document);
    const int current_frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const float half = mb.Shutter * 0.5f;
    return {
        .Fast = fast,
        .Count = fast ? 2u : MotionBlurSteps(display),
        .Lo = std::max(float(range.StartFrame), float(current_frame) - half),
        .Hi = std::min(float(range.EndFrame), float(current_frame) + half),
    };
}

void RenderMotionBlurredFrames(state::Registry &r, BlurSchedule schedule, std::span<const state::Entity> group) {
    const mtl::AutoreleaseScope native_scope;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    const auto [fast, count, lo, hi] = schedule;
    const auto &range = r.get<const TimelineRange>(state::Document);
    const int current_frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const float settled_pf = r.get<const PlaybackFrame>(state::Document).Value;

    const float last_sample = fast ? hi : lo + (hi - lo) * (1.f - 0.5f / float(count));
    physics::BakeThrough(r, int(std::ceil(last_sample)), range.Fps);

    auto &buffers = r.Resources.get<GpuBuffers>();
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    for (const auto viewport : group) {
        auto &live = r.edit<Viewport>(viewport);
        auto &targets = live.Targets;
        if (!targets.EnsureMotionBlurResources(ctx, fast)) continue;
        const auto sampled = targets.MotionBlurOutputSampler();
        slots.SetSampler({SlotType::Sampler, live.Samplers.MotionBlurOutput}, sampled.Texture, sampled.Sampler);
        const auto velocity = targets.Nearest(fast ? &targets.MotionBlur->VelocityImage : nullptr);
        slots.SetSampler({SlotType::Sampler, live.Samplers.Velocity}, velocity.Texture, velocity.Sampler);
    }

    const auto evaluate_at = [&](float pf, EventPass pass) {
        {
            const profile::CpuScope scope{"SamplePoses"};
            physics::SamplePosesAtFrame(r, pf);
        }
        r.edit<PlaybackFrame>(state::Document).Value = pf;
        ProcessComponentEvents(r, pass);
    };

    std::vector<uint32_t> sample_weights;
    sample_weights.reserve(count);
    buffers.BlurPoses.reserve(count);
    const auto same_buffer = [](const mtl::Buffer &a, const mtl::Buffer &b) {
        return a.UsedSize == b.UsedSize && (a.UsedSize == 0 || std::memcmp(a.Contents().data(), b.Contents().data(), a.UsedSize) == 0);
    };
    for (uint32_t i = 0; i < count; ++i) {
        const float time = fast ? (i == 0 ? lo : hi) : lo + (hi - lo) * (float(i) + 0.5f) / float(count);
        evaluate_at(time, EventPass::Sample);
        if (!fast && !sample_weights.empty()) {
            const auto &previous = buffers.BlurPoses[sample_weights.size() - 1];
            const auto previous_offset = GpuBuffers::SceneViewUboOffset(sample_weights.size());
            const bool same_views = std::ranges::all_of(group, [&](state::Entity viewport) {
                auto current_view = SceneViewOf(r, viewport, CurrentRenderView(r, viewport));
                previous.ApplyTo(current_view, SceneOf(r, viewport));
                const auto &previous_view = *reinterpret_cast<const SceneViewUBO *>(r.get<const Viewport>(viewport).SceneViewUBO.Contents().data() + previous_offset);
                return std::memcmp(&previous_view, &current_view, sizeof(current_view)) == 0; // NOLINT(bugprone-suspicious-memory-comparison)
            });
            if (same_views &&
                same_buffer(previous.Transforms, buffers.Instances.TransformBuffer) &&
                same_buffer(previous.ArmatureDeform, buffers.ArmatureDeformBuffer.Buffer) &&
                same_buffer(previous.MorphWeights, buffers.MorphWeightBuffer.Buffer) &&
                same_buffer(*previous.Materials, r.Resources.get<const MaterialRecords>()) &&
                std::ranges::all_of(previous.Lights, [&](const auto &lights) { return same_buffer(lights.second, r.get<const SceneBuffers>(lights.first).Lights); })) {
                ++sample_weights.back();
                continue;
            }
        }
        const uint32_t instance = uint32_t(sample_weights.size()) + 1u;
        if (buffers.BlurPoses.size() < instance) buffers.BlurPoses.emplace_back(buffers.Ctx);
        auto &pose = buffers.BlurPoses[instance - 1u];
        CaptureRenderPose(r, pose, instance > 1u ? &buffers.BlurPoses[instance - 2u] : nullptr);
        for (const auto viewport : group) {
            auto view = SceneViewOf(r, viewport, CurrentRenderView(r, viewport));
            pose.ApplyTo(view, SceneOf(r, viewport));
            r.edit<Viewport>(viewport).SceneViewUBO.Update(BytesOf(view), GpuBuffers::SceneViewUboOffset(instance));
        }
        sample_weights.push_back(1u);
    }
    evaluate_at(float(current_frame), EventPass::Render);
    buffers.BlurPoses.erase(buffers.BlurPoses.begin() + sample_weights.size(), buffers.BlurPoses.end());
    r.edit<PlaybackFrame>(state::Document).Value = settled_pf;
    ReserveFrameScratch(r);
    for (const auto viewport : group) {
        WriteViewUniforms(r, viewport, CurrentRenderView(r, viewport));
        auto command = ctx.Begin();
        if (fast) RecordRenderCommandBuffer(r, viewport, command, RenderPhase::BlurFast);
        else RecordBlurStepsCommandBuffer(r, viewport, command, sample_weights);
        SubmitRecordedFrame(r, viewport, std::move(command), fast ? RenderPhase::BlurFast : RenderPhase::BlurAccumulate);
    }
    WaitForRender(r);
}
} // namespace

void SubmitViewports(state::Registry &r) {
    const profile::CpuScope scope{"SubmitViewports"};
    std::vector<std::pair<state::Entity, RenderView>> displayed;
    for (const auto viewport : r.view<const Viewport>()) {
        if (!Displayed(r, viewport)) continue;
        // A change of the display the viewport's frames draw with waits for the next frame, whose scene state follows it.
        if (const auto view = StepViewport(r, viewport); view.Display == FrameDisplay(r, viewport)) displayed.emplace_back(viewport, view);
    }

    std::vector<state::Entity> blurring;
    for (const auto &[viewport, _] : displayed) {
        auto &live = r.edit<Viewport>(viewport);
        if (!ViewportImageReady(live)) continue;
        if (MotionBlurActive(r, viewport)) {
            if (live.RenderRequested) blurring.push_back(viewport);
        } else if (BlurredPhase(live.RecordedPhase)) {
            live.RenderRequested = true;
        }
    }
    if (!blurring.empty()) {
        std::vector<std::tuple<state::Entity, bool, bool>> requests;
        for (const auto [viewport, live] : r.view<const Viewport>().each()) requests.emplace_back(viewport, live.RenderRequested, live.OcclusionStale);
        for (auto remaining = blurring; !remaining.empty();) {
            const auto schedule = ScheduleOf(r, remaining.front());
            const auto shared = std::ranges::partition(remaining, [&](state::Entity viewport) { return ScheduleOf(r, viewport) != schedule; });
            const std::vector<state::Entity> group{shared.begin(), shared.end()};
            remaining.erase(shared.begin(), shared.end());
            RenderMotionBlurredFrames(r, schedule, group);
        }
        for (const auto &[viewport, requested, stale] : requests) {
            auto &live = r.edit<Viewport>(viewport);
            // The blurred frames draw what their viewports asked for, and a completion that found a viewport overflowed asks again.
            const bool blurred = std::ranges::contains(blurring, viewport);
            live.RenderRequested = (!blurred && requested) || ViewportOverflowed(live);
            live.OcclusionStale = !blurred && stale;
        }
    }
    std::vector<std::pair<state::Entity, RenderView>> sharp;
    for (const auto &[viewport, view] : displayed) {
        const auto &live = r.get<const Viewport>(viewport);
        const bool accumulating = (view.Display.RayTracing.Enabled && view.Display.RayTracing.Denoise && live.Targets.RayTracing && live.Targets.RayTracing->Frames > 0 && live.Targets.RayTracing->Frames < std::clamp<uint32_t>(view.Display.RayTracing.RefinementFrames, 1, 4096)) ||
            (live.Targets.Shadows && live.Targets.Shadows->Refining);
        if ((live.RenderRequested || accumulating) && ViewportImageReady(live) && !MotionBlurActive(r, viewport)) sharp.emplace_back(viewport, view);
    }
    ReserveFrameScratch(r);
    for (const auto &[viewport, view] : sharp) SubmitFrame(r, viewport, view);
    SubmitMaterialPreview(r);
}

bool ViewportsRefining(const state::Registry &r) {
    return std::ranges::any_of(r.view<const Viewport>(), [&](state::Entity viewport) {
        const auto &live = r.get<const Viewport>(viewport);
        return Displayed(r, viewport) && ViewportImageReady(live) && !MotionBlurActive(r, viewport) && live.Targets.Shadows && live.Targets.Shadows->Refining;
    });
}

bool AwaitingPipelines(const state::Registry &r) {
    const auto *preview = r.Resources.find<MaterialPreviewScene>();
    return (preview && preview->Shown && preview->R->get<const Viewport>(preview->Viewport).Compiling) ||
        std::ranges::any_of(r.view<const Viewport>(), [&](state::Entity viewport) { return Displayed(r, viewport) && r.get<const Viewport>(viewport).Compiling; });
}

bool RayTracingActive(const Viewport &viewport) {
    const auto uniforms = viewport.SceneViewUBO.GetSpan<SceneViewUBO>();
    return !uniforms.empty() && uniforms.front().RayActive != 0u;
}

void InitEngine(state::Registry &r, state::Registry *shading_owner) {
    // The registry borrows what the mtl::Gpu holds for the whole process, and reaches what the mtl::Gpu recompiles through it.
    auto &gpu = r.Resources.get<mtl::Gpu>();
    const auto &ctx = r.Resources.borrow(gpu.get<mtl::Context>());
    r.Resources.borrow(gpu.emplace<mtl::LibraryCache>(ctx, Paths::Shaders(), Paths::Base() / "cache" / "Pipelines.mtl4a", mtl::ArchiveMode::Read, Paths::UserData() / "cache" / "pipelines"));
    r.Resources.borrow(gpu.emplace<ViewportConsumerFence>());
    InitRenderStoreContext(r, ctx, shading_owner);
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    if (!gpu.find<MeshPipelines>()) GetMeshPipelines(r).PrewarmAsync();
    physics::Init(r);
    RegisterSceneComponentHandlers(r);
    snapshot::BindRetention(r);
    RegisterViewportHandlers(r);

    RegisterMeshStoreHandlers(r);
    RegisterGraphHandlers(r);
    graph::RegisterMaterialGraphHandlers(r);
    RegisterAudioStoreHandlers(r);
    RegisterPhysicsStoreHandlers(r);
    InitEntityNames(r);
    RegisterRenderStoreHandlers(r);
    [[maybe_unused]] const auto document = r.create();
    assert(document == state::Document);
    auto &meshes = r.Resources.emplace<MeshStore>(InitRenderStores(r));
    auto &buffers = r.Resources.get<GpuBuffers>();
    buffers.Render = &meshes.Render();
    r.Resources.emplace<action::Errors>();
    r.Resources.emplace<action::Reports>();
    // These engine resources outlive documents.
    const auto &sel_slots = r.Resources.emplace<SelectionSlots>(slots);
    slots.SetBuffer(sel_slots.ObjectPickKey, *buffers.ObjectPickKeys);
    slots.SetBuffer(sel_slots.ElementPickKey, *buffers.ElementPickKey);
    slots.SetBuffer(sel_slots.ElementPickId, *buffers.ElementPickId);
    slots.SetBuffer(sel_slots.ObjectPickSeenBits, *buffers.ObjectPickSeenBitset);
    slots.SetBuffer(sel_slots.ObjectBoxBitset, *buffers.ObjectBoxBitset);
    r.Resources.emplace<GpuSceneState>();
    r.Resources.emplace<FrameState>().ShaderEpoch = gpu.get<const mtl::LibraryCache>().Epoch;
    r.Resources.emplace<ViewportRenderResources>();
    r.Resources.emplace<PanelsState>();

    // A borrowed environment store holds its owner's empty world and studio environments.
    if (shading_owner) return;
    auto &environments = r.Resources.get<EnvironmentStore>();
    const auto images_dir = Paths::Res() / "images";
    // Blender's default world background color in linear RGB, as a flat ambient-only IBL for scenes without a world.
    environments.EmptySceneWorld = BuildFlatColorEnvironment(ctx, slots, vec3{0.05f}, "EmptySceneWorld");

    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator{images_dir / "studiolights" / "world", ec}) {
        if (entry.path().extension() == ".hdr") {
            environments.Hdris.emplace_back(HdriEntry{.Name = entry.path().stem().string(), .Path = entry.path()});
        }
    }
    std::ranges::sort(environments.Hdris, {}, &HdriEntry::Name);
}

void DropCompiledShaders(mtl::Gpu &gpu) {
    gpu.get<mtl::LibraryCache>().Clear();
    gpu.erase<ops::Drivers>();
    gpu.erase<PatternPasses>();
    gpu.erase<mtl::ProgramRegistry>();
    gpu.erase<Pipelines>();
    gpu.erase<MeshPipelines>();
}

void SetupDocument(state::Registry &r) {
    const auto defaults = [&]<typename... Cs>(TypeList<Cs...>) { (r.emplace_or_replace<Cs>(state::Document), ...); };
    defaults(TypeList<ActiveViewport, Interaction, EditMode>{});
    r.emplace_or_replace<ViewportTheme>(state::Document, Defaults::ViewportTheme);
    defaults(TypeList<graph::NodeTheme, InterfaceTheme, TimelineTheme, EnabledInteractionModes, TransformGizmoState, AnisotropicFilter>{});
    physics::ApplySimulationSettings(r, r.emplace_or_replace<PhysicsSimulationSettings>(state::Document));
    defaults(TypeList<AudioOutputMix, Striker, ModalSoundControls, PlaybackFrame, LastEvaluatedFrame, TimelineView, TimelineRange, TimelinePlayback, TimelineNavigation, Animations, BoxSelectState, GizmoInteraction, TransformRoots, EditPrimaries, SelectionFlags, SelectedKeyframes, OutlinerRows>{});
    SurfaceSetupDocument(r);
}

void AddDefaultSceneContent(state::Registry &r) {
    AddMeshPrimitive(r, primitive::Cube{}, MeshObjectCreateInfo{.Name = "Cube"});

    // Match Blender's startup scene in its Z-up, negative-Y-forward frame.
    constexpr vec3 LightLoc{4.07625, 1.00545, 5.90386}, CameraLoc{7.358891, -6.925791, 4.958309}, CameraEulerXYZ{1.109319, 0, 0.815801};
    constexpr float Lens{50}, SensorX{36}, RenderW{16}, RenderH{9};
    // Blender Z-up to MeshEditor Y-up is a -90° rotation about +X, mapping (x, y, z) to (x, z, -y).
    const auto to_y_up_pos = [](vec3 v) { return vec3{v.x, v.z, -v.y}; };
    const quat to_y_up_rot = AngleAxis(-std::numbers::pi_v<float> / 2.f, vec3{1, 0, 0});
    // Matches the Blender glTF exporter's yvof_blender_to_gltf, which fits horizontally since the render aspect exceeds the sensor aspect.
    const float hfov = 2 * std::atan(SensorX / (2 * Lens));
    const float yfov = 2 * std::atan(std::tan(hfov * 0.5) * RenderH / RenderW);

    ::AddLight(r, {.Name = "Light", .Transform = {.P = to_y_up_pos(LightLoc)}, .Select = MeshObjectCreateInfo::SelectBehavior::None});
    ::AddCamera(r, {.Name = "Camera", .Transform = {.P = to_y_up_pos(CameraLoc), .R = to_y_up_rot * FromEulerAngles(CameraEulerXYZ)}, .Select = MeshObjectCreateInfo::SelectBehavior::None}, Perspective{.FieldOfViewRad = yfov, .FarClip = 1000, .NearClip = DefaultPerspectiveNearClip});
}

void DeinitViewport(state::Registry &r) {
    // The preview registry draws with this registry's shading, so it goes first.
    r.Resources.erase<MaterialPreviewScene>();
    r.Resources.erase<ViewportRenderResources>();
    r.Resources.erase<SelectionSlots>();
    r.clear<Viewport>();
    r.clear<SceneBuffers>();
    r.Resources.erase<FrameState>();
    r.Resources.erase<GpuSceneState>();
    physics::Deinit(r);
    if (r.valid(state::Document)) r.destroy(state::Document);
    r.Resources.erase<snapshot::Retention>();
    // The store releases every mesh in one batch, and MeshHandle destruction still needs it present.
    Reset(r.Resources.get<MeshStore>(), r);
    r.clear<MeshHandle>();
    DeinitTextureStores(r);
    r.Resources.erase<MeshStore>();
    DeinitRenderStores(r);
    DeinitEntityNames(r);
}

void PresentViewport(state::Registry &r, state::Entity viewport) {
    ProcessComponentEvents(r, EventPass::Settle);
    const auto view = StepViewport(r, viewport);
    if (!ViewportImageReady(r.get<const Viewport>(viewport))) return;
    if (MotionBlurActive(r, viewport)) {
        const state::Entity group[]{viewport};
        RenderMotionBlurredFrames(r, ScheduleOf(r, viewport), group);
    } else {
        SubmitFrame(r, viewport, view);
        WaitForRender(r);
    }
}
