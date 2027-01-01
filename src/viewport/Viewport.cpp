#include "viewport/Viewport.h"
#include "metal/Gpu.h"

#include "render/ViewportSubmission.h"

#include "Camera.h"
#include "Panel.h"
#include "Paths.h"
#include "Profile.h"
#include "action/Errors.h"
#include "animation/AnimationChanges.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "audio/AudioStores.h"
#include "audio/ContactModel.h"
#include "audio/SurfaceContact.h"
#include "graph/AudioGraphs.h"
#include "graph/Cook.h"
#include "graph/GeometryCache.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "graph/NodeTheme.h"
#include "mesh/MeshStores.h"
#include "object/ObjectOps.h"
#include "ops/Evaluate.h"
#include "physics/PhysicsStores.h"
#include "physics/PhysicsSystem.h"
#include "project/Project.h"
#include "render/GpuSceneState.h"
#include "render/Image.h"
#include "render/MaterialPatterns.h"
#include "render/RenderStores.h"
#include "render/SceneUpdates.h"
#include "render/Textures.h"
#include "scene/Collections.h"
#include "scene/Entity.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "snapshot/Workspace.h"
#include "timeline/Timeline.h"
#include "timeline/TimelineTheme.h"
#include "ui/InterfaceTheme.h"
#include "viewport/FrameState.h"
#include "viewport/InteractionComponents.h"
#include "viewport/MaterialPreview.h"
#include "viewport/RenderExtent.h"
#include "viewport/SurfaceFrame.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportConsumerFence.h"
#include "viewport/ViewportEvents.h"
#include "viewport/ViewportScene.h"
#include "viewport/VolumeRender.h"
#include "volume/MeshVolume.h"
#include "volume/VolumeStore.h"

#include "render/GpuBufferOps.h"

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
    const auto *active = r.try_get<const WorkspaceFocus>(state::Document);
    const auto *live = active ? r.try_get<const Viewport>(active->Viewport) : nullptr;
    if (live && Displayed(r, active->Viewport)) return active->Viewport;
    const auto displayed = LowestViewport(r, [&](state::Entity viewport) { return Displayed(r, viewport); });
    return displayed != state::Null ? displayed : FirstViewport(r);
}

std::pair<uvec2, mtl::Extent2D> GetCaptureRegion(const state::Registry &r, state::Entity viewport) {
    const auto full = r.get<const Viewport>(viewport).Targets.Screen->FinalColorImage.Extent;
    const auto output = OutputOf(r, viewport);
    if (output.Fields.Camera == state::Null || output.Exact) return {{0, 0}, full};

    const auto cam_aspect = AspectRatio(LookThroughLens(r, viewport, output));
    const auto ratio = LookThroughFrameRatio(cam_aspect, float(full.Width) / float(full.Height));
    // yuv420p requires even width and height.
    // An aperture ratio rounded down by one ulp must not remove a column from both sides.
    const auto w = uint32_t(std::nextafter(float(full.Height) * cam_aspect * ratio, INFINITY)) & ~1u;
    const auto h = uint32_t(float(full.Height) * ratio) & ~1u;
    return {{(full.Width - w) / 2, (full.Height - h) / 2}, {w, h}};
}

namespace {
// The bytes of an image of the captured region, four per pixel
std::expected<ViewportImageRgba8, std::string> ReadbackRegion(state::Registry &r, state::Entity viewport, mtl::Texture RenderTargets::ScreenT::*image) {
    const auto &targets = r.get<const Viewport>(viewport).Targets;
    if (!targets.Screen) return std::unexpected{"render resources not ready"};
    const auto [offset, extent] = GetCaptureRegion(r, viewport);
    if (extent.Width == 0 || extent.Height == 0) return std::unexpected{"viewport extent is zero"};
    return ViewportImageRgba8{ReadbackImageRgba8(r.Resources.get<const mtl::Context>(), (*targets.Screen).*image, offset.x, offset.y, extent), extent.Width, extent.Height};
}
} // namespace

std::expected<ViewportImageRgba8, std::string> ReadbackViewportImage(state::Registry &r, state::Entity viewport) {
    auto image = ReadbackRegion(r, viewport, &RenderTargets::ScreenT::FinalColorImage);
    if (!image) return image;
    // Swap red and blue for BGRA Format::Color.
    for (size_t i = 0; i < image->Pixels.size(); i += 4) std::swap(image->Pixels[i], image->Pixels[i + 2]);
    return image;
}

std::expected<ViewportDepthMap, std::string> ReadbackViewportDepth(state::Registry &r, state::Entity viewport) {
    // The depth buffer's values are linear in the inverse of the distance, or in the negated distance of a parallel view, and zero where it is clear.
    const auto image = ReadbackRegion(r, viewport, &RenderTargets::ScreenT::VisibilityDepth);
    if (!image) return std::unexpected{image.error()};
    ViewportDepthMap map{std::vector<float>(image->Pixels.size() / sizeof(float)), {image->Width, image->Height}};
    std::memcpy(map.Nearness.data(), image->Pixels.data(), image->Pixels.size());
    if (std::ranges::none_of(map.Nearness, [](float depth) { return depth > 0.f; })) return std::unexpected{"the view shows no surface"};
    NormalizeNearness(map.Nearness);
    return map;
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

void EmplaceCollectionView(state::Registry &r, state::Entity scene) {
    snapshot::ReturnRetained(r, scene);
    EmplaceAbsent<CollectionView>(r, scene);
    if (!r.Restoring) r.emplace<ViewportFilters>(scene);
}
void RemoveCollectionView(state::Registry &r, state::Entity scene) { r.remove<CollectionView>(scene); }

void ReleaseObjectPin(state::Registry &r, state::Entity id) {
    if (r.Restoring || state::IsDerived(id)) return;
    if (const auto *focus = r.try_get<const WorkspaceFocus>(state::Document); focus && focus->PinnedObject == id)
        r.edit<WorkspaceFocus>(state::Document).PinnedObject = state::Null;
}

// A new collection can reuse the ID of a collection on another undo branch.
void ForgetReusedIdentity(state::Registry &r, state::Entity id) {
    if (r.Restoring || state::IsDerived(id)) return;
    ReleaseObjectPin(r, id);
    for (const auto [scene, view] : r.view<const CollectionView>().each())
        if (view.Focus == id) r.edit<CollectionView>(scene).Focus = state::Null;
}

void RemoveViewportTarget(state::Registry &r, state::Entity id) {
    if (r.Restoring || state::IsDerived(id)) return;
    for (const auto [scene, filters] : r.view<const ViewportFilters>().each()) {
        if (filters.Solo != id && !filters.HiddenObjects.contains(id) && !filters.Muted.contains(id)) continue;
        r.patch<ViewportFilters>(scene, [&](auto &v) {
            if (v.Solo == id) v.Solo = state::Null;
            v.HiddenObjects.erase(id);
            v.Muted.erase(id);
        });
    }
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
    r.on_construct<ObjectKind, &ForgetReusedIdentity>();
    r.on_destroy<ObjectKind, &ReleaseObjectPin>();
    r.on_construct<SceneCollection, &ForgetReusedIdentity>();
    r.on_destroy<ObjectKind, &RemoveViewportTarget>();
    r.on_destroy<SceneCollection, &RemoveViewportTarget>();
    r.on_construct<Scene, &EmplaceCollectionView>();
    r.on_destroy<Scene, &RemoveCollectionView>();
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

uint64_t RequestedOutputs(const state::Registry &r, state::Entity viewport) {
    if (const auto *layout = r.get<const Viewport>(viewport).Writing) return layout->Mask;
    if (!r.all_of<RenderOutputs>(state::Document)) return 0;
    return PreviewField(r, viewport).Mask();
}

RenderView CurrentRenderView(const state::Registry &r, state::Entity viewport) {
    auto output = OutputOf(r, viewport);
    if (output.Valid) {
        const auto mask = RequestedOutputs(r, viewport);
        if (mask && !(mask & (ColorPlanes | LightingPlanes))) {
            output.Fields.DisableDof = true;
            if (output.Fields.Shutter != ShutterMode::Open) output.Fields.Shutter = ShutterMode::Current;
        }
    }
    return {ViewCameraOf(r, viewport, output), RenderExtentPx(r, viewport, output), FrameDisplay(r, viewport), output};
}

void ReconcileWorkspace(state::Registry &r) {
    const auto &entries = snapshot::SnapshotTable();
    const auto restore = [&]<typename C>(state::Entity e) {
        entries[state::Type<C>()].Return(r, e, true);
        EmplaceAbsent<C>(r, e);
    };
    for (auto e : r.view<const Scene>()) restore.template operator()<CollectionView>(e);
    for (auto e : r.view<const ViewportScene>()) {
        [&]<typename... Cs>(TypeList<Cs...>) { (restore.template operator()<Cs>(e), ...); }(ViewValues{});
    }
    if (r.valid(state::Document)) {
        restore.template operator()<WorkspaceFocus>(state::Document);
        restore.template operator()<ActionInputs>(state::Document);
    }
}
namespace {
RenderView StepViewport(state::Registry &r, state::Entity viewport) {
    r.edit<Viewport>(viewport).SurfaceError.clear();
    auto view = CurrentRenderView(r, viewport);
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
    } else if (auto &live = r.edit<Viewport>(viewport); live.Targets.Volumes) {
        live.SceneViewUBO.Update(BytesOf(live.Targets.Volumes->Slots), offsetof(SceneViewUBO, Volumes));
    }
}
namespace {
void SubmitFrame(state::Registry &r, state::Entity viewport, const RenderView &view) {
    WriteViewUniforms(r, viewport, view);
    RecordAndSubmitFrame(r, viewport);
}

constexpr bool BlurredPhase(RenderPhase phase) { return phase == RenderPhase::BlurFast || phase == RenderPhase::BlurAccumulate; }

struct BlurSchedule {
    bool Fast{};
    uint32_t Count{};
    double Lo{}, Hi{};
    bool ResolveAtOpen{};
    auto operator<=>(const BlurSchedule &) const = default;
};

BlurSchedule ScheduleOf(const state::Registry &r, const RenderView &view) {
    const auto &display = view.Display;
    const auto &out = view.Output;
    if (WorkbenchShading(display.ViewportShading)) return {};
    const auto &frame = r.Resources.get<const FrameState>();
    const auto &range = r.get<const TimelineRange>(state::Document);
    const auto &playback = r.get<const TimelinePlayback>(state::Document);
    const double time = playback.CurrentFrame;
    const auto mb = EffectiveMotionBlur(display);
    if (const auto camera = out.Fields.Camera; camera != state::Null) {
        const auto &c = r.get<const CameraOptics>(camera);
        const auto mode = mb.Shutter <= 0 ? ShutterMode::Current : out.Fields.Shutter.value_or(ShutterMode::Camera);
        const bool lens = !out.Fields.DisableDof.value_or(false) && c.FStop > 0 && FocusDepth(r, camera, c) > 0;
        const bool shot = out.Valid || lens || c.Open != 0 || c.Close != 0;
        if (shot) {
            if (!display.SampleCamera && !out.Exact) return {};
            const double lo = time + (mode == ShutterMode::Current ? 0 : c.Open) * range.Fps;
            const double hi = mode == ShutterMode::Camera ? time + c.Close * range.Fps : lo;
            if (!std::isfinite(lo) || !std::isfinite(hi) || hi < lo || (hi == time && lo == time && !lens)) return {};
            return {false, lo == hi && !lens ? 1u : MotionBlurSteps(display), lo, hi, mode == ShutterMode::Open && lo != time};
        }
    }
    if ((!display.MotionBlur && !frame.Capturing) || mb.Shutter <= 0 || !(playback.Playing || frame.Scrubbing || frame.Capturing)) return {};
    const bool fast = mb.Method == MotionBlurMethod::Fast;
    const double half = mb.Shutter * .5;
    return {fast, fast ? 2u : MotionBlurSteps(display), std::max(double(range.StartFrame), time - half), std::min(double(range.EndFrame), time + half)};
}

struct ViewRequest {
    state::Entity Viewport;
    RenderView View;
    std::vector<uint32_t> Weights;
    std::optional<SurfaceShutter> Shutter;
};

// The sampled eye and an oblique projection intersect the same point at the focus distance.
SceneViewUBO SampleView(state::Registry &r, const ViewRequest &request, uint32_t i, uint32_t count, double time, bool sample_lens = false) {
    const auto viewport = request.Viewport;
    auto view = request.View;
    const auto e = view.Output.Fields.Camera;
    CameraOptics sampled;
    const auto *cptr = e != state::Null ? &r.get<const CameraOptics>(e) : nullptr;
    if (cptr && sample_lens) {
        sampled = *cptr;
        for (const auto &ch : ChannelsOf(animation::ActiveClip(r, e))) animation::ApplyChannel(sampled, ch, time);
        cptr = &sampled;
    }
    if (cptr) view.Camera = ViewCameraOf(r, viewport, view.Output, cptr);
    if (cptr && count > 1) {
        const auto &c = *cptr;
        const float focus = FocusDepth(r, e, c);
        if (c.FStop > 0 && focus > 0 && !view.Output.Fields.DisableDof.value_or(false)) {
            // Permute radial strata independently of shutter order.
            const uint32_t ring = i % 2 ? count - 1 - i / 2 : i / 2;
            const float radius = c.FocalLength() / (2 * c.FStop) * std::sqrt((float(ring) + .5f) / count);
            const float angle = float(i) * 2.39996323f;
            const vec2 d{radius * std::cos(angle), radius * std::sin(angle)};
            auto &camera = view.Camera;
            camera.Target += camera.Orientation * vec3{d.x, d.y, 0};
            const vec2 slope{-d.x / focus, -d.y / focus};
            if (auto *p = std::get_if<Perspective>(&camera.Data)) p->Offset += slope;
            else camera.Tilt = slope;
        }
    }
    return SceneViewOf(r, viewport, view, i + 1, cptr, time);
}

// Shutter poses borrow the settled draw topology. A point must still belong to
// the same face loop before its position can participate in a motion vector.
struct ShutterGeometry {
    SurfaceOverrides Records;
    mtl::Buffer Vertices, PointData;
    bool Compatible{};
    ShutterGeometry(state::Registry &r, std::span<const state::Entity> meshes, double frame, std::span<Affine> output)
        : Records(r.Resources.get<GpuBuffers>().Ctx), Vertices(Records.Data.Ctx, 0), PointData(Records.Data.Ctx, 0) {
        // A moving cage with skinning needs both sets of controls per sample. Use the full geometry path.
        SurfacePose pose;
        for (const auto mesh : meshes) {
            if (SurfacePoseOf(r, mesh, pose)) return;
        }
        const auto &store = r.Resources.get<const MeshStore>();
        const auto &arena = store.Arenas().Vertices;
        const auto &records = store.Arenas().Render.MeshRecords.Buffer;
        Records.Reset(records.Count<MeshRecord>());
        const auto captured = [&](uint32_t id) -> MeshRecord & {
            return Records.Override(id, records.GetSpan<MeshRecord>({id, 1})).front();
        };
        Vertices.SetUsedSize(arena.Buffer.GetSpan<std::byte>().size());
        ShutterSample shutter{.BaseFrame = double(r.get<const TimelinePlayback>(state::Document).CurrentFrame)};
        if (SampleSurfacePoints(r, meshes, frame, shutter.BaseFrame, Vertices.Slot)) {
            for (const auto mesh : meshes) captured(r.get<const EvaluatedMesh>(mesh).StoreId).VertexSlot = Vertices.Slot;
            Compatible = true;
            return;
        }
        FrameReader{r, meshes}.Read(frame, [&](std::span<const uint32_t> samples) {
            std::unordered_map<const graph::GraphPlacements *, std::vector<Transform>> placed;
            std::vector<std::pair<uint32_t, Range>> fields;
            size_t shape_words = 0;
            auto vertices = Vertices.GetMutableSpan<Vertex>();
            for (size_t i = 0; i < meshes.size(); ++i) {
                if (samples[i] == InvalidOffset) return;
                if (const auto *live = r.try_get<const graph::GraphPlacements>(meshes[i])) {
                    if (shutter.Ids[meshes[i]] != live->SourceIds) return;
                    if (store.Get(samples[i]).Vertices.Count != live->Transforms.size()) return;
                    placed.emplace(live, ReadPlacements(Mesh{store, samples[i]}));
                    continue;
                }
                const auto *live = r.try_get<const EvaluatedMesh>(meshes[i]);
                if (!live) return;
                const auto id = live->StoreId;
                const auto target = store.Get(id).Vertices, source = store.Get(samples[i]).Vertices;
                // Empty on both sides of the shutter means no visible surface needs a vector.
                if (!target.Count && !source.Count) continue;
                if (id >= Records.Count || target.Count != source.Count || arena.LiveBound(target) != target.Count || arena.LiveBound(source) != source.Count ||
                    graph::CacheDomainHash(store, id, Element::Face) != graph::CacheDomainHash(store, samples[i], Element::Face)) return;
                const auto dst = arena.Dense(target);
                if (dst.Offset + dst.Count > vertices.size()) return;
                if (!store.Get(id).PointData.Count || !std::ranges::equal(arena.Get(source), arena.Get(target), {}, &Vertex::Position, &Vertex::Position)) {
                    std::ranges::copy(arena.Get(source), vertices.begin() + dst.Offset);
                    captured(id).VertexSlot = Vertices.Slot;
                }
                if (const auto data = store.Get(samples[i]).PointData; data.Count) {
                    const auto &words = store.Arenas().PointData;
                    const auto sampled = words.Get(data);
                    if (!std::ranges::equal(sampled, words.Get(store.Get(id).PointData))) {
                        fields.emplace_back(id, data);
                        shape_words += data.Count;
                    }
                }
            }
            if (!placed.empty()) {
                for (const auto object : r.view<const PlacedEntities>()) {
                    if (auto it = placed.find(PlacementsOf(r, object)); it != placed.end()) ComposePlacementPose(r, object, it->second, output);
                }
            }
            PointData.SetUsedSize(shape_words * sizeof(uint32_t));
            uint32_t offset = 0;
            for (const auto &[id, data] : fields) {
                std::ranges::copy(store.Arenas().PointData.Get(data), PointData.GetMutableSpan<uint32_t>().begin() + offset);
                captured(id).PointData = {PointData.Slot, offset};
                offset += data.Count;
            }
            Compatible = true; }, &shutter);
    }
};

std::vector<state::Entity> MovingSurfaces(const state::Registry &r) {
    auto timed = TimeDependentMeshes(r);
    std::erase_if(timed, [&](state::Entity e) {
        const auto *volume = r.try_get<const MeshVolume>(e);
        return !r.any_of<EvaluatedMesh, graph::GraphPlacements>(e) || (volume && !volume->Inside);
    });
    return timed;
}

// Split the time-dependent meshes by the vertex handles used in the sharp image.
std::vector<state::Entity> TakeMotionSurfaces(const state::Registry &r, std::vector<state::Entity> &timed) {
    std::vector<state::Entity> moving;
    std::erase_if(timed, [&](state::Entity mesh) {
        const auto *drawn = r.try_get<const EvaluatedMesh>(mesh);
        if (!drawn || !drawn->Deferred) return false;
        moving.push_back(mesh);
        return true;
    });
    // An animated height can start at zero, before the mesh has a pose buffer.
    const bool heights = r.Resources.get<const GpuSceneState>().AnimatedDisplacement;
    for (const auto [mesh, drawn] : r.view<const EvaluatedMesh>().each())
        if (drawn.Deferred && (heights || r.all_of<PosedLayout>(SurfaceMesh(r, mesh)))) moving.push_back(mesh);
    std::ranges::sort(moving);
    return moving;
}

// Only direct point samples preserve correspondence without evaluating the graph.
SurfaceCaches MotionCaches(const state::Registry &r, std::span<const state::Entity> moving) {
    SurfaceCaches caches;
    if (!r.Resources.get<const AnimationChanges>().GraphInputs.empty()) return {};
    for (auto mesh : moving) {
        if (r.any_of<PosedLayout, MeshDisplacement>(SurfaceMesh(r, mesh))) return {};
        const auto &plan = r.get<const graph::CookPlan>(mesh);
        const auto input = graph::SurfaceInput(plan);
        if (input == graph::NoNode || plan.Nodes[input].InBuiltinSubgraph) return {};
        const auto node = plan.Nodes[input].Entity;
        const auto *link = r.try_get<const graph::CacheLink>(node);
        if (!link || !link->PointsOnly || link->Slot != UINT32_MAX) return {};
        caches.emplace(mesh, node);
    }
    return caches;
}

void RenderMotionBlurredFrames(state::Registry &r, BlurSchedule schedule, std::span<ViewRequest> group, const std::function<void()> &read = {}, bool use_cache = true) {
    const mtl::AutoreleaseScope native_scope;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    // Shader values and animated placement attributes can change the grouping of poses during a shutter.
    const auto &scene = r.Resources.get<const GpuSceneState>();
    const double current_frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const bool settled = schedule.Lo == current_frame && schedule.Hi == current_frame;
    auto timed = settled ? std::vector<state::Entity>{} : MovingSurfaces(r);
    const auto &textures = r.Resources.get<const TextureStore>();
    const auto &patterns = r.Resources.get<const MaterialPatterns>();
    const bool animated_images = !textures.Animated.empty();
    const bool sample_material = ((animated_images || patterns.AnimatedNames) && patterns.HasDisplacement) || (!timed.empty() && !r.view<const MeshDisplacement>().empty()) || scene.AnimatedDisplacement || (scene.DisplacementNeeds & (OpNeedsTime | OpNeedsWorld));
    // Fast blur moves the vertices of a mesh, and the fog inside needs the shape of each sample.
    const bool sample_fog = std::ranges::any_of(timed, [&](state::Entity e) { return r.all_of<MeshVolume>(e); });
    const bool surfaces = std::ranges::any_of(r.view<const EvaluatedMesh>(), [&](state::Entity e) { return bool(r.get<const EvaluatedMesh>(e).Deferred); });
    if (schedule.Fast && (animated_images || patterns.AnimatedNames || sample_material || sample_fog)) {
        schedule.Fast = false;
        schedule.Count = MotionBlurSteps(group.front().View.Display);
    }
    const auto [fast, count, lo, hi, at_open] = schedule;
    const auto moving = fast && surfaces ? TakeMotionSurfaces(r, timed) : std::vector<state::Entity>{};
    const auto caches = use_cache && !moving.empty() ? MotionCaches(r, moving) : SurfaceCaches{};
    const auto &range = r.get<const TimelineRange>(state::Document);
    const double settled_pf = r.get<const PlaybackFrame>(state::Document).Value;

    const double last_sample = fast ? hi : lo + (hi - lo) * (1. - .5 / count);
    if (!settled && last_sample <= range.EndFrame) physics::BakeThrough(r, int(std::ceil(last_sample)), range.Fps);

    auto &buffers = r.Resources.get<GpuBuffers>();
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    for (auto &request : group) {
        request.Weights.clear();
        auto &live = r.edit<Viewport>(request.Viewport);
        auto &targets = live.Targets;
        live.IntegrationWeight = count;
        if (moving.empty()) live.BlurSurfaces = {};
        else
            for (auto &endpoint : live.BlurSurfaces)
                if (!endpoint) endpoint = std::make_shared<SurfaceFrame>(buffers.Ctx);
        if (!targets.EnsureMotionBlurResources(ctx, fast)) continue;
        const auto sampled = targets.MotionBlurOutputSampler();
        slots.SetSampler({SlotType::Sampler, live.Samplers.MotionBlurOutput}, sampled.Texture, sampled.Sampler);
        const auto velocity = targets.Nearest(fast ? &targets.MotionBlur->VelocityImage : nullptr);
        slots.SetSampler({SlotType::Sampler, live.Samplers.Velocity}, velocity.Texture, velocity.Sampler);
    }

    const auto sample_time = [&](uint32_t i) { return fast ? (i == 0 ? lo : hi) : lo + (hi - lo) * (double(i) + 0.5) / count; };
    const auto seconds = [&](uint32_t i) { return (sample_time(i) - 1) / range.Fps; };
    // The part of the shutter that a sample shows, for the velocity of voxels.
    const auto shutter_of = [&, moves = UsesOfVolumes(r).Moves](uint32_t i) {
        if (!moves) return vec3{};
        const auto at = [&](uint32_t k) { return float((lo + (hi - lo) * double(k) / count - current_frame) / range.Fps); };
        const auto open = at(fast ? 0 : i), close = at(fast ? count : i + 1);
        return vec3{open, close, fast ? 0.f : (open + close) * .5f};
    };
    const auto restore_frame = [&] {
        EvaluateSceneFrame(r, double(current_frame), EventPass::Render);
        r.edit<PlaybackFrame>(state::Document).Value = settled_pf;
    };
    const auto integrate = [&] {
        schedule.Fast = false;
        schedule.Count = MotionBlurSteps(group.front().View.Display);
        RenderMotionBlurredFrames(r, schedule, group, read);
    };
    const auto render = [&](RenderPhase phase, uint32_t sample = 0) {
        ReserveFrameScratch(r);
        for (const auto &request : group) {
            const auto &[viewport, view, weights, shutter] = request;
            const auto *common = shutter ? &*shutter : nullptr;
            if (sample) {
                auto scene = SampleView(r, request, sample - 1, count, seconds(sample - 1));
                scene.VolumeShutter = shutter_of(sample - 1);
                WriteViewUniforms(r, viewport, view, surfaces ? &scene : nullptr, 0, common);
                r.edit<Viewport>(viewport).SceneViewUBO.Update(BytesOf(scene), GpuBuffers::SceneViewUboOffset(sample));
            } else WriteViewUniforms(r, viewport, view, nullptr, surfaces && phase != RenderPhase::BlurResolve ? uint32_t(weights.size()) : 0u, common);
            if (fast) {
                auto &live = r.edit<Viewport>(viewport);
                live.SceneViewUBO.Update(BytesOf(shutter_of(0)), offsetof(SceneViewUBO, VolumeShutter));
                for (auto [i, endpoint] : std::views::enumerate(live.BlurSurfaces)) {
                    if (!endpoint) continue;
                    if (!live.Surfaces) return integrate();
                    if (!caches.empty()) {
                        if (!SampleCachedMotion(r, *live.Surfaces, *endpoint, caches, sample_time(i), current_frame))
                            return RenderMotionBlurredFrames(r, schedule, group, read, false);
                    } else if (!SampleSurfaceMotion(r, *live.Surfaces, *endpoint, moving)) return integrate();
                }
            }
        }
        for (const auto &request : group) {
            const auto &[viewport, view, weights, shutter] = request;
            auto command = ctx.Begin();
            if (weights.empty() || fast || phase == RenderPhase::BlurResolve) RecordRenderCommandBuffer(r, viewport, command, phase, sample);
            else RecordBlurStepsCommandBuffer(r, viewport, command, weights, phase != RenderPhase::BlurAccumulateFirst);
            SubmitRecordedFrame(r, viewport, std::move(command), fast ? RenderPhase::BlurFast : RenderPhase::BlurAccumulate);
        }
        WaitForRender(r);
    };

    // Bind the live scene throughout an aperture sweep. Only the small view records vary.
    const auto &keys = r.Resources.get<const AnimationChanges>().VisibilityKeys;
    const auto next = std::ranges::upper_bound(keys, (std::min(lo, current_frame) - 1) / range.Fps);
    const bool visibility_changes = next != keys.end() && *next <= (std::max(hi, current_frame) - 1) / range.Fps;
    const bool sample_fields = !settled && (at_open || visibility_changes || sample_material || (animated_images && !CanCaptureFrames(textures, count)));
    const bool stationary = settled || (!animated_images && !sample_fields && timed.empty() && r.view<const PhysicsBodyHandle>().empty() && !r.Resources.get<const AnimationChanges>().SceneAnimated);
    // Each output coalesces identical views independently. Distinct aperture positions can share a pose.
    const auto append = [&](uint32_t i, const GpuBuffers::RenderPose *pose, bool same_pose, const ShutterGeometry *geometry = nullptr) {
        for (auto &request : group) {
            auto &[viewport, view, weights, shutter] = request;
            auto sample = SampleView(r, request, i, count, seconds(i), stationary && !settled && !fast);
            if (pose) pose->ApplyTo(sample);
            if (!fast) sample.VolumeShutter = shutter_of(i);
            if (geometry) sample.SurfaceMeshes = geometry->Records.Slot();
            auto &ubo = r.edit<Viewport>(viewport).SceneViewUBO;
            const auto previous = GpuBuffers::SceneViewUboOffset(weights.size());
            if (same_pose && !weights.empty()) {
                const auto &last = *reinterpret_cast<const SceneViewUBO *>(ubo.Contents().data() + previous);
                if (stationary ? last.ViewProj == sample.ViewProj && last.CameraSlope == sample.CameraSlope && last.ClipPlaneOffset == sample.ClipPlaneOffset && last.ClipPlaneCount == sample.ClipPlaneCount && last.VolumeShutter == sample.VolumeShutter :
                                 std::ranges::equal(BytesOf(last), BytesOf(sample))) {
                    const auto n = ++weights.back();
                    if (last.Exposure != sample.Exposure) {
                        const float gain = std::lerp(last.Exposure, sample.Exposure, 1.f / n);
                        ubo.Update(BytesOf(gain), previous + offsetof(SceneViewUBO, Exposure));
                    }
                    continue;
                }
            }
            weights.push_back(1);
            ubo.Update(BytesOf(sample), GpuBuffers::SceneViewUboOffset(weights.size()));
        }
    };
    if (!fast && stationary) {
        for (uint32_t i = 0; i < count; ++i) append(i, nullptr, true);
        return render(RenderPhase::BlurAccumulate);
    }
    // Project the sharp view and all samples onto one cut for integrated blur.
    // Velocity blur only needs the endpoint controls at the sharp view's locations.
    const bool plan_cut = !fast && surfaces && lo != hi;
    if (plan_cut || (!moving.empty() && caches.empty())) {
        if (plan_cut)
            for (auto &request : group) request.Shutter.emplace();
        bool repeat;
        do {
            project::RenderSnapshot snapshot{project::Session(r)};
            if (plan_cut) {
                ReserveFrameScratch(r);
                for (auto &request : group) {
                    request.Shutter->Samples = 0;
                    auto scene = SceneViewOf(r, request.Viewport, request.View);
                    PrepareSurfaceFrame(r, r.edit<Viewport>(request.Viewport), request.View, scene, {.Collect = &*request.Shutter});
                }
            }
            for (uint32_t i = 0; i < count; ++i) {
                EvaluateSceneFrame(r, sample_time(i), EventPass::SampleGeometry);
                ReserveFrameScratch(r);
                for (auto &request : group) {
                    auto &live = r.edit<Viewport>(request.Viewport);
                    auto scene = SampleView(r, request, i, count, seconds(i));
                    const SurfaceView sample = plan_cut ? SurfaceView{.Collect = &*request.Shutter} :
                        SurfaceView{.Endpoint = live.BlurSurfaces[i].get(), .Moving = moving};
                    PrepareSurfaceFrame(r, live, request.View, scene, sample);
                }
            }
            if (auto result = snapshot.Restore(); !result) action::Fail(r, result.error());
            restore_frame();
            repeat = false;
            if (plan_cut)
                for (auto &request : group) repeat |= request.Shutter->Resolve();
        } while (repeat);
    }
    // A shutter sample may have its own connectivity, shading streams and placement blocks.
    if (!fast && (surfaces || sample_fields || !timed.empty())) {
        project::RenderSnapshot snapshot{project::Session(r)};
        if (lo == hi) {
            EvaluateSceneFrame(r, lo, EventPass::SampleGeometry);
            for (uint32_t i = 0; i < count; ++i) append(i, nullptr, true);
            render(RenderPhase::BlurAccumulateFirst);
        } else
            for (uint32_t i = 0; i < count; ++i) {
                EvaluateSceneFrame(r, sample_time(i), EventPass::SampleGeometry);
                render(i ? RenderPhase::BlurAccumulate : RenderPhase::BlurAccumulateFirst, i + 1);
            }
        // An instantaneous shutter moves the sharp hit as well as the integrated image.
        // Resolve with the matching pose, lights and draw lists before releasing the sample.
        std::exception_ptr failure;
        if (at_open) {
            for (auto &request : group) request.View.Camera = ViewCameraOf(r, request.Viewport, request.View.Output);
            render(RenderPhase::BlurResolve);
            try {
                if (read) read();
            } catch (...) { failure = std::current_exception(); }
        }
        if (auto result = snapshot.Restore(); !result) action::Fail(r, result.error());
        restore_frame();
        if (failure) std::rethrow_exception(failure);
        if (!at_open) render(RenderPhase::BlurResolve);
        return;
    }
    std::vector<ShutterGeometry> geometry;
    const auto poses = !fast && lo == hi ? 1u : count;
    buffers.BlurPoses.reserve(poses);
    size_t captured = 0;
    for (uint32_t i = 0; i < poses; ++i) {
        const auto time = sample_time(i);
        EvaluateSceneFrame(r, time, EventPass::Sample);
        const auto *previous = captured ? &buffers.BlurPoses[captured - 1] : nullptr;
        if (captured == buffers.BlurPoses.size()) buffers.BlurPoses.emplace_back();
        auto &pose = buffers.BlurPoses[captured];
        CaptureRenderPose(r, pose, previous, !timed.empty());
        if (!fast && previous && pose == *previous) {
            append(i, previous, true);
            continue;
        }
        ++captured;
        if (!timed.empty() && !geometry.emplace_back(r, timed, time, pose.Transforms->GetMutableSpan<Affine>()).Compatible) {
            geometry.clear();
            restore_frame();
            return integrate();
        }
        append(i, &pose, false, geometry.empty() ? nullptr : &geometry.back());
    }
    // A zero-width shutter can still need multiple lens positions.
    for (uint32_t i = poses; i < count; ++i) append(i, &buffers.BlurPoses.front(), true);
    restore_frame();
    buffers.BlurPoses.erase(buffers.BlurPoses.begin() + captured, buffers.BlurPoses.end());
    render(fast ? RenderPhase::BlurFast : RenderPhase::BlurAccumulate);
    for (auto &pose : buffers.BlurPoses) pose.Frames.clear();
}
} // namespace

struct OutputMotion {
    GpuBuffers::RenderPose Pose;
    std::optional<ShutterGeometry> Geometry;
    std::unique_ptr<SurfaceFrame> Endpoint;
    SceneViewUBO View;
};

uint32_t SurfaceMotionSlot(const Viewport &viewport) {
    const auto &endpoint = viewport.Motion->Endpoint;
    return endpoint ? endpoint->MotionSlot() : InvalidSlot;
}

void BindSurfaceMotion(state::Registry &r, Viewport &viewport) {
    auto &motion = *viewport.Motion;
    if (!motion.Endpoint || !viewport.Surfaces) return;
    SampleSurfaceMotion(r, *viewport.Surfaces, *motion.Endpoint);
}

const SceneViewUBO &OutputMotionView(const Viewport &viewport) { return viewport.Motion->View; }

namespace {
void SampleOutputMotion(state::Registry &r, state::Entity viewport, const RenderView &view) {
    auto &live = r.edit<Viewport>(viewport);
    if (!view.Output.Valid || !(RequestedOutputs(r, viewport) & OutputBit(OutputChannel::Motion))) {
        live.Motion.reset();
        return;
    }
    if (live.Motion && !live.RenderRequested) return;
    WaitForRender(r);
    const auto now = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const auto settled = r.get<const PlaybackFrame>(state::Document).Value;
    const auto schedule = ScheduleOf(r, view);
    const auto next = (schedule.ResolveAtOpen ? schedule.Lo : double(now)) + 1.;
    const auto fps = r.get<const TimelineRange>(state::Document).Fps;
    auto timed = MovingSurfaces(r);
    auto future = std::make_shared<OutputMotion>();
    const auto moving = TakeMotionSurfaces(r, timed);
    // Polygon shutter geometry cannot address a limit surface. Evaluate its controls in the
    // next frame's scene, then restore the document before taking the ordinary shutter pose.
    if (!moving.empty()) {
        if (live.Motion) future->Endpoint = std::move(live.Motion->Endpoint);
        if (!future->Endpoint) future->Endpoint = std::make_unique<SurfaceFrame>(r.Resources.get<GpuBuffers>().Ctx);
        project::RenderSnapshot snapshot{project::Session(r)};
        EvaluateSceneFrame(r, next, EventPass::SampleGeometry);
        auto scene = SampleView(r, {viewport, view}, 0, 1, (next - 1) / fps);
        PrepareSurfaceFrame(r, r.edit<Viewport>(viewport), view, scene, {.Endpoint = future->Endpoint.get(), .Moving = moving});
        if (auto result = snapshot.Restore(); !result) action::Fail(r, result.error());
        EvaluateSceneFrame(r, now, EventPass::Render);
        r.edit<PlaybackFrame>(state::Document).Value = settled;
    }
    EvaluateSceneFrame(r, next, EventPass::Sample);
    CaptureRenderPose(r, future->Pose, nullptr, !timed.empty());
    future->View = SampleView(r, {viewport, view}, 0, 1, (next - 1) / fps);
    future->Pose.ApplyTo(future->View);
    if (!timed.empty()) {
        auto &geometry = future->Geometry.emplace(r, timed, next, future->Pose.Transforms->GetMutableSpan<Affine>());
        if (geometry.Compatible) future->View.SurfaceMeshes = geometry.Records.Slot();
    }
    EvaluateSceneFrame(r, now, EventPass::Render);
    r.edit<PlaybackFrame>(state::Document).Value = settled;
    r.edit<Viewport>(viewport).Motion = std::move(future);
}
} // namespace

void SubmitViewports(state::Registry &r) {
    const profile::CpuScope scope{"SubmitViewports"};
    std::vector<std::pair<state::Entity, RenderView>> sharp;
    std::map<BlurSchedule, std::vector<ViewRequest>> groups;
    for (const auto viewport : r.view<const Viewport>()) {
        if (!Displayed(r, viewport)) continue;
        const auto view = StepViewport(r, viewport);
        const auto &live = r.get<const Viewport>(viewport);
        if (view.Display != FrameDisplay(r, viewport) || !ViewportImageReady(live)) continue;
        if (live.RenderRequested) SampleOutputMotion(r, viewport, view);
        if (const auto schedule = ScheduleOf(r, view); schedule.Count) {
            if (live.RenderRequested) groups[schedule].push_back({viewport, view});
            continue;
        }
        if (live.RenderRequested || BlurredPhase(live.RecordedPhase) || live.Accumulating(view.Display.RayTracing)) sharp.push_back({viewport, view});
    }
    if (!groups.empty()) {
        // Preserve pending requests on other views across temporary shutter evaluations.
        std::vector<std::tuple<state::Entity, bool, bool>> requests;
        for (const auto [viewport, live] : r.view<const Viewport>().each()) requests.emplace_back(viewport, live.RenderRequested, live.OcclusionStale);
        for (auto &[schedule, group] : groups) RenderMotionBlurredFrames(r, schedule, group);
        for (const auto &[viewport, requested, stale] : requests) {
            auto &live = r.edit<Viewport>(viewport);
            live.RenderRequested = requested || ViewportOverflowed(live);
            live.OcclusionStale = stale;
        }
        for (const auto &request : groups | std::views::values | std::views::join) {
            auto &live = r.edit<Viewport>(request.Viewport);
            live.RenderRequested = ViewportOverflowed(live);
            live.OcclusionStale = false;
        }
    }
    ReserveFrameScratch(r);
    for (const auto &[viewport, view] : sharp) SubmitFrame(r, viewport, view);
    SubmitMaterialPreview(r);
}

bool ViewportsRefining(const state::Registry &r) {
    return std::ranges::any_of(r.view<const Viewport>(), [&](state::Entity viewport) {
        const auto &live = r.get<const Viewport>(viewport);
        return Displayed(r, viewport) && ViewportImageReady(live) && live.Targets.Refinement.Active && !ScheduleOf(r, CurrentRenderView(r, viewport)).Count;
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
    // Borrow process-wide resources through mtl::Gpu to access recompiled versions across documents.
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
    graph::RegisterAudioGraphHandlers(r);
    RegisterAudioStoreHandlers(r);
    RegisterPhysicsStoreHandlers(r);
    InitEntityNames(r);
    RegisterRenderStoreHandlers(r);
    [[maybe_unused]] const auto document = r.create();
    assert(document == state::Document);
    auto &meshes = r.Resources.emplace<MeshStore>(InitRenderStores(r));
    r.Resources.emplace<VolumeStore>(r.Resources.get<mtl::BufferContext>());
    auto &buffers = r.Resources.get<GpuBuffers>();
    buffers.Render = &meshes.Render();
    r.Resources.emplace<action::Errors>();
    r.Resources.emplace<action::Reports>();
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

    // Share the owner's empty world and studio environments.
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
    gpu.erase<SplatPasses>();
    gpu.erase<VolumePasses>();
    gpu.erase<mtl::ProgramRegistry>();
    gpu.erase<Pipelines>();
    gpu.erase<MeshPipelines>();
}

void SetupDocument(state::Registry &r) {
    const auto defaults = [&]<typename... Cs>(TypeList<Cs...>) { (r.emplace_or_replace<Cs>(state::Document), ...); };
    defaults(TypeList<WorkspaceFocus, Interaction, EditMode, ShapeTarget>{});
    r.emplace_or_replace<ViewportTheme>(state::Document, Defaults::ViewportTheme);
    defaults(TypeList<graph::NodeTheme, InterfaceTheme, TimelineTheme, TransformGizmoState, AnisotropicFilter>{});
    physics::ApplySimulationSettings(r, r.emplace_or_replace<PhysicsSimulationSettings>(state::Document));
    defaults(TypeList<AudioOutputMix, Striker, ModalSoundControls, PlaybackFrame, LastEvaluatedFrame, TimelineView, TimelineRange, TimelinePlayback, TimelineNavigation, Animations, BoxSelectState, TransformRoots, EditPrimaries, SelectionFlags, SelectedKeyframes, OutlinerRows>{});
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
    ::AddLight(r, {.Name = "Light", .Transform = {.P = to_y_up_pos(LightLoc)}, .Select = MeshObjectCreateInfo::SelectBehavior::None});
    ::AddCamera(r, {.Name = "Camera", .Transform = {.P = to_y_up_pos(CameraLoc), .R = to_y_up_rot * FromEulerAngles(CameraEulerXYZ)}, .Select = MeshObjectCreateInfo::SelectBehavior::None}, CameraOptics{.Lens = Lens * .001f, .Horizontal = 0, .HalfHeight = SensorX * .0005f * RenderH / RenderW});
}

void DeinitViewport(state::Registry &r) {
    WaitForRender(r);
    // Destroy the preview registry first because it borrows this registry's shading resources.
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
    // Keep the mesh store through MeshHandle destruction for batch release.
    Reset(r.Resources.get<MeshStore>(), r);
    r.clear<MeshHandle>();
    DeinitTextureStores(r);
    r.Resources.erase<MeshStore>();
    DeinitRenderStores(r);
    DeinitEntityNames(r);
}

void PresentViewport(state::Registry &r, state::Entity viewport, const std::function<void()> &read) {
    ProcessComponentEvents(r, EventPass::Settle);
    const auto view = StepViewport(r, viewport);
    if (!ViewportImageReady(r.get<const Viewport>(viewport))) return;
    SampleOutputMotion(r, viewport, view);
    if (const auto schedule = ScheduleOf(r, view); schedule.Count) {
        ViewRequest group[]{{viewport, view}};
        RenderMotionBlurredFrames(r, schedule, group, read);
        if (schedule.ResolveAtOpen) return;
    } else {
        SubmitFrame(r, viewport, view);
        WaitForRender(r);
    }
    if (read) read();
}
