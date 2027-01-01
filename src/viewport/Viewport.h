#pragma once

#include "gpu/PbrFeature.h"
#include "render/RayTracingScene.h"
#include "render/RenderTargets.h"
#include "viewport/OutputLayout.h"
#include "viewport/RenderView.h"
#include "viewport/VideoRecording.h"
#include "viewport/ViewportRenderGpu.h"

struct OutputMotion;
struct SurfaceFrame;
struct FrameShading {
    // Last display with available pipelines and its specialization features
    ViewportDisplay Display;
    PbrFeatureMask Features{};
};

struct Viewport {
    Viewport(mtl::BufferContext &, mtl::BindlessSet &);

    // Update each UI frame and always enable without a UI.
    bool Shown{true};
    // Allocate overlay, outline and wire targets only when enabled.
    // Set before the viewport first sizes its targets.
    bool Overlays{true};
    // Reuse display and features from Shading while pipelines compile.
    bool Compiling{false};
    state::Entity RenderedScene{state::Null};
    std::optional<VideoRecording> Recording{};

    RenderTargets Targets;
    // Only a writer holds an output layout. Inspection derives a single channel from the current selection.
    const OutputLayout *Writing{};
    std::shared_ptr<OutputMotion> Motion;
    std::shared_ptr<SurfaceFrame> Surfaces;
    std::array<std::shared_ptr<SurfaceFrame>, 2> BlurSurfaces;
    std::string SurfaceError;
    uint64_t OutputInstances{};
    bool Accumulating(const RayTracingSettings &ray) const {
        const auto &rt = Targets.RayTracing;
        return Targets.Refinement.Active || (ray.Enabled && ray.Denoise && rt && rt->Frames && rt->Frames < std::clamp(ray.RefinementFrames, 1u, 4096u));
    }
    std::unique_ptr<mtl::Buffer> OutputPixels;
    std::unique_ptr<RayTracingScene> Rays;
    RenderSamplerSlots Samplers;
    // The live view at instance zero and one aligned instance per motion-blur step.
    mtl::Buffer SceneViewUBO;
    std::optional<mtl::Buffer> ClipPlanes;
    mtl::Buffer WorkspaceLightsUBO;
    // Count coarse clusters selected during classification in the last cull.
    mtl::Buffer MeshletCoarseCount;
    RenderView FrameView{}; // Instance zero of SceneViewUBO
    FrameShading Shading;
    uint32_t IntegrationWeight{1};
    RenderPhase RecordedPhase{RenderPhase::Full}; // Preserve the last submitted phase across pick preparation.
    bool RenderRequested{true};
    // A change since the last submitted frame can reveal geometry the depth pyramid occludes.
    bool OcclusionStale{true};
};

// Request a new frame and invalidate the depth pyramid.
void RequestFrame(state::Registry &, state::Entity viewport);
uint64_t RequestedOutputs(const state::Registry &, state::Entity);
const SceneViewUBO &OutputMotionView(const Viewport &);
// Use the previous display during pipeline compilation.
const ViewportDisplay &FrameDisplay(const state::Registry &, state::Entity viewport);
RenderView CurrentRenderView(const state::Registry &, state::Entity viewport);
// Include visible material previews in compilation checks.
bool AwaitingPipelines(const state::Registry &);
void PrepareSelectionViewport(state::Registry &, state::Entity viewport);
void ReconcileWorkspace(state::Registry &);

// Only drawn open panels render and contribute to mesh display flags.
bool Displayed(const state::Registry &, state::Entity viewport);
// The lowest-index viewport, or null without one.
state::Entity FirstViewport(const state::Registry &);
// Prefer the active displayed viewport, then lowest displayed index, then lowest index overall or null.
state::Entity FindActiveViewport(const state::Registry &);
state::Entity SceneOf(const state::Registry &, state::Entity viewport);
// The active viewport's scene, or the lowest-index scene without a viewport.
state::Entity ActingScene(const state::Registry &);
// Return distinct displayed scenes by entity index or the acting scene if none are displayed.
std::vector<state::Entity> ShownScenes(const state::Registry &);

struct DisplayUnion;
DisplayUnion VisibleDisplays(const state::Registry &);

// Use Rendered lighting in Rendered mode and Material Preview lighting elsewhere.
const PBRViewportLighting &ActivePbrLighting(const state::Registry &, state::Entity viewport, const ViewportDisplay &);
bool RealTransmission(const state::Registry &, state::Entity viewport, const ViewportDisplay &, PbrFeatureMask mesh_features);

// Borrow shading materials from the owner when supplied.
void InitEngine(state::Registry &, state::Registry *shading_owner = nullptr);
// Invalidate compiled shaders on mtl::Gpu for recompilation at each registry's next update.
void DropCompiledShaders(mtl::Gpu &);
void DeinitViewport(state::Registry &);

void InitViewportMedia(state::Registry &);

// Step every displayed viewport and submit requested frames asynchronously.
// Call WaitForRender() before the ImGui frame samples the final images.
void SubmitViewports(state::Registry &);
// Consume the pending document view setup.
// Follow a newly added camera later in the same update.
void TakePendingViewSetup(state::Registry &, state::Entity viewport);

void SetupDocument(state::Registry &);

void AddDefaultSceneContent(state::Registry &);

// Call after SubmitViewports, inside the viewport's Begin block.
// `active` marks the document's active viewport, whose overlay draws the gesture guides.
void DisplayViewport(state::Registry &, state::Entity viewport, bool active);
void WaitForRender(state::Registry &);

// Present the current scene synchronously at viewport size after headless replay.
// Read the completed frame before releasing its sampled pose.
void PresentViewport(state::Registry &, state::Entity viewport, const std::function<void()> &read = {});

bool ViewportImageReady(const Viewport &);
// Report dropped fragments or ray samples after increasing storage.
bool ViewportOverflowed(const Viewport &);
// Redraw until every ready image fits its buffers.
void CompleteViewportImages(state::Registry &);
bool ViewportsRefining(const state::Registry &);
// Redraw until every ready image reaches the final soft shadow refinement.
void ConvergeViewportImages(state::Registry &);
bool RayTracingActive(const Viewport &);

// Record HEVC video or audio-only WAV.
// A look-through camera records only the framed region inside the dimmed overlay.
// Resizing or changing look-through state after capture begins stops recording.
// `with_audio` also records the master output into the video.
void StartRecording(state::Registry &, state::Entity viewport, const std::filesystem::path &, double fps, bool with_audio, double duration);
// Call after WaitForRender() so the source image is coherent.
void CaptureRecordFrame(state::Registry &, state::Entity viewport);
inline bool IsRecording(const Viewport &viewport) {
    const auto &rec = viewport.Recording;
    return rec && rec->Recorder && rec->Recorder->IsActive();
}
uint64_t CapturedFrameCount(const Viewport &);

struct ViewportImageRgba8 {
    std::vector<std::byte> Pixels;
    uint32_t Width, Height;
};
// The part of a viewport's image that a capture reads: the camera's frame when the view looks through one.
std::pair<numeric::uvec2, mtl::Extent2D> GetCaptureRegion(const state::Registry &, state::Entity viewport);
// Wait for WaitForRender() before reading the source image.
// Returns an error message on failure.
std::expected<ViewportImageRgba8, std::string> ReadbackViewportImage(state::Registry &, state::Entity viewport);
struct ViewportDepthMap {
    std::vector<float> Nearness; // As NormalizeNearness writes it
    mtl::Extent2D Extent;
};
// The surfaces that the last frame drew, in the region of ReadbackViewportImage
std::expected<ViewportDepthMap, std::string> ReadbackViewportDepth(state::Registry &, state::Entity viewport);

std::string DebugBufferHeapUsage(const state::Registry &);
