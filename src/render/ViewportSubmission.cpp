#include "render/ViewportSubmission.h"
#include "metal/AutoreleaseScope.h"
#include "metal/Dispatch.h"

#include "Profile.h"
#include "action/Errors.h"
#include "mesh/MeshStore.h"
#include "render/GpuBuffers.h"
#include "state/Registry.h"
#include "viewport/MaterialPreview.h"
#include "viewport/Viewport.h"

void SubmitRecordedFrame(state::Registry &r, state::Entity viewport, mtl::Command &&command, RenderPhase phase) {
    const mtl::AutoreleaseScope native_scope;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    const auto scene = SceneOf(r, viewport);
    auto &live = r.edit<Viewport>(viewport);
    live.OcclusionStale = false;
    if (phase != RenderPhase::Prepare) {
        live.RecordedPhase = phase;
        live.RenderedScene = scene;
        live.RenderRequested = false;
    }
    auto &resources = r.Resources.get<ViewportRenderResources>();
    {
        const profile::CpuScope scope{"QueueSubmit"};
        resources.InFlight = ctx.Commit(std::move(command));
    }
    resources.RenderPending = true;
}

void RecordAndSubmitFrame(state::Registry &r, state::Entity viewport, RenderPhase phase) {
    const mtl::AutoreleaseScope native_scope;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    auto command = ctx.Begin();
    RecordRenderCommandBuffer(r, viewport, command, phase);
    SubmitRecordedFrame(r, viewport, std::move(command), phase);
}

bool ViewportImageReady(const Viewport &viewport) {
    const auto extent = viewport.Targets.BuiltColorExtent();
    return extent.Width != 0 && extent.Height != 0;
}

bool ViewportOverflowed(const Viewport &viewport) {
    const auto &targets = viewport.Targets;
    return (targets.Patterns && targets.Patterns->Overflowed) || (targets.Fragments && targets.Fragments->Overflowed) || (targets.RayTracing && targets.RayTracing->Overflowed);
}

void CompleteViewportImages(state::Registry &r) {
    const auto incomplete = [&] {
        return std::ranges::any_of(r.view<const Viewport>(), [&](state::Entity viewport) {
            const auto &live = r.get<const Viewport>(viewport);
            return ViewportImageReady(live) && ViewportOverflowed(live);
        });
    };
    while (incomplete()) {
        SubmitViewports(r);
        WaitForRender(r);
    }
}

void ConvergeViewportImages(state::Registry &r) {
    CompleteViewportImages(r);
    while (ViewportsRefining(r)) {
        SubmitViewports(r);
        WaitForRender(r);
        CompleteViewportImages(r);
    }
}

void WaitForRender(state::Registry &r) {
    const mtl::AutoreleaseScope native_scope;
    if (const auto *preview = r.Resources.find<MaterialPreviewScene>(); preview && preview->R) WaitForRender(*preview->R);
    auto &resources = r.Resources.get<ViewportRenderResources>();
    // A preparation can be abandoned before a render command is committed.
    // Each producer has its own feedback and validation word.
    bool failed = false;
    for (auto &work : resources.SurfaceWork) {
        try {
            work->Complete();
        } catch (const std::exception &e) {
            action::Fail(r, e.what());
            failed = true;
        }
    }
    resources.SurfaceWork.clear();
    if (resources.RenderPending) {
        const profile::CpuScope scope{"WaitGpu"};
        const auto completion = r.Resources.get<const mtl::Context>().Wait(resources.InFlight);
        if (!completion.Error.empty()) action::Fail(r, completion.Error);
        profile::Resolve(completion);
    }
    if (failed) {
        for (auto viewport : r.view<const Viewport>()) {
            auto &live = r.edit<Viewport>(viewport);
            live.Surfaces.reset();
            live.Targets.MeshLightInputs.reset();
            live.Rays.reset();
            live.RenderRequested = true;
        }
    }
    if (!resources.RenderPending) return;
    resources.InFlight = 0u;
    // Redraw after growing overflowed fragment lists or ray queues.
    for (const auto viewport : r.view<Viewport>()) {
        const auto &targets = r.get<const Viewport>(viewport).Targets;
        if (targets.Fragments || (targets.Patterns && targets.Patterns->Recorded)) {
            const auto fit = r.edit<Viewport>(viewport).Targets.FitFragmentLists();
            if (fit == RenderTargets::FragmentFit::Overflowed) r.edit<Viewport>(viewport).RenderRequested = true;
            else if (fit == RenderTargets::FragmentFit::Exhausted) action::Fail(r, "Surface inputs or transparent fragments exceeded the GPU buffer size limit.");
        }
        if (r.get<const Viewport>(viewport).Targets.RayTracing && r.edit<Viewport>(viewport).Targets.FitRayQueue()) r.edit<Viewport>(viewport).RenderRequested = true;
    }
    r.Resources.get<GpuBuffers>().Ctx.ReclaimRetiredBuffers();
    r.Resources.get<const mtl::Context>().TrimPageCache();
    resources.RenderPending = false;
}
