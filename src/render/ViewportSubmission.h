#pragma once
#include "viewport/ViewportRenderGpu.h"

struct ViewportRenderResources {
    uint64_t InFlight{};
    bool RenderPending{false};
};

// Submit the phase after applying all disocclusions to its cull.
// Consume the render request and mark the scene rendered in phases other than Prepare.
void SubmitRecordedFrame(state::Registry &, state::Entity viewport, mtl::Command &&, RenderPhase);
void RecordAndSubmitFrame(state::Registry &, state::Entity viewport, RenderPhase = RenderPhase::Full);
