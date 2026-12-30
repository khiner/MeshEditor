#pragma once

#include "ProcessEvents.h"
#include "viewport/RenderView.h"
#include "viewport/ViewportInteractionState.h"

using numeric::vec2;

// Execution inputs sampled at action boundaries, outside the editable action payload.
struct ActionInputs {
    state::Entity Scene{state::Null};
    float DeltaTime{};
    double PlaybackFrame{};
    double CurrentFrame{1};
    bool FixedFrameStep{};
    EventPass Pass{EventPass::Frame};
    vec2 FramebufferScale{1, 1};
    bool Staged{}; // The action applied as a step of an open gesture
    std::optional<StartPivot> Pivot; // Retain the grab point when playback moves the selection during the drag.
    bool operator==(const ActionInputs &) const = default;
};

struct FrameState {
    uint64_t InteractionRevision{}; // Invalidate an in-flight UI gesture on cancel or restore.
    // The acting scene, set from ActingScene before actions apply and replayed from each recorded action.
    state::Entity Scene{state::Null};
    float DeltaTime{0};
    bool FixedFrameStep{false};
    // Replay the gesture flag from each staged action and clear it for the final update.
    bool GestureOpen{false};
    vec2 DisplayFramebufferScale{1, 1};
    bool Scrubbing{false}, GizmoActive{false};
    bool Capturing{false}, RenderingStill{false};
    bool RecompileShaders{false};
    // The shader library epoch the registry's programs and studio environments were compiled at.
    uint64_t ShaderEpoch{};
};
