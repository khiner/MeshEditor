#pragma once

#include "gizmo/TransformGizmoTypes.h"
#include "numeric/rect.h"

struct ViewCamera;
struct GizmoInteraction;

namespace colors {
struct AxesArray;
} // namespace colors

namespace TransformGizmo {
std::string_view ToString(const GizmoInteraction &);

struct Result {
    Transform Start; // Transform at interaction start
    Transform Delta; // Delta transform since interaction start
    vec3 Axis{};
    float Angle{};
};

// Return the transform delta during a drag.
// After interaction, set RenderTransform in the active overlay and call Render() in each displayed viewport.
std::optional<Result> Interact(GizmoInteraction &, const GizmoTransform &, Config, const ViewCamera &, rect viewport, vec2 mouse_px, std::optional<TransformType> start_screen_transform = {});

void Render(const GizmoInteraction &, Type, const ViewCamera &, rect viewport, const colors::AxesArray &);
} // namespace TransformGizmo
