#pragma once

#include "gizmo/TransformGizmoTypes.h"
#include "viewport/ViewportSchema.h"

// Capture the starting selection's rotation and scale pivot on the first drag update.
struct StartPivot {
    vec3 P{};
    quat R{1, 0, 0, 0};
    bool operator==(const StartPivot &) const = default;
};

// Mesh edits cook their geometry during a drag. Only the gizmo needs the displacement.
struct PendingTransform {
    vec3 Translation;
};

struct StartScreenTransform {
    TransformGizmo::TransformType Value;
};

struct TransformGizmoState {
    TransformGizmo::Config Config;
    TransformGizmo::Mode Mode;
};
template<> inline constexpr field::SpecTable<TransformGizmo::Config> Specs<TransformGizmo::Config>{
    {&TransformGizmo::Config::Type, {.Help = "Transform the gizmo applies"}},
    {&TransformGizmo::Config::SnapValue, {.Min = 0.01, .Max = 100, .Unit = FieldUnit::Meters, .Widget = FieldWidget::Drag, .Help = "Snap step per axis when translating, as a factor when scaling, and in degrees from X when rotating"}},
    {&TransformGizmo::Config::Snap, {.Help = "Step gizmo transforms by the snap value"}},
};
template<> inline constexpr field::SpecTable<TransformGizmoState> Specs<TransformGizmoState>{
    {&TransformGizmoState::Mode, {.Help = "Local aligns the gizmo axes with the active object's rotation, and World with the world axes"}},
};
