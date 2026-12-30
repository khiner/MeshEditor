#pragma once

#include "scene/Defaults.h"
#include "viewport/ViewportSchema.h"

// Preserve the active view on entry to camera mode.
struct ViewCameraState {
    ViewCamera Active{Defaults::ViewCamera};
    state::Entity LookThrough{state::Null};
    std::optional<ViewCamera> LookThroughSaved;
    OutputChoice Output;

    bool operator==(const ViewCameraState &) const = default;
};

state::Entity OutputId(const state::Registry &, std::string_view);
const OutputDefinition *OutputAt(const state::Registry &, std::string_view);
std::vector<std::string> OutputTargets(const state::Registry &, const OutputDefinition::Relationship &);
bool TargetsOutput(const state::Registry &, const OutputDefinition::Relationship &, const std::string &path);
OutputChoice SelectOutput(const state::Registry &, std::string_view settings, std::string_view product = {}, std::string_view pass = {}, std::string_view variable = {});
OutputField PreviewField(const state::Registry &, state::Entity viewport);
OutputFrame ResolveOutput(const state::Registry &, const OutputChoice &);
OutputFrame OutputOf(const state::Registry &, state::Entity viewport);
float FocusDepth(const state::Registry &, state::Entity camera, const CameraOptics &);
bool ExactOutput(const state::Registry &, state::Entity viewport);
// Preserve the saved view across camera switches and ignore noncamera targets.
void SetLookThrough(const state::Registry &, ViewCameraState &, state::Entity target);
void ClearLookThrough(ViewCameraState &);
void LeaveLookThrough(ViewCameraState &, const ViewCamera &shown);
// Return null for a camera absent from this scene.
state::Entity LookThroughCamera(const state::Registry &, state::Entity viewport);
// Expand the lens aperture to the aspect ratio at recording start.
CameraLens LookThroughLens(const state::Registry &, state::Entity viewport, const OutputFrame &, const CameraOptics *sample = nullptr);
// After the transition use the camera pose and expand the lens to the viewport aspect.
ViewCamera ViewCameraOf(const state::Registry &, state::Entity viewport, const OutputFrame &, const CameraOptics *sample = nullptr);
inline ViewCamera ViewCameraOf(const state::Registry &r, state::Entity v) { return ViewCameraOf(r, v, OutputOf(r, v)); }
