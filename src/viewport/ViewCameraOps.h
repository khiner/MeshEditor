#pragma once

#include "scene/Defaults.h"
#include "state/Entity.h"
#include "viewport/ViewportSchema.h"

// Preserve the active view on entry to camera mode.
struct ViewCameraState {
    ViewCamera Active{Defaults::ViewCamera};
    state::Entity LookThrough{state::Null};
    std::optional<ViewCamera> LookThroughSaved;

    bool operator==(const ViewCameraState &) const = default;
};

// Preserve the saved view across camera switches and ignore noncamera targets.
void SetLookThrough(const state::Registry &, ViewCameraState &, state::Entity target);
void ClearLookThrough(ViewCameraState &);
void LeaveLookThrough(ViewCameraState &, const ViewCamera &shown);
// Return null for a camera absent from this scene.
state::Entity LookThroughCamera(const state::Registry &, state::Entity viewport);
// Expand the lens aperture to the aspect ratio at recording start.
CameraLens LookThroughLens(const state::Registry &, state::Entity viewport, state::Entity camera);
// After the transition use the camera pose and expand the lens to the viewport aspect.
ViewCamera ViewCameraOf(const state::Registry &, state::Entity viewport);
