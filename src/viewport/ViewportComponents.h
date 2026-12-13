#pragma once

#include "TypeList.h"
#include "numeric/uvec2.h"
#include "state/Entity.h"
#include "viewport/ViewportSchema.h"

struct WorkspaceLights;

struct ViewportPanel {
    bool Open{true};
    numeric::uvec2 Extent{};
    bool operator==(const ViewportPanel &) const = default;
};

struct ActiveViewport {
    state::Entity Viewport{state::Null};
    bool operator==(const ActiveViewport &) const = default;
};

template<typename C> C ViewDefault() { return C{}; }
template<> WorkspaceLights ViewDefault<WorkspaceLights>();

// Request a new frame on viewport workspace changes.
using ViewValues = TypeList<ViewportPanel, ViewCameraState, OrbitToActive, ViewportDisplay, MaterialPreviewLighting, RenderedLighting, WorkspaceLights, StudioEnvironment>;
