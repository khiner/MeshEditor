#pragma once

#include "render/SvgResource.h"
#include "state/Entity.h"
#include "viewport/ViewportSchema.h"

struct ViewportIconsTransform {
    std::unique_ptr<SvgResource> Select, SelectBox, Move, Rotate, Scale, Universal;
};
struct ViewportIconsShading {
    std::unique_ptr<SvgResource> Wireframe, Solid, MaterialPreview, Rendered;
};
struct ViewportIconsMode {
    std::unique_ptr<SvgResource> Object, Edit, Excite, Pose;
};
struct ViewportIconsElement {
    std::unique_ptr<SvgResource> Vertex, Edge, Face;
};
struct TimelineIcons {
    std::unique_ptr<SvgResource> Play, PlayReverse, Pause, JumpStart, JumpEnd, FramePrev, FrameNext, PrevKeyframe, NextKeyframe;
};

// Loaded once by LoadViewportIcons after the GPU context is ready.
struct ViewportIcons {
    ViewportIconsTransform Transform;
    ViewportIconsShading Shading;
    ViewportIconsMode Mode;
    ViewportIconsElement Element;
    std::unique_ptr<SvgResource> Overlay, XRay, GoTo;
    TimelineIcons Timeline;
};

// Uploads each SVG into its bitmap texture as the mtl::Gpu's ViewportIcons, once per process, and borrows them into the registry.
void LoadViewportIcons(state::Registry &);
