#pragma once

#include "render/SvgResource.h"
#include "state/Entity.h"
#include "viewport/ViewportSchema.h"

struct ViewportIconsTransform {
    SvgResource Select{"select.svg"}, SelectBox{"select_box.svg"}, Move{"move.svg"}, Rotate{"rotate.svg"}, Scale{"scale.svg"}, Universal{"transform.svg"};
};
struct ViewportIconsShading {
    SvgResource Wireframe{"shading_wire.svg"}, Solid{"shading_solid.svg"}, MaterialPreview{"shading_texture.svg"}, Rendered{"shading_rendered.svg"};
};
struct ViewportIconsMode {
    SvgResource Object{"mode_object.svg"}, Edit{"mode_edit.svg"}, Excite{"mode_excite.svg"}, Pose{"mode_pose.svg"};
};
struct ViewportIconsElement {
    SvgResource Vertex{"select_vertex.svg"}, Edge{"select_edge.svg"}, Face{"select_face.svg"};
};
struct TimelineIcons {
    SvgResource Play{"play.svg"}, PlayReverse{"play_reverse.svg"}, Pause{"pause.svg"}, JumpStart{"jump_start.svg"}, JumpEnd{"jump_end.svg"};
    SvgResource FramePrev{"frame_prev.svg"}, FrameNext{"frame_next.svg"}, PrevKeyframe{"prev_keyframe.svg"}, NextKeyframe{"next_keyframe.svg"};
    SvgResource Stop{"stop.svg"}, Loop{"loop.svg"}, ResetTrim{"reset_trim.svg"};
};
struct OutlinerIcons {
    SvgResource Empty{"empty.svg"}, Mesh{"mesh.svg"}, Bone{"bone.svg"}, Camera{"camera.svg"}, Light{"light.svg"}, Volume{"volume.svg"}, Sound{"sound.svg"};
    SvgResource Collection{"collection.svg"}, NewCollection{"new_collection.svg"}, Filter{"filter.svg"};
    SvgResource Visible{"visible.svg"}, Hidden{"hidden.svg"}, Remove{"remove.svg"}, Pin{"pin.svg"};
};

struct ViewportIcons {
    ViewportIconsTransform Transform;
    ViewportIconsShading Shading;
    ViewportIconsMode Mode;
    ViewportIconsElement Element;
    SvgResource Overlay{"overlay.svg"}, XRay{"xray.svg"}, GoTo{"go_to.svg"}, Pencil{"pencil.svg"};
    TimelineIcons Timeline;
    OutlinerIcons Outliner;
};

// Live and validation registries share the same ImGui font atlas and SVG rectangles.
void LoadViewportIcons(state::Registry &);
