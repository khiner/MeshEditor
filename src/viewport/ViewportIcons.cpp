#include "viewport/ViewportIcons.h"
#include "metal/Gpu.h"

#include "Paths.h"

#include "state/Registry.h"

void LoadViewportIcons(state::Registry &r) {
    auto &gpu = r.Resources.get<mtl::Gpu>();
    if (auto *icons = gpu.find<ViewportIcons>()) {
        r.Resources.borrow(*icons);
        return;
    }
    const auto dir = Paths::Res() / "svg";
    const auto icon = [&](const char *file) { return std::make_unique<SvgResource>(dir / file); };
    r.Resources.borrow(gpu.emplace<ViewportIcons>(
        ViewportIcons{
            .Transform = {
                .Select = icon("select.svg"),
                .SelectBox = icon("select_box.svg"),
                .Move = icon("move.svg"),
                .Rotate = icon("rotate.svg"),
                .Scale = icon("scale.svg"),
                .Universal = icon("transform.svg"),
            },
            .Shading = {
                .Wireframe = icon("shading_wire.svg"),
                .Solid = icon("shading_solid.svg"),
                .MaterialPreview = icon("shading_texture.svg"),
                .Rendered = icon("shading_rendered.svg"),
            },
            .Mode = {
                .Object = icon("mode_object.svg"),
                .Edit = icon("mode_edit.svg"),
                .Excite = icon("mode_excite.svg"),
                .Pose = icon("mode_pose.svg"),
            },
            .Element = {
                .Vertex = icon("select_vertex.svg"),
                .Edge = icon("select_edge.svg"),
                .Face = icon("select_face.svg"),
            },
            .Overlay = icon("overlay.svg"),
            .XRay = icon("xray.svg"),
            .GoTo = icon("go_to.svg"),
            .Pencil = icon("pencil.svg"),
            .Timeline = {
                .Play = icon("play.svg"),
                .PlayReverse = icon("play_reverse.svg"),
                .Pause = icon("pause.svg"),
                .JumpStart = icon("jump_start.svg"),
                .JumpEnd = icon("jump_end.svg"),
                .FramePrev = icon("frame_prev.svg"),
                .FrameNext = icon("frame_next.svg"),
                .PrevKeyframe = icon("prev_keyframe.svg"),
                .NextKeyframe = icon("next_keyframe.svg"),
                .Stop = icon("stop.svg"),
                .Loop = icon("loop.svg"),
                .ResetTrim = icon("reset_trim.svg"),
            },
        }
    ));
}
