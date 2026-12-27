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
    const auto &ctx = r.Resources.get<const mtl::Context>();
    r.Resources.borrow(gpu.emplace<ViewportIcons>(
        ViewportIcons{
            .Transform = {
                .Select = LoadSvg(ctx, dir / "select.svg"),
                .SelectBox = LoadSvg(ctx, dir / "select_box.svg"),
                .Move = LoadSvg(ctx, dir / "move.svg"),
                .Rotate = LoadSvg(ctx, dir / "rotate.svg"),
                .Scale = LoadSvg(ctx, dir / "scale.svg"),
                .Universal = LoadSvg(ctx, dir / "transform.svg"),
            },
            .Shading = {
                .Wireframe = LoadSvg(ctx, dir / "shading_wire.svg"),
                .Solid = LoadSvg(ctx, dir / "shading_solid.svg"),
                .MaterialPreview = LoadSvg(ctx, dir / "shading_texture.svg"),
                .Rendered = LoadSvg(ctx, dir / "shading_rendered.svg"),
            },
            .Mode = {
                .Object = LoadSvg(ctx, dir / "mode_object.svg"),
                .Edit = LoadSvg(ctx, dir / "mode_edit.svg"),
                .Excite = LoadSvg(ctx, dir / "mode_excite.svg"),
                .Pose = LoadSvg(ctx, dir / "mode_pose.svg"),
            },
            .Element = {
                .Vertex = LoadSvg(ctx, dir / "select_vertex.svg"),
                .Edge = LoadSvg(ctx, dir / "select_edge.svg"),
                .Face = LoadSvg(ctx, dir / "select_face.svg"),
            },
            .Overlay = LoadSvg(ctx, dir / "overlay.svg"),
            .XRay = LoadSvg(ctx, dir / "xray.svg"),
            .GoTo = LoadSvg(ctx, dir / "go_to.svg"),
            .Pencil = LoadSvg(ctx, dir / "pencil.svg"),
            .Timeline = {
                .Play = LoadSvg(ctx, dir / "play.svg"),
                .PlayReverse = LoadSvg(ctx, dir / "play_reverse.svg"),
                .Pause = LoadSvg(ctx, dir / "pause.svg"),
                .JumpStart = LoadSvg(ctx, dir / "jump_start.svg"),
                .JumpEnd = LoadSvg(ctx, dir / "jump_end.svg"),
                .FramePrev = LoadSvg(ctx, dir / "frame_prev.svg"),
                .FrameNext = LoadSvg(ctx, dir / "frame_next.svg"),
                .PrevKeyframe = LoadSvg(ctx, dir / "prev_keyframe.svg"),
                .NextKeyframe = LoadSvg(ctx, dir / "next_keyframe.svg"),
                .Stop = LoadSvg(ctx, dir / "stop.svg"),
                .Loop = LoadSvg(ctx, dir / "loop.svg"),
                .ResetTrim = LoadSvg(ctx, dir / "reset_trim.svg"),
            },
        }
    ));
}
