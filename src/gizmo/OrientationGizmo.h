// imgui.h must be included before this header.

#pragma once

#include "gizmo/GizmoInteraction.h"
#include "ui/AxisColors.h"

namespace OrientationGizmo {
using numeric::I3;

static constexpr float CircleRad = .095f, HoverCircleRad = .5f;

constexpr vec3 SignedAxis(const mat3 &m, uint32_t i) { return i < 3 ? m[i] : -m[i - 3]; }

struct Layout {
    vec2 Center;
    float Size;
    vec3 AxisCam[6];
    vec2 AxisScreen[6];
    size_t SortedIndices[6]{0, 1, 2, 3, 4, 5};
    bool Aligned[6];
};

Layout LayoutOf(vec2 pos, float size, const ViewCamera &camera) {
    Layout layout{.Center = pos + vec2{size, size} * 0.5f, .Size = size};
    const auto cam_basis = Transpose(camera.Basis());
    for (size_t i = 0; i < 6; ++i) {
        layout.AxisCam[i] = SignedAxis(cam_basis, i);
        auto dir = layout.AxisCam[i] * size * (0.5f - CircleRad);
        dir.y = -dir.y;
        layout.AxisScreen[i] = dir;
        layout.Aligned[i] = camera.IsAligned(SignedAxis(I3, i));
    }
    std::ranges::sort(layout.SortedIndices, [&](auto i, auto j) { return layout.AxisCam[i].z > layout.AxisCam[j].z; });
    return layout;
}

struct RotateBy {
    vec2 Delta;
};
struct AlignTo {
    vec3 Direction;
};
using Interaction = std::variant<RotateBy, AlignTo>;

std::optional<Interaction> Interact(Context &ctx, const Layout &view, bool interactive = true) {
    const auto mouse_pos = std::bit_cast<vec2>(ImGui::GetMousePos());
    const auto size = view.Size;
    const auto center = view.Center;
    ctx.HoveredAxis = std::nullopt;

    if (!interactive) {
        ctx.Hovered = false;
        ctx.MouseDownPos = std::nullopt;
        ctx.DragEndPos = std::nullopt;
    }
    const auto hover_r = size * HoverCircleRad;
    ctx.Hovered = interactive && Dot(mouse_pos - center, mouse_pos - center) <= hover_r * hover_r;

    if (interactive && ctx.Hovered && !ctx.DragEndPos) {
        ctx.HoveredAxis = std::ranges::min(view.SortedIndices, {}, [&](size_t i) {
            const auto mouse_delta = mouse_pos - (center + view.AxisScreen[i]);
            return Dot(mouse_delta, mouse_delta) + view.AxisCam[i].z;
        });
    }

    if (!interactive) return std::nullopt;

    if (ctx.Hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        ctx.MouseDownPos = mouse_pos;
    } else if (ImGui::IsMouseDown(ImGuiMouseButton_Left) && ctx.MouseDownPos) {
        if (!ctx.DragEndPos) {
            // Start dragging while the pointer remains inside the hovered axis circle.
            const auto click_threshold = 0.5f * size * CircleRad;
            if (const auto mouse_delta = mouse_pos - *ctx.MouseDownPos;
                Dot(mouse_delta, mouse_delta) > click_threshold * click_threshold) {
                ctx.DragEndPos = mouse_pos;
            }
        } else {
            const auto drag_delta = mouse_pos - *ctx.DragEndPos;
            ctx.DragEndPos = mouse_pos;
            return Interaction{RotateBy{drag_delta * 0.02f}};
        }
    } else if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
        std::optional<Interaction> out;
        if (auto hovered_i = ctx.HoveredAxis; !ctx.DragEndPos && hovered_i) {
            if (view.Aligned[*hovered_i]) hovered_i = (*hovered_i + 3) % 6;
            out = Interaction{AlignTo{SignedAxis(I3, *hovered_i)}};
        }
        ctx.MouseDownPos = std::nullopt;
        ctx.DragEndPos = std::nullopt;
        return out;
    }
    return {};
}

void Render(const Layout &view, const colors::AxesArray &Axes, bool highlighted = false, std::optional<size_t> hovered_axis = {}) {
    auto &dl = *ImGui::GetWindowDrawList();
    const auto center = view.Center;
    const auto size = view.Size;

    if (highlighted) {
        dl.AddCircleFilled(std::bit_cast<ImVec2>(center), size * HoverCircleRad, IM_COL32(120, 120, 120, 130));
    }

    for (const auto i : view.SortedIndices) {
        const auto t = 1.f - 0.5f * (view.AxisCam[i].z + 1); // [0, 1], 0 faces camera
        const bool positive = i < 3;
        const bool aligned = view.Aligned[i];
        const auto fill_color = positive ? colors::Blend(Axes[i + 3], Axes[i], t) :
            aligned                      ? Axes[i - 3] :
                                           colors::WithAlpha(Axes[i], t);
        const float r = size * CircleRad;
        const auto line_end = std::bit_cast<ImVec2>(center + view.AxisScreen[i]);
        if (positive) dl.AddLine(std::bit_cast<ImVec2>(center), line_end, fill_color, 2.f);
        dl.AddCircleFilled(line_end, positive ? r : r - .5f, fill_color);
        if (!positive) {
            const auto color = aligned ? colors::Lighten(Axes[i - 3], .8f) : colors::Blend(Axes[i], Axes[i - 3], t);
            dl.AddCircle(line_end, r, color, 32, 1.f);
        }
        if (const bool hovered = hovered_axis == i;
            positive || hovered || aligned) {
            static constexpr std::string_view AxisLabels[]{"X", "Y", "Z", "-X", "-Y", "-Z"};
            const auto *const label = AxisLabels[i].data();
            auto *const font = ImGui::GetFont();
            const float font_size = r * 1.5f;
            const auto text_size = font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, label);
            const auto text_pos = line_end - text_size * .5f + ImVec2{.5f, 0.f};
            dl.AddText(font, font_size, text_pos, hovered ? IM_COL32_WHITE : IM_COL32_BLACK, label);
        }
    }
}
} // namespace OrientationGizmo
