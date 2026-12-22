#include "timeline/TimelineUi.h"
#include "Panel.h"
#include "action/Animation.h"
#include "action/View.h"
#include "animation/Clips.h"
#include "graph/NodeEditor.h"
#include "viewport/ViewportIcons.h"

#include "timeline/TimelineTheme.h"
#include "ui/ChoiceCombo.h"
#include "ui/CtrlShortcut.h"
#include "ui/FieldEdit.h"
#include "ui/InterfaceTheme.h"
#include "ui/InterfaceUi.h"
#include "ui/StatusColors.h"

#include <format>
#include <imgui_stdlib.h>

using namespace ImGui;

namespace {
constexpr float MinPixelsPerFrame{1}, MaxPixelsPerFrame{400};

// The curve selection belongs to the panel. Edits still go through the field's original channel.
bool DrawCurve(state::Registry &r, double fps, double frame, bool interactive) {
    auto *panels = r.Resources.find<PanelsState>();
    if (!panels || !r.valid(panels->Curve.Owner)) return false;
    auto &view = panels->Curve;
    const auto *ch = animation::ActiveChannel(r, view.Owner, view.Target);
    if (!ch || ch->Times.empty()) {
        view = {};
        return false;
    }
    const auto *spline = ch->Curve();
    using namespace action::animation;
    auto edit = [&](std::optional<uint32_t> index = {}, std::optional<usd::Knot> knot = {}, std::optional<usd::CurveSettings> settings = {}) {
        return EditCurve{std::make_unique<CurveEdit>(view.Owner, view.Target, index, knot, settings)};
    };
    if (Button("Close curve")) {
        view = {};
        return false;
    }
    SameLine();
    const auto *op = StackChannel(view.Target) ? r.get<const TransformStack>(view.Owner).Find(view.Target.Offset) : nullptr;
    TextUnformatted((op ? op->Name() : animation::FieldLabel(r, view.Owner, view.Target)).c_str());
    SameLine();
    if (!spline) {
        if (ch->Interp == AnimationInterpolation::CubicSpline) TextDisabled("Cubic sampler");
        else if (Button("Edit as curve") && interactive) action::Emit(edit());
        return true;
    }
    const auto &curve = *spline;
    if (view.Source.lock() != curve.Data) {
        view.Source = curve.Data;
        view.Knots.clear();
        view.Samples.clear();
        for (const auto time : ch->Times) view.Knots.push_back(usd::GetKnot(curve, time));
    }
    view.Selected = std::min(view.Selected, ch->Times.size() - 1);
    const auto time = ch->Times[view.Selected];
    auto knot = view.Knots[view.Selected];
    auto options = usd::Settings(curve);
    bool changed = false, config = false;
    if (Button("Fit")) {
        view.Top = view.Bottom = 0;
        view.Samples.clear();
    }
    SameLine();
    if (Button("Insert") && interactive) action::Emit(InsertKey{{view.Owner, view.Target}});
    ui::Describe("Insert", "Add a key at the playhead, following the current curve where possible.");
    SameLine();
    if (Button("Duplicate") && interactive) {
        auto copy = knot;
        copy.Time = (frame - 1) / fps;
        if (!std::ranges::binary_search(ch->Times, copy.Time)) action::Emit(edit({}, copy));
    }
    ui::Describe("Duplicate", "Copy the selected key and its handles to an empty time at the playhead.");
    SameLine();
    if (Button("Delete") && interactive) action::Emit(DeleteKey{{view.Owner, view.Target}, time});
    const auto size = GetContentRegionAvail();
    if (size.y < 24) return true;
    BeginChild("CurveFields", {std::min(245.f, size.x * .44f), size.y});
    auto number = [](const char *label, double &value) { return DragScalar(label, ImGuiDataType_Double, &value, .01f, nullptr, nullptr, "%.9g"); };
    double keyframe = 1 + knot.Time * fps;
    if (number("Frame", keyframe)) {
        knot.Time = (keyframe - 1) / fps;
        changed = true;
    }
    changed |= number("Value", knot.Value);
    changed |= Checkbox("Jump", &knot.Jump);
    if (knot.Jump) changed |= number("Left value", knot.Left);
    changed |= Combo("Segment", &knot.Interpolation, "Blocked\0Held\0Linear\0Curve\0");
    config |= Combo("Curve", &options.Type, "Bezier\0Hermite\0");
    auto tangent = [&](const char *label, usd::Tangent &t) {
        PushID(label);
        changed |= Combo(label, &t.Algorithm, "None\0Custom\0Auto ease\0");
        if (t.Algorithm == 1) {
            changed |= number("Slope", t.Slope);
            if (!options.Type) {
                changed |= number("Width", t.Width);
                t.Width = std::max(0., t.Width);
            }
        }
        PopID();
    };
    tangent("Incoming", knot.In);
    tangent("Outgoing", knot.Out);
    auto end = [&](const char *label, usd::End &e, double edge) {
        PushID(label);
        config |= Combo(label, &e.Mode, "Blocked\0Held\0Linear\0Sloped\0Repeat with offset\0Reset\0Oscillate\0");
        if (e.Mode == 3) config |= number("Slope", e.Slope);
        if (e.Mode >= 4) {
            bool boundary = e.Boundary.has_value();
            if (Checkbox("Loop boundary", &boundary)) {
                e.Boundary = boundary ? std::optional{edge} : std::nullopt;
                config = true;
            }
            if (e.Boundary) config |= number("Seconds", *e.Boundary);
        }
        PopID();
    };
    end("Before", options.Before, ch->Times.back());
    end("After", options.After, ch->Times.front());
    if (options.Stop > options.Start) {
        SeparatorText("Inner loop");
        config |= number("Start", options.Start);
        config |= number("End", options.Stop);
        config |= number("Offset", options.Offset);
        config |= DragInt("Pre", &options.Pre);
        config |= DragInt("Post", &options.Post);
    }
    EndChild();
    SameLine();
    const auto origin = GetCursorScreenPos();
    const auto area = GetContentRegionAvail();
    if (area.x < 32) return true;
    InvisibleButton("##curve", area);
    ui::Describe("Animation curve", "Drag a knot or tangent handle. Click the background to move the playhead. Hold Shift for subframes.");
    if (view.Top <= view.Bottom) {
        view.Start = ch->Times.front();
        view.Duration = std::max(1 / fps, ch->Times.back() - view.Start);
        view.Bottom = view.Top = knot.Value;
        for (const auto &k : view.Knots) {
            view.Bottom = std::min({view.Bottom, k.Value, k.Jump ? k.Left : k.Value});
            view.Top = std::max({view.Top, k.Value, k.Jump ? k.Left : k.Value});
        }
        const double margin = std::max(.1, (view.Top - view.Bottom) * .15);
        view.Bottom -= margin;
        view.Top += margin;
    }
    const double start = view.Start, duration = view.Duration;
    const double sx = (area.x - 24) / duration, sy = (area.y - 12) / (view.Top - view.Bottom);
    const auto xy = [&](double t, double v) { return origin + ImVec2{12 + float((t - start) * sx), 6 + float((view.Top - v) * sy)}; };
    const auto mouse = GetIO().MousePos;
    const auto t = start + (mouse.x - origin.x - 12) / sx, v = view.Top - (mouse.y - origin.y - 6) / sy;
    auto *dl = GetWindowDrawList();
    dl->PushClipRect(origin, origin + area, true);
    const auto color = GetColorU32(ImGuiCol_PlotLinesHovered);
    const auto cursor = xy((frame - 1) / fps, 0).x;
    dl->AddLine({cursor, origin.y}, {cursor, origin.y + area.y}, GetColorU32(ImGuiCol_TextDisabled));
    ImVec2 previous;
    bool line = false;
    if (view.Samples.size() != size_t(area.x)) {
        view.Samples.resize(size_t(area.x));
        for (int i = 0; i < int(area.x); ++i)
            if (!usd::SampleCurve(curve, start + (i - 12) / sx, view.Samples[i])) view.Samples[i] = NAN;
    }
    for (int i = 0; i < int(area.x); ++i) {
        const auto at = start + (i - 12) / sx;
        const double value = view.Samples[i];
        if (!std::isfinite(value)) {
            line = false;
            continue;
        }
        auto p = xy(at, value);
        if (line) dl->AddLine(previous, p, color, 1.5f);
        previous = p;
        line = true;
    }
    const bool click = IsItemClicked();
    if (click) view.Handle = 0;
    auto hit = [&](ImVec2 p) { return click && std::hypot(mouse.x - p.x, mouse.y - p.y) < 7; };
    auto handle = [&](usd::Tangent &h, int sign) {
        const double base = sign < 0 && knot.Jump ? knot.Left : knot.Value;
        const auto width = options.Type || h.Width <= 0 ? 30. / sx : h.Width;
        const auto pos = xy(knot.Time + sign * width, base + sign * width * h.Slope);
        dl->AddLine(xy(knot.Time, base), pos, GetColorU32(ImGuiCol_TextDisabled));
        dl->AddCircleFilled(pos, 3, color);
        if (hit(pos)) view.Handle = sign;
        if (IsItemActive() && IsMouseDragging(0) && view.Handle == sign) {
            h.Algorithm = 1;
            if (!options.Type) h.Width = std::max(0., sign * (t - knot.Time));
            if (std::abs(t - knot.Time) > 1e-10) h.Slope = (v - base) / (t - knot.Time);
            changed = true;
        }
    };
    handle(knot.In, -1);
    handle(knot.Out, 1);
    for (size_t i = 0; i < ch->Times.size(); ++i) {
        const auto p = xy(ch->Times[i], view.Knots[i].Value);
        dl->AddCircleFilled(p, 4, i == view.Selected ? color : GetColorU32(ImGuiCol_Text));
        if (hit(p)) {
            view.Handle = 2;
            view.Selected = i;
        }
    }
    dl->PopClipRect();
    if (IsItemActive() && IsMouseDragging(0) && view.Handle == 2 && view.Selected < ch->Times.size()) {
        knot.Value = v;
        knot.Time = GetIO().KeyShift ? t : std::round(t * fps) / fps;
        changed = true;
    } else if (click && !view.Handle && interactive) {
        double at = 1 + t * fps;
        action::Emit(action::timeline::SetFrame{GetIO().KeyShift ? at : std::round(at)});
    }
    if (changed) {
        const auto i = view.Selected;
        if ((i && knot.Time <= ch->Times[i - 1]) || (i + 1 < ch->Times.size() && knot.Time >= ch->Times[i + 1])) knot.Time = time;
    }
    if (interactive) ui::Gesture(changed || config, [&] {
        if (config) return edit({}, {}, options);
        return edit(view.Selected, knot);
    });
    return true;
}

int ComputeMajorStep(float pixels_per_frame, float min_label_spacing) {
    static constexpr int steps[]{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000};
    for (const int s : steps) {
        if (s * pixels_per_frame >= min_label_spacing) return s;
    }
    return steps[std::size(steps) - 1];
}
} // namespace

std::optional<action::timeline::Action> HandleTimelineShortcuts(const TimelinePlayback &playback) {
    const auto &io = GetIO();
    if (io.WantTextInput || io.NavVisible) return {};
    if (playback.Playing && Shortcut(ImGuiKey_Escape, ImGuiInputFlags_RouteGlobal)) return action::timeline::CancelPlay{};
    constexpr auto flags = ImGuiInputFlags_RouteGlobal | ImGuiInputFlags_Repeat;
    if (Shortcut(ImGuiKey_LeftArrow, flags)) return action::timeline::OffsetFrame{-1};
    if (Shortcut(ImGuiKey_RightArrow, flags)) return action::timeline::OffsetFrame{1};
    if (Shortcut(ImGuiMod_Shift | ImGuiKey_LeftArrow, flags)) return action::timeline::JumpToStart{};
    if (Shortcut(ImGuiMod_Shift | ImGuiKey_RightArrow, flags)) return action::timeline::JumpToEnd{};
    if (CtrlShortcut(ImGuiMod_Ctrl | ImGuiKey_LeftArrow, flags)) return action::timeline::JumpTime{.Backward = true};
    if (CtrlShortcut(ImGuiMod_Ctrl | ImGuiKey_RightArrow, flags)) return action::timeline::JumpTime{.Backward = false};
    if (Shortcut(ImGuiKey_UpArrow, flags)) return action::timeline::JumpKeyframe{.Next = false};
    if (Shortcut(ImGuiKey_DownArrow, flags)) return action::timeline::JumpKeyframe{.Next = true};
    return {};
}

void RenderTimeline(const TimelineRange &range, const TimelinePlayback &playback, const TimelineView &view, state::Registry &r, const Animations &animations, std::span<const double> keyframes, const TimelineIcons &icons, const InterfaceTheme &interface_theme, const TimelineTheme &theme, bool &scrubbing, bool interactive) {
    const float rounding = interface_theme.IconButtonRounding;
    const auto &colors = theme.Colors;
    const float ruler_h = theme.Sizes.RulerHeight;
    const auto emit = [&](auto leaf) {
        if (interactive) action::Emit(std::move(leaf));
    };
    scrubbing = false;

    const float w = GetContentRegionAvail().x;
    const float h = GetFrameHeight();
    const auto spacing = GetStyle().ItemSpacing;

    const auto bar_origin = GetCursorScreenPos();
    {
        constexpr float RecordSlots{1}, TransportSlots{6}, DeltaSlots{3};
        const float bar_w = h * (RecordSlots + TransportSlots + DeltaSlots) + ui::IconButtonSeam * (TransportSlots - 1 + DeltaSlots - 1) + spacing.x * 2;
        const auto record_p = bar_origin + ImVec2{(w - bar_w) * 0.5f, 0.f};
        SetCursorScreenPos(record_p);
        ui::BeginIconButtonGroup(ImGuiAxis_X, {h, h}, 1, rounding);
        if (ui::IconButton("##record", nullptr)) emit(action::UpdateOf<&Animations::Record>(state::Document, !animations.Record));
        ui::Describe("Auto keying", "Insert keyframes for animated properties on edit");
        GetWindowDrawList()->AddCircleFilled((GetItemRectMin() + GetItemRectMax()) * 0.5f, h * 0.22f, animations.Record ? ui::U32(ErrorColor) : IM_COL32(120, 120, 120, 255));
        ui::EndIconButtonGroup();

        const auto transport_p = ImVec2{record_p.x + h * RecordSlots + spacing.x, record_p.y};
        SetCursorScreenPos(transport_p);
        ui::BeginIconButtonGroup(ImGuiAxis_X, {h, h}, playback.Playing ? 5 : 6, rounding);
        if (ui::IconButton("##jump_start", icons.JumpStart.get())) emit(action::timeline::JumpToStart{});
        if (ui::IconButton("##prev_keyframe", icons.PrevKeyframe.get())) emit(action::timeline::JumpKeyframe{.Next = false});
        if (playback.Playing) {
            if (ui::IconButton("##pause", icons.Pause.get(), false, true, h * 2 + ui::IconButtonSeam)) emit(action::timeline::TogglePlay{playback.CurrentFrame});
        } else {
            if (ui::IconButton("##play_reverse", icons.PlayReverse.get())) emit(action::timeline::TogglePlay{playback.CurrentFrame, /*Reverse=*/true});
            if (ui::IconButton("##play", icons.Play.get())) emit(action::timeline::TogglePlay{playback.CurrentFrame});
        }
        if (ui::IconButton("##next_keyframe", icons.NextKeyframe.get())) emit(action::timeline::JumpKeyframe{.Next = true});
        if (ui::IconButton("##jump_end", icons.JumpEnd.get())) emit(action::timeline::JumpToEnd{});
        ui::EndIconButtonGroup();

        SetCursorScreenPos({GetItemRectMax().x + spacing.x, transport_p.y});
        ui::BeginIconButtonGroup(ImGuiAxis_X, {h, h}, 3, rounding);
        if (ui::IconButton("##jump_back", icons.FramePrev.get())) emit(action::timeline::JumpTime{.Backward = true});
        if (ui::IconButton("##jump_forward", icons.FrameNext.get())) emit(action::timeline::JumpTime{.Backward = false});
        if (ui::IconButton("##playback_options", nullptr)) OpenPopup("##PlaybackOptions");
        ui::DropdownArrow();
        ui::EndIconButtonGroup();
        if (BeginPopup("##PlaybackOptions")) {
            ui::DrawFields<TimelineNavigation>(ui::Edit{r, state::Document});
            EndPopup();
        }
    }

    if (animations.Active < animations.Names.size()) {
        SetCursorScreenPos(bar_origin);
        SetNextItemWidth(GetFontSize() * 9);
        ui::ChoiceCombo("##animation", animations.Active, std::views::iota(0u, uint32_t(animations.Names.size())), [&](uint32_t i) { return animations.Names[i].empty() ? "(unnamed)" : animations.Names[i].c_str(); }, [&](uint32_t i) { emit(action::animation::SelectAnimation{i}); });
        SameLine(0, GetStyle().ItemInnerSpacing.x);
        if (ui::BeginEditPopup(r, "Edit animation", "Rename the active animation and inspect its targets.")) {
            auto name = animations.Names[animations.Active];
            ui::Gesture(InputText("Name", &name, ImGuiInputTextFlags_AutoSelectAll) && interactive, [&] { return action::animation::RenameAnimation{animations.Active, name}; });
            if (auto *panels = r.Resources.find<PanelsState>()) {
                SeparatorText("Targets");
                graph::DrawAnimationTargets(r, panels->Nodes, animations.Active);
            }
            EndPopup();
        }
        SameLine(0, GetStyle().ItemInnerSpacing.x);
        ui::BeginIconButtonGroup(ImGuiAxis_X, {h, h}, 1, rounding);
        if (ui::IconButton("##add_animation", nullptr)) emit(action::animation::AddAnimation{std::format("Animation {}", animations.Names.size() + 1)});
        ui::Describe("Add animation", "Create a new animation");
        const auto plus_center = (GetItemRectMin() + GetItemRectMax()) * 0.5f;
        constexpr float arm = 4.f;
        auto *draw = GetWindowDrawList();
        draw->AddLine({plus_center.x - arm, plus_center.y}, {plus_center.x + arm, plus_center.y}, GetColorU32(ImGuiCol_Text), 1.5f);
        draw->AddLine({plus_center.x, plus_center.y - arm}, {plus_center.x, plus_center.y + arm}, GetColorU32(ImGuiCol_Text), 1.5f);
        ui::EndIconButtonGroup();
    }
    SetCursorScreenPos(bar_origin);
    Dummy({h, h});
    const float frame_width = GetFontSize() * 4, range_width = GetFontSize() * 11;
    SameLine(w - frame_width - range_width - spacing.x * 3);
    SetNextItemWidth(frame_width);
    double frame = playback.CurrentFrame;
    ui::Gesture(DragScalar("##frame", ImGuiDataType_Double, &frame, 1.f, nullptr, nullptr, "%.9g"), [&] { return action::timeline::SetFrame{frame}; });
    SameLine(0, spacing.x);
    SetNextItemWidth(range_width);
    int start = range.StartFrame, end = range.EndFrame;
    ui::Gesture(DragIntRange2("##range", &start, &end, 1.f, 0, 0, "Start %d", "End %d"), [&] {
        return start != range.StartFrame ? action::timeline::Action{action::timeline::SetStartFrame{start}} : action::timeline::Action{action::timeline::SetEndFrame{end}};
    });
    SetCursorScreenPos({bar_origin.x, bar_origin.y + h});
    Dummy({0, 0});

    if (DrawCurve(r, range.Fps, frame, interactive)) return;
    const auto area = GetContentRegionAvail();
    if (area.x <= 0 || area.y <= 0) return;

    const auto p0 = GetCursorScreenPos(), p1 = p0 + area;
    InvisibleButton("##timeline", area);

    auto *dl = GetWindowDrawList();
    dl->AddRectFilled(p0, p1, ui::U32(colors.Background));

    const auto frame_to_x = [&](float frame) -> float { return p0.x + area.x * 0.5f + (frame - view.ViewCenterFrame) * view.PixelsPerFrame; };
    const auto x_to_frame = [&](float x) -> float { return (x - p0.x - area.x * 0.5f) / view.PixelsPerFrame + view.ViewCenterFrame; };

    if (const float sx = std::max(frame_to_x(range.StartFrame), p0.x), ex = std::min(frame_to_x(range.EndFrame), p1.x); ex > sx) {
        dl->AddRectFilled({sx, p0.y}, {ex, p1.y}, ui::U32(colors.FrameRange));
    }

    const auto major_step = ComputeMajorStep(view.PixelsPerFrame, theme.Sizes.TickLabelSpacing);
    const float major_px = major_step * view.PixelsPerFrame;
    const bool show_minor = major_step >= 2 && major_px >= theme.Sizes.MinorTickSpacing;

    const float half_width_frames = (area.x * 0.5f) / view.PixelsPerFrame;
    const auto vis_start = int(std::floor(view.ViewCenterFrame - half_width_frames));
    const auto vis_end = int(std::ceil(view.ViewCenterFrame + half_width_frames));
    const int first_major = (vis_start / major_step - 1) * major_step;
    for (int f = first_major; f <= vis_end + major_step; f += major_step) {
        if (const float fx = frame_to_x(f); fx >= p0.x && fx <= p1.x) {
            dl->AddLine({fx, p0.y + ruler_h}, {fx, p1.y}, ui::U32(colors.MajorTick));
            const auto label = std::format("{}", f);
            const auto text_size = CalcTextSize(label.c_str());
            dl->AddText({fx - text_size.x * 0.5f, p0.y + (ruler_h - text_size.y) * 0.5f}, ui::U32(colors.TickLabel), label.c_str());
        }
        if (show_minor) {
            if (const float mfx = frame_to_x(f + major_step * 0.5f); mfx >= p0.x && mfx <= p1.x) {
                dl->AddLine({mfx, p0.y + ruler_h}, {mfx, p1.y}, ui::U32(colors.MinorTick));
            }
        }
    }

    dl->AddLineH(p0.x, p1.x, p0.y + ruler_h, ui::U32(colors.RulerLine));

    if (!keyframes.empty()) {
        const float kr = theme.Sizes.KeyframeRadius;
        const float ky = p0.y + ruler_h + kr + theme.Sizes.KeyframePadding;
        const auto first = std::ranges::lower_bound(keyframes, x_to_frame(p0.x - kr));
        for (auto it = first; it != keyframes.end(); ++it) {
            const float kx = frame_to_x(*it);
            if (kx > p1.x + kr) break;
            const ImVec2 top{kx, ky - kr}, right{kx + kr, ky}, bottom{kx, ky + kr}, left{kx - kr, ky};
            dl->AddQuadFilled(top, right, bottom, left, ui::U32(colors.Keyframe));
            dl->AddQuad(top, right, bottom, left, ui::U32(colors.KeyframeOutline));
        }
    }

    if (const float cfx = frame_to_x(float(playback.CurrentFrame)); cfx >= p0.x && cfx <= p1.x) {
        dl->AddLine({cfx, p0.y}, {cfx, p1.y}, ui::U32(colors.Playhead), theme.Sizes.PlayheadWidth);
        const auto label = std::format("{:.7g}", playback.CurrentFrame);
        const auto text_size = CalcTextSize(label.c_str());
        const float lx = cfx - text_size.x * 0.5f;
        const float ly = p0.y + (ruler_h - text_size.y) * 0.5f;
        const auto pad = std::bit_cast<ImVec2>(theme.Sizes.PlayheadLabelPadding);
        dl->AddRectFilled(ImVec2{lx, ly} - pad, ImVec2{lx + text_size.x, ly + text_size.y} + pad, ui::U32(colors.PlayheadLabelBackground), theme.Sizes.PlayheadLabelRounding);
        dl->AddText({lx, ly}, ui::U32(colors.PlayheadLabel), label.c_str());
    }

    if (const bool timeline_hovered = IsItemHovered(), timeline_active = IsItemActive(); timeline_hovered || timeline_active) {
        const auto &io = GetIO();
        const bool in_header = io.MousePos.y >= p0.y && io.MousePos.y < p0.y + ruler_h;
        // Preserve scrubbing until pointer release.
        scrubbing = timeline_active && io.MouseClickedPos[0].y < p0.y + ruler_h;
        if ((in_header && IsMouseClicked(ImGuiMouseButton_Left)) || (scrubbing && IsMouseDragging(ImGuiMouseButton_Left))) {
            if (const double frame = io.KeyShift ? x_to_frame(io.MousePos.x) : std::round(x_to_frame(io.MousePos.x)); frame != playback.CurrentFrame) {
                emit(action::timeline::SetFrame{frame});
            }
        }
        if (io.MouseWheel != 0.0f) {
            const float mouse_frame = x_to_frame(io.MousePos.x);
            const float mouse_frac = (io.MousePos.x - p0.x) / area.x - 0.5f;
            const float new_ppf = std::clamp(view.PixelsPerFrame * std::pow(1.1f, io.MouseWheel), MinPixelsPerFrame, MaxPixelsPerFrame);
            emit(action::timeline::SetView{new_ppf, mouse_frame - mouse_frac * area.x / new_ppf});
        }
        if (io.MouseWheelH != 0.0f) {
            emit(action::timeline::SetView{view.PixelsPerFrame, view.ViewCenterFrame - io.MouseWheelH * 20.0f / view.PixelsPerFrame});
        }
    }
}

void DrawTimelineStyle(state::Registry &r) {
    if (Button("Reset")) action::Emit(action::view::ResetTimelineTheme{});
    ui::DrawFields<TimelineTheme>(ui::Edit{r, state::Document});
}
