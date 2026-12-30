#include "ui/ReportsUi.h"
#include "action/Errors.h"
#include "action/View.h"
#include "state/Registry.h"
#include "ui/StatusColors.h"

#include "imgui_internal.h"

#include <format>

using namespace ImGui;

namespace {
constexpr float WrapEms{40}; // Report text wraps at this many font sizes.

ImVec4 ColorOf(action::Severity severity) {
    const auto color = severity == action::Severity::Warning ? WarningColor : ErrorColor;
    return {color.x, color.y, color.z, color.w};
}

constexpr const char *ListId{"##Reports"};

// Return hover state for the newest unread report within width, excluding modal document errors.
// Click to mark all reports read and open the list.
bool DrawLine(const action::Reports &reports, ImVec2 lower_left, float width) {
    const auto unread = std::span{reports.Log}.subspan(reports.Read) | std::views::reverse;
    const auto found = std::ranges::find_if(unread, [](const auto &report) { return report.Severity != action::Severity::DocumentError; });
    if (found == unread.end() || width <= 0) return false;
    const auto &newest = *found;
    const std::string_view text{newest.Text};
    const auto more = std::ranges::count(text, '\n');
    const auto line = more == 0 ? newest.Text : std::format("{} ({} more lines)", text.substr(0, text.find('\n')), more);
    const auto padding = GetStyle().FramePadding;
    const ImVec2 size{std::min(CalcTextSize(line.c_str()).x + 2 * padding.x, width), GetTextLineHeight() + 2 * padding.y};
    const ImVec2 min{lower_left.x, lower_left.y - size.y}, max{min.x + size.x, lower_left.y};
    auto &draw_list = *GetWindowDrawList();
    draw_list.AddRectFilled(min, max, IM_COL32(0x30, 0x30, 0x30, 0xb3), GetStyle().FrameRounding);
    PushStyleColor(ImGuiCol_Text, ColorOf(newest.Severity));
    RenderTextEllipsis(&draw_list, min + padding, max - padding, max.x - padding.x, line.c_str(), nullptr, nullptr);
    PopStyleColor();
    const auto cursor = GetCursorScreenPos();
    SetCursorScreenPos(min);
    if (InvisibleButton("##ReportLine", size)) {
        action::Post(action::view::MarkReportsRead{reports.Log.size()});
        OpenPopup(ListId);
    }
    const bool hovered = IsItemHovered();
    if (hovered) SetMouseCursor(ImGuiMouseCursor_Hand);
    SetCursorScreenPos(cursor);
    return hovered;
}

void DrawList(const action::Reports &reports, ImVec2 lower_left, ImVec2 extent) {
    SetNextWindowPos(lower_left, ImGuiCond_Appearing, {0, 1});
    SetNextWindowSizeConstraints({0, 0}, extent);
    if (!BeginPopup(ListId)) return;
    PushTextWrapPos(GetCursorPosX() + std::min(GetFontSize() * WrapEms, extent.x - 2 * GetStyle().WindowPadding.x));
    for (const auto &report : reports.Log | std::views::reverse) {
        TextColored(ColorOf(report.Severity), "%s", report.Severity == action::Severity::Warning ? "Warning" : "Error");
        SameLine();
        TextUnformatted(report.Text.c_str());
    }
    PopTextWrapPos();
    EndPopup();
}
} // namespace

namespace ui {
bool DrawReportLine(state::Registry &r, ImVec2 lower_left, ImVec2 extent) {
    const auto &reports = r.Resources.get<const action::Reports>();
    const bool hovered = DrawLine(reports, lower_left, extent.x);
    DrawList(reports, lower_left, extent);
    return hovered;
}

void DrawDocumentErrors(state::Registry &r) {
    const auto &reports = r.Resources.get<const action::Reports>();
    const auto unread = std::span{reports.Log}.subspan(reports.Read);
    const bool shows = std::ranges::contains(unread, action::Severity::DocumentError, &action::Report::Severity);
    constexpr const char *Id{"##DocumentErrors"};
    if (shows && !IsPopupOpen(Id)) OpenPopup(Id);
    SetNextWindowPos(GetMainViewport()->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
    if (!BeginPopupModal(Id, nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_AlwaysAutoResize)) return;
    PushTextWrapPos(GetFontSize() * WrapEms);
    for (const auto &report : unread | std::views::reverse) {
        if (report.Severity == action::Severity::DocumentError) TextUnformatted(report.Text.c_str());
    }
    PopTextWrapPos();
    const bool dismissed = Button("OK");
    SetItemDefaultFocus();
    if (dismissed || !shows) {
        action::Post(action::view::MarkReportsRead{reports.Log.size()});
        CloseCurrentPopup();
    }
    EndPopup();
}
} // namespace ui
