#pragma once

#include "ui/ScopedID.h"
#include <imgui_stdlib.h>

#include <algorithm>
#include <optional>
#include <ranges>
#include <string>

namespace ui {
// Start a row with a selectable that matches the height and text baseline of adjacent buttons.
inline bool SelectableRow(const char *label, bool selected, float width, ImGuiSelectableFlags flags = 0) {
    ImGui::PushStyleVarY(ImGuiStyleVar_SelectableTextAlign, .5f);
    const bool pressed = ImGui::Selectable(label, selected, flags, {width, ImGui::GetFrameHeight()});
    ImGui::PopStyleVar();
    return pressed;
}

// Include offscreen rows needed for scrolling or range selection.
void VisibleRows(int count, auto &&draw, float height = -1, std::initializer_list<std::optional<int>> include = {}) {
    ImGuiListClipper clipper;
    clipper.Begin(count, height);
    for (auto row : include)
        if (row) clipper.IncludeItemByIndex(*row);
    while (clipper.Step())
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) draw(i);
}

void ClippedRows(auto &&rows, auto &&draw) {
    VisibleRows(int(std::ranges::size(rows)), [&](int i) {
        ui::ScopedID rowID{i};
        draw(rows[i], i);
    });
}

// Keep focus in the query while navigating clipped results with the arrow keys.
struct PickerSearch {
    std::string Text;
    int Choice{};
    bool Enter{}, Changed{};

    void Input(const char *hint) {
        const int previous = Choice;
        const auto move = [](ImGuiInputTextCallbackData *data) {
            *static_cast<int *>(data->UserData) += data->EventKey == ImGuiKey_DownArrow ? 1 : -1;
            return 0;
        };
        Enter = ImGui::InputTextWithHint("##search", hint, &Text, ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CallbackHistory, move, &Choice);
        const bool edited = ImGui::IsItemEdited();
        if (edited) Choice = 0;
        Changed = edited || previous != Choice;
        ImGui::Spacing();
    }

    std::optional<int> Results(int count, float width, auto draw, const char *empty = nullptr) {
        const int clamped = std::clamp(Choice, 0, std::max(0, count - 1));
        const bool scroll = count && (Changed || Choice != clamped);
        Choice = clamped;
        const float height = ImGui::GetFrameHeightWithSpacing();
        std::optional<int> picked;
        if (ImGui::BeginChild("##results", {width, count || empty ? height * std::clamp(count, 1, 10) : 1.f}, 0, empty ? 0 : ImGuiWindowFlags_NoScrollbar)) {
            if (!count && empty) ImGui::TextDisabled("%s", empty);
            VisibleRows(count, [&](int i) {
                if (draw(i, i == Choice)) picked = i;
                if (scroll && i == Choice) ImGui::SetScrollHereY();
            },
                        height, {scroll ? std::optional{Choice} : std::nullopt});
        }
        ImGui::EndChild();
        if (Enter && count) return Choice;
        return picked;
    }
};

// Supply a random-access range or a callable returning one while the popup is open.
// Draw visible entries with name(choice) and invoke pick(choice) only on change.
template<typename T, typename Choices, typename Name, typename Pick>
void ChoiceCombo(const char *label, const T &current, Choices &&choices, Name &&name, Pick &&pick) {
    if (!ImGui::BeginCombo(label, std::string{name(current)}.c_str())) return;
    const auto draw = [&](const auto &choice, int) {
        const bool selected = choice == current;
        if (ImGui::Selectable(std::string{name(choice)}.c_str(), selected) && !selected) pick(choice);
        if (selected) ImGui::SetItemDefaultFocus();
    };
    if constexpr (std::invocable<Choices>) ClippedRows(choices(), draw);
    else ClippedRows(choices, draw);
    ImGui::EndCombo();
}
} // namespace ui
