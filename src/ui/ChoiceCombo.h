#pragma once

#include <imgui.h>

#include <string>

namespace ui {
// Supply a random-access range or a callable returning one while the popup is open.
// Draw visible entries with name(choice) and invoke pick(choice) only on change.
template<typename T, typename Choices, typename Name, typename Pick>
void ChoiceCombo(const char *label, const T &current, Choices &&choices, Name &&name, Pick &&pick) {
    if (!ImGui::BeginCombo(label, std::string{name(current)}.c_str())) return;
    const auto draw = [&](const auto &listed) {
        ImGuiListClipper clipper;
        clipper.Begin(int(std::ranges::size(listed)));
        while (clipper.Step()) {
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                const auto &choice = listed[i];
                const bool selected = choice == current;
                ImGui::PushID(i);
                if (ImGui::Selectable(std::string{name(choice)}.c_str(), selected) && !selected) pick(choice);
                ImGui::PopID();
                if (selected) ImGui::SetItemDefaultFocus();
            }
        }
    };
    if constexpr (std::invocable<Choices>) draw(choices());
    else draw(choices);
    ImGui::EndCombo();
}
} // namespace ui
