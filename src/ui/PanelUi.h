#pragma once

#include "Panel.h"
#include "Profile.h"
#include "action/View.h"
#include <imgui.h>

namespace ui {
void DrawPanel(const Panel &panel, auto draw, ImGuiWindowFlags flags = 0) {
    if (!panel.Visible) return;
    const profile::CpuScope scope{panel.Name};
    bool open = true;
    if constexpr (std::invocable<decltype(draw), bool *>) draw(&open); // Demo windows own Begin and End.
    else {
        if (ImGui::Begin(panel.Name, &open, flags)) draw();
        ImGui::End();
    }
    if (!open) action::Post(action::view::SetPanelVisible{panel.Name, false});
}
} // namespace ui
