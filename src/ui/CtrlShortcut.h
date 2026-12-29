#pragma once

#include <imgui.h>

// Accept Control or Command with ImGui's macOS Super and Ctrl mapping.
inline bool CtrlShortcut(ImGuiKeyChord chord, ImGuiInputFlags flags = 0) {
    return ImGui::Shortcut(chord, flags) || ImGui::Shortcut((chord & ~ImGuiMod_Ctrl) | ImGuiMod_Super, flags);
}

// ImGui delivers a physical Control-click as a right click on macOS.
inline bool CtrlClick(bool pressed) {
    const auto &io = ImGui::GetIO();
    return (pressed && (io.KeyCtrl || io.KeySuper)) || (io.ConfigMacOSXBehaviors && io.KeySuper && ImGui::IsItemClicked(ImGuiMouseButton_Right));
}
