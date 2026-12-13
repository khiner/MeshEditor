#pragma once

#include <imgui.h>

// Accept Control or Command with ImGui's macOS Super and Ctrl mapping.
inline bool CtrlShortcut(ImGuiKeyChord chord, ImGuiInputFlags flags = 0) {
    return ImGui::Shortcut(chord, flags) || ImGui::Shortcut((chord & ~ImGuiMod_Ctrl) | ImGuiMod_Super, flags);
}
