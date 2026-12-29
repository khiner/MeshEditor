#pragma once

#include "state/Entity.h"
#include <imgui.h>

namespace ui {
struct ScopedID {
    explicit ScopedID(auto id) { ImGui::PushID(id); }
    explicit ScopedID(state::Entity e) : ScopedID(int(state::Integral(e))) {}
    ScopedID(const ScopedID &) = delete;
    ~ScopedID() { ImGui::PopID(); }
};
} // namespace ui
