#pragma once

#include "ui/InterfaceUi.h"

#include <optional>
#include <string>

namespace ui {
// Renders `count` items as tree nodes, each with a delete button, and returns the index whose delete button was pressed.
// `label(i)` names the node and `body(i)` fills it while expanded.
std::optional<uint32_t> ItemList(size_t count, auto &&label, auto &&body) {
    std::optional<uint32_t> deleted;
    for (uint32_t i = 0; i < count; ++i) {
        ui::ScopedID itemID{int(i)};
        const bool expanded = ImGui::TreeNodeEx("##node", ImGuiTreeNodeFlags_SpanLabelWidth | ImGuiTreeNodeFlags_FramePadding, "%s", std::string{label(i)}.c_str());
        ImGui::SameLine();
        if (RemoveButton("Remove", "Remove this entry from the list.")) deleted = i;
        if (expanded) {
            body(i);
            ImGui::TreePop();
        }
    }
    return deleted;
}
} // namespace ui
