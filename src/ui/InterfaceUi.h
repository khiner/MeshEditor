#pragma once

#include "numeric/vec4.h"
#include "ui/ScopedID.h"

#include "imgui_internal.h"

struct SvgResource;

namespace ui {
inline ImU32 U32(numeric::vec4 c) { return ImGui::ColorConvertFloat4ToU32({c.x, c.y, c.z, c.w}); }
void StyleColors();
inline void InlineLabel(const char *label) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::SameLine();
}
inline constexpr float IconButtonSeam{1};
// Match Blender's icon-to-button height ratio of 16 to 20.
inline constexpr float IconScale{0.8f};
// Group count buttons of the given size along axis with IconButtonSeam spacing and rounded outer corners.
void BeginIconButtonGroup(ImGuiAxis axis, ImVec2 size, int count, float rounding);
// Return true on click and use length to override the size along the group axis.
bool IconButton(const char *id, const SvgResource *icon, bool active = false, bool enabled = true, float length = 0);
void EndIconButtonGroup();
bool BeginEditPopup(const state::Registry &, const char *label, const char *help);
bool RemoveButton(const char *label, const char *help);

// A draggable label, optional inline value and trailing action buttons.
struct ItemRow {
    state::Entity Owner;
    const char *Type;
    uint32_t Index;
    float ButtonX{};
    float Begin(const char *label, bool has_value, bool keyed = false);
    void Buttons() const;
    std::optional<uint32_t> End() const;
};
void DropdownArrow();
void DrawInterfaceStyle(state::Registry &);
} // namespace ui
