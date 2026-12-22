#include "ui/FieldEdit.h"
#include "Panel.h"
#include "action/Animation.h"
#include "action/Dispatch.h"
#include <imgui_internal.h>

namespace ui {
void FieldPromotionMenu(const state::Registry &r, const graph::PromotedField &field) {
    const auto *panels = r.Resources.find<const PanelsState>();
    if (!panels || !r.all_of<graph::SubgraphItems>(panels->Nodes.Canvas.Root)) return;
    const auto graph = panels->Nodes.Canvas.Root;
    ImGui::PushID(int(state::Integral(field.Entity)));
    ImGui::PushID(int(field.Component));
    ImGui::PushID(int(field.Offset));
    if (ImGui::BeginPopupContextItem("FieldPromotion")) {
        const bool member = std::ranges::contains(graph::GraphItems(r, graph), field.Entity);
        if (ImGui::MenuItem("Expose on subgraph", nullptr, false, member)) action::Emit(action::nodes::ExposePort{graph, field, std::make_unique<std::string>(action::UpdatedField(field.Component, field.Offset).Field.Path)});
        ImGui::EndPopup();
    }
    ImGui::PopID();
    ImGui::PopID();
    ImGui::PopID();
}

std::optional<animation::ChannelState> QueryKey(const state::Registry &r, state::Entity entity, const ChannelTarget &target) {
    if (!r.all_of<Animations>(state::Document) || entity == state::Null) return {};
    if (!animation::FieldData(r, entity, target)) return {};
    return animation::QueryChannel(r, {entity, target}, animation::CurrentSeconds(r));
}

KeyTint::KeyTint(const std::optional<animation::ChannelState> &state) {
    if (!state || !state->HasChannel) return;
    const auto &d = *state;
    const ImVec4 base = d.Changed ? ImVec4{0.70f, 0.40f, 0.10f, 1.f} : d.KeyAtFrame ? ImVec4{0.58f, 0.52f, 0.12f, 1.f} :
                                                                                      ImVec4{0.22f, 0.44f, 0.28f, 1.f};
    ImGui::PushStyleColor(ImGuiCol_FrameBg, base);
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, {base.x * 1.2f, base.y * 1.2f, base.z * 1.2f, 1.f});
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, {base.x * 1.35f, base.y * 1.35f, base.z * 1.35f, 1.f});
    Pushed = 3;
}
KeyTint::~KeyTint() {
    if (Pushed) ImGui::PopStyleColor(Pushed);
}

void KeyDecorator(const state::Registry &r, state::Entity entity, const ChannelTarget &target, const animation::ChannelState &d, bool interactive, const std::function<void()> &prepare) {
    ImGui::SameLine(0, ImGui::GetStyle().ItemInnerSpacing.x);
    ImGui::PushID(int(uint32_t(target.Component) ^ (uint32_t(target.Offset) << 16)));
    const float h = ImGui::GetFrameHeight();
    const bool clicked = ImGui::InvisibleButton("##key", {h * 0.7f, h});
    const auto center = (ImGui::GetItemRectMin() + ImGui::GetItemRectMax()) * 0.5f;
    const auto color = ImGui::IsItemHovered() ? ImGui::GetColorU32(ImGuiCol_Text) : ImGui::GetColorU32(ImGuiCol_TextDisabled);
    auto *draw = ImGui::GetWindowDrawList();
    if (!d.HasChannel) {
        draw->AddCircle(center, 3.f, color, 0, 1.5f);
    } else {
        constexpr float half = 4.5f;
        const ImVec2 top{center.x, center.y - half}, right{center.x + half, center.y}, bottom{center.x, center.y + half}, left{center.x - half, center.y};
        if (d.KeyAtFrame) draw->AddQuadFilled(top, right, bottom, left, color);
        else draw->AddQuad(top, right, bottom, left, color, 1.5f);
    }
    Describe("Keyframe", d.KeyAtFrame ? "Delete the keyframe at the current frame. Right-click a scalar key to edit its curve in the timeline." : d.HasChannel ? "Insert a keyframe at the current frame. Right-click a scalar key to edit its curve in the timeline." :
                                                                                                                                                                 "Insert a keyframe and start animating this property.");
    if (interactive && d.HasChannel && target.Count == 1 && !target.Held() && ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
        auto &panels = const_cast<state::Registry &>(r).Resources.get<PanelsState>();
        panels.Clips = {};
        panels.Curve = {entity, target};
        panels.Timeline.Visible = true;
    }
    if (clicked && interactive) {
        const action::animation::KeyScope keys{entity == FindActiveEntity(r) ? action::Target{action::OnActive{}} : action::Target{entity}, target};
        if (d.KeyAtFrame) action::Emit(action::animation::DeleteKey{keys});
        else if (action::Begin(action::Phase::Record)) {
            if (prepare) prepare();
            action::AddToGesture(action::animation::InsertKey{keys});
        }
    }
    ImGui::PopID();
}

action::Target TargetFromAlt(bool delta_capable) {
    if (!ImGui::GetIO().KeyAlt) return action::OnActive{};
    if (delta_capable) return action::OnSelectedDelta{};
    return action::OnSelected{};
}

namespace detail {
namespace {
// Preserve gesture state because ImGui permits one active item.
action::Target GestureTarget{action::OnActive{}};
bool GestureTyped{false};
} // namespace

std::optional<action::Target> FieldGesture(bool changed, bool selection, bool delta_capable) {
    if (ImGui::IsItemActivated()) {
        GestureTarget = TargetFromAlt(delta_capable);
        GestureTyped = false;
    }
    if (ImGui::TempInputIsActive(ImGui::GetItemID())) GestureTyped = true;
    if (ImGui::IsItemDeactivated() && !ImGui::IsItemDeactivatedAfterEdit()) {
        action::Cancel();
        return {};
    }
    // Widgets that change without staying active (combos, checkboxes) commit at once.
    if (ImGui::IsItemDeactivatedAfterEdit() || (changed && !ImGui::IsItemActive())) action::Commit();
    if (!changed) return {};
    // An explicit-entity editor records its own target.
    if (!selection) return action::Target{action::OnActive{}};
    // Read modifiers at the time of change for items without activation.
    const auto target = ImGui::IsItemActive() || ImGui::IsItemDeactivated() ? GestureTarget : TargetFromAlt(delta_capable);
    // Copy typed Alt edits to all selected entities as absolute values.
    return std::holds_alternative<action::OnSelectedDelta>(target) && GestureTyped ? action::Target{action::OnSelected{}} : target;
}
} // namespace detail
} // namespace ui
