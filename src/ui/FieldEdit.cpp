#include "ui/FieldEdit.h"
#include "Panel.h"
#include "action/Animation.h"
#include "action/Dispatch.h"
#include "selection/SelectionState.h"
#include "ui/CtrlShortcut.h"
#include <imgui_internal.h>

namespace ui {
PropertySheet::PropertySheet(std::string_view search) : Search(search) {
    IM_ASSERT(!Current);
    Current = this;
    Left = ImGui::GetCursorPosX();
    const float width = ImGui::GetContentRegionAvail().x, em = ImGui::GetFontSize();
    // Keep one column through nested groups. Leave room for the axis letter and a readable value.
    LabelWidth = std::max(1.f, std::floor(std::min({.45f * width - em, 12.f * em, width - 6.5f * em})));
}
PropertySheet::~PropertySheet() {
    if (!Search.empty() && !Found) ImGui::TextDisabled("No matching properties");
    Current = nullptr;
}
bool PropertySheet::Matches(std::string_view label, const char *terms) const {
    return MatchesSearch(label, Search) || (terms && MatchesSearch(terms, Search));
}
static bool DrawSection(const char *name, bool expanded) {
    using namespace ImGui;
    auto *sheet = PropertySheet::Current;
    if (!sheet) return CollapsingHeader(name, expanded ? ImGuiTreeNodeFlags_DefaultOpen : 0);
    const auto id = GetID(name);
    auto &storage = *GetStateStorage();
    const auto exclusive = ImHashStr("##ExclusiveSection");
    if (!sheet->Search.empty()) {
        // Search is a temporary view and never overwrites the normal disclosure state.
        SetNextItemStorageID(ImHashStr("##Search", 0, id));
        SetNextItemOpen(true);
    } else if (const auto only = ImGuiID(storage.GetInt(exclusive))) {
        SetNextItemOpen(only == id);
    }
    sheet->Found = true;
    PushStyleColor(ImGuiCol_Header, GetColorU32(ImGuiCol_Text, .08f));
    PushStyleColor(ImGuiCol_HeaderHovered, GetColorU32(ImGuiCol_Text, .15f));
    PushStyleColor(ImGuiCol_HeaderActive, GetColorU32(ImGuiCol_Text, .2f));
    const bool open = CollapsingHeader(name, expanded ? ImGuiTreeNodeFlags_DefaultOpen : 0);
    PopStyleColor(3);
    if (sheet->Search.empty()) {
        // ImGui ignores modified clicks on a header outside its arrow.
        if (CtrlClick(IsItemClicked())) storage.SetInt(exclusive, ImGuiID(storage.GetInt(exclusive)) == id ? 0 : int(id));
        else if (IsItemToggledOpen() && !GetIO().KeyCtrl && !GetIO().KeySuper) storage.SetInt(exclusive, 0);
    }
    Describe(name, "Click to expand or collapse. Command-click or Control-click to expand this section and collapse the others.");
    return open;
}

void PropertySheet::Reveal() {
    if (Pending) DrawSection(std::exchange(Pending, nullptr), true);
    if (Group) Group->Reveal();
}

void PropertyGroup::Reveal() {
    if (!Pending) return;
    if (Parent) Parent->Reveal();
    const char *name = std::exchange(Pending, nullptr);
    ImGui::SetNextItemStorageID(ImHashStr("##Search", 0, ImGui::GetID(name)));
    ImGui::SetNextItemOpen(true);
    Open = ImGui::TreeNodeEx(name, ImGuiTreeNodeFlags_FramePadding);
}

bool PropertyMatches(std::string_view label) {
    auto *sheet = PropertySheet::Current;
    if (!sheet || sheet->Whole) return true;
    if (!sheet->Matches(label)) return false;
    sheet->Reveal();
    return true;
}

bool PropertySection(const char *name, bool expanded, const char *terms) {
    if (auto *sheet = PropertySheet::Current) {
        sheet->Whole = sheet->Matches(name, terms);
        sheet->Pending = sheet->Whole || terms ? nullptr : name;
        if (!sheet->Whole) return sheet->Pending != nullptr;
    }
    return DrawSection(name, expanded);
}

PropertyGroup::PropertyGroup(const char *name, const char *terms, bool expanded) {
    auto *sheet = PropertySheet::Current;
    if (!sheet || sheet->Search.empty()) {
        Open = ImGui::TreeNodeEx(name, ImGuiTreeNodeFlags_FramePadding | (expanded ? ImGuiTreeNodeFlags_DefaultOpen : 0));
        return;
    }
    Parent = std::exchange(sheet->Group, this);
    Whole = sheet->Whole;
    sheet->Whole = Whole || sheet->Matches(name, terms);
    if (sheet->Whole || !terms) Pending = name;
    if (sheet->Whole) sheet->Reveal();
}

PropertyGroup::~PropertyGroup() {
    if (Open) ImGui::TreePop();
    if (auto *sheet = PropertySheet::Current; sheet && sheet->Group == this) {
        sheet->Group = Parent;
        sheet->Whole = Whole;
    }
}

PropertyRow::PropertyRow(const char *label, Layout layout, std::string_view terms) : Label(label) {
    using namespace ImGui;
    auto *sheet = PropertySheet::Current;
    if (!sheet || !label || label[0] == '#') return;
    if (!PropertyMatches(label) && !PropertyMatches(terms)) {
        Label = nullptr;
        return;
    }
    Aligned = true;
    Label = "##value";
    PushID(label);
    const float h = GetFrameHeight(), gap = GetStyle().ItemInnerSpacing.x;
    SetCursorPosX(sheet->Left);
    const auto pos = GetCursorScreenPos();
    const float width = GetContentRegionAvail().x;
    const float x = pos.x + sheet->LabelWidth;
    const auto size = CalcTextSize(label);
    Dummy({sheet->LabelWidth, h});
    Hovered = IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);
    RenderTextEllipsis(GetWindowDrawList(), {std::max(pos.x, x - size.x), pos.y + GetStyle().FramePadding.y}, {x, pos.y + h}, x, label, nullptr, &size);
    if (Hovered && size.x > sheet->LabelWidth) {
        static std::string full;
        full = label;
        ui::Hovered = {.Label = full.c_str()};
    }
    SameLine(0, GetFontSize() + gap * 2);
    PreviousKeyX = sheet->KeyX;
    sheet->KeyX = pos.x + width - h * .7f;
    const float right = layout == WithButton ? pos.x + width - h - GetStyle().ItemSpacing.x : sheet->KeyX - gap;
    PushItemWidth(std::max(1.f, right - GetCursorScreenPos().x));
}

PropertyRow::~PropertyRow() {
    if (!Aligned) return;
    PropertySheet::Current->KeyX = PreviousKeyX;
    ImGui::PopItemWidth();
    ImGui::PopID();
}

void FieldPromotionMenu(const state::Registry &r, const graph::PromotedField &field) {
    const auto *panels = r.Resources.find<const PanelsState>();
    if (!panels || !r.all_of<graph::SubgraphItems>(panels->Nodes.Canvas.Root)) return;
    const auto graph = panels->Nodes.Canvas.Root;
    ui::ScopedID entityID{field.Entity};
    ui::ScopedID componentID{int(field.Component)};
    ui::ScopedID offsetID{int(field.Offset)};
    if (ImGui::BeginPopupContextItem("FieldPromotion")) {
        const bool member = std::ranges::contains(graph::GraphItems(r, graph), field.Entity);
        if (ImGui::MenuItem("Expose on subgraph", nullptr, false, member)) action::Emit(action::nodes::ExposePort{graph, field, std::make_unique<std::string>(action::UpdatedField(field.Component, field.Offset).Field.Path)});
        ImGui::EndPopup();
    }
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
    const auto *sheet = PropertySheet::Current;
    if (sheet && sheet->KeyX) ImGui::SetCursorScreenPos({sheet->KeyX, ImGui::GetCursorScreenPos().y});
    ui::ScopedID channelID{int(uint32_t(target.Component) ^ (uint32_t(target.Offset) << 16))};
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
    const bool curve = interactive && d.HasChannel && target.Count == 1 && !target.Held();
    if (!d.HasChannel) Describe("Keyframe", "Insert a keyframe and start animating this property.");
    else if (curve) Describe("Keyframe", d.KeyAtFrame ? "Delete the current keyframe. Right-click to edit the curve in the timeline." : "Insert a keyframe. Right-click to edit the curve in the timeline.");
    else Describe("Keyframe", d.KeyAtFrame ? "Delete the current keyframe." : "Insert a keyframe at the current frame.");
    if (curve && ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
        auto &panels = const_cast<state::Registry &>(r).Resources.get<PanelsState>();
        panels.Clips = {};
        panels.Curve = {entity, target};
        panels.Timeline.Visible = true;
    }
    if (clicked && interactive) {
        const action::animation::KeyScope keys{!sheet && entity == FindActiveEntity(r) ? action::Target{action::OnActive{}} : action::Target{entity}, target};
        if (d.KeyAtFrame) action::Emit(action::animation::DeleteKey{keys});
        else if (action::Begin(action::Phase::Record)) {
            if (prepare) prepare();
            action::AddToGesture(action::animation::InsertKey{keys});
        }
    }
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
