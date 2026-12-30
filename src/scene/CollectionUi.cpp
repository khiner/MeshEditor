#include "SortUnique.h"
#include "action/Nodes.h"
#include "action/Scene.h"
#include "action/Selection.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "armature/ArmatureComponents.h"
#include "audio/AudioSamples.h"
#include "mesh/MeshStore.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/SceneUpdates.h"
#include "scene/CollectionBrowser.h"
#include "scene/Defaults.h"
#include "scene/Instance.h"
#include "scene/SceneChanges.h"
#include "scene/SceneControlsUi.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionState.h"
#include "timeline/Timeline.h"
#include "ui/ChoiceCombo.h"
#include "ui/Context.h"
#include "ui/CtrlShortcut.h"
#include "ui/GoTo.h"
#include "ui/InterfaceUi.h"
#include "usd/SceneImport.h"
#include "viewport/ViewportIcons.h"

#include <format>
#include <imgui_stdlib.h>
#include <set>

using namespace ImGui;
using action::scene::AssignCollection, action::scene::CollectionRoute, action::scene::CheckAssignment;
using state::Entity, state::Null;
using Edit = action::scene::EditCollection;
using action::scene::Browse;
using EyeAction = action::scene::SetViewportVisibility;
using TextEdit = action::scene::CollectionText;

namespace {
using Browser = CollectionBrowser;

ui::CollectionDraft &Draft(const state::Registry &r) {
    auto &d = ui::Context::Current().Collections;
    const auto scene = FrameScene(r);
    if (d.Scene != scene || d.Epoch != r.Epoch) d = {.Scene = scene, .Epoch = r.Epoch};
    return d;
}

CollectionQuery QueryPattern(const state::Registry &r, CollectionKey key, Collection draft, std::string_view pattern) {
    if (auto error = SetCollectionPattern(r, key, pattern, draft); !error.empty()) return {.Error = std::move(error)};
    if (CircularCollection(r, key, draft)) return {.Error = "This reference creates a cycle."};
    return ResolveCollection(r, key, Null, {}, &draft);
}

// The Info panel reads the last hovered description after all panels have drawn.
void CollectionInfo(std::string title, std::string help, std::string path = {}) {
    static std::string heading, description, location;
    heading = std::move(title);
    description = std::move(help);
    location = std::move(path);
    ui::Hovered = {.Label = heading.c_str(), .Path = location.empty() ? nullptr : location.c_str(), .Help = description.c_str()};
}

const auto &Definition(const state::Registry &r, Entity id) { return r.get<const SceneCollection>(id); }
const auto &View(const state::Registry &r) { return r.get<const CollectionView>(FrameScene(r)); }

void Index(const state::Registry &r, Browser &b) {
    b.Inspect = Null;
    Draft(r).Expression.ClearPreview();
    b.IncludeOtherScenes.reset();
    b.Roots.clear();
    b.Order.clear();
    b.Entries.clear();
    b.SceneOrder.clear();
    b.Branches.clear();
    b.Users = CollectionUserIndex(r);
    b.Rebuild = true;
    std::map<std::string_view, int> names;
    std::vector<Entity> accessible, complex;
    const auto here = [&](Entity e) { return r.valid(e) && InScene(r, e, b.Scene); };
    for (auto [id, set] : r.view<const SceneCollection>().each()) {
        if (set.Dormant) continue;
        ++names[set.Label()];
        auto &entry = b.Entries[id];
        entry.Id = id;
        entry.Label = set.Label();
        entry.Path = CollectionPath(r, {id});
        b.Order.push_back(&entry);
        if (set.Owner == Null || here(set.Owner)) accessible.push_back(id);
        else if (auto it = b.Users.find({id}); it != b.Users.end()) {
            const auto local = [&](CollectionKey key) { return key.Role == CollectionRole::Colliders || (key.Role != CollectionRole::Named && here(key.Owner)); };
            if (std::ranges::any_of(it->second.Materials, here) || std::ranges::any_of(it->second.Live | std::views::keys, local)) accessible.push_back(id);
        }

        entry.Simple = ExactList(set.Rules);
        entry.Expression = !entry.Simple && UsesCollectionExpression(r, {id});
        for (const auto &t : set.Rules.Includes) {
            if (t.Set.Owner != Null) {
                if (entry.Simple && !DefinitionOf(r, t.Set)) entry.Simple = false;
                if (entry.Simple) {
                    auto &child = b.Entries[t.Set.Owner];
                    if (std::exchange(child.Parent, &entry) != &entry) entry.Children.push_back(&child);
                }
            } else if (auto e = CollectionObject(r, t); e != Null && InScene(r, e, b.Scene)) entry.Direct.push_back(e);
        }
        SortUnique(entry.Direct);
        if (!entry.Simple) complex.push_back(id);
    }
    for (size_t i = 0; i < accessible.size(); ++i) {
        const auto id = accessible[i];
        if (std::exchange(b.Entries.at(id).Listed, true)) continue;
        Definition(r, id).Rules.ForEachReference([&](auto &ref, bool) {
            if (b.Entries.contains(ref.Set.Owner)) accessible.push_back(ref.Set.Owner);
        });
    }
    // Only expose child rows if every included definition shows the same list it contributes.
    for (size_t i = 0; i < complex.size(); ++i)
        for (auto [key, ref] : b.Users[{complex[i]}].Live)
            if (auto it = b.Entries.find(key.Owner); ref.List && it != b.Entries.end() && std::exchange(it->second.Simple, false))
                complex.push_back(key.Owner);
    for (auto id : complex) b.Entries.at(id).Children.clear();
    // Resolve each chain once. Mark a node before following it so imported cycles terminate.
    std::vector<Browser::Entry *> chain;
    for (auto *entry : b.Order) {
        if (names.at(entry->Label) > 1) entry->Label += "   " + entry->Path.substr(0, entry->Path.find('.'));
        while (!entry->Source) {
            entry->Source = entry;
            if (entry->Children.size() != 1 || !entry->Direct.empty()) break;
            chain.push_back(entry);
            entry = entry->Children.front();
        }
        for (auto *alias : chain) alias->Source = entry->Source;
        chain.clear();
    }
    std::ranges::stable_sort(b.Order, {}, &Browser::Entry::Label);
}

Browser &State(const state::Registry &r) {
    auto &b = Browser::For(r);
    const auto &changes = r.Resources.get<const SceneChanges>();
    const bool changed = std::exchange(b.Revision, changes.Revision) != changes.Revision;
    if (std::exchange(b.DisplayRevision, changes.DisplayRevision) != changes.DisplayRevision || changed) b.StatsFor = Null;
    if (std::exchange(b.SelectionRevision, changes.SelectionRevision) != changes.SelectionRevision || changed) {
        b.Selection.reset();
        b.SummaryObject = Null;
        auto &draft = Draft(r);
        if (draft.Picker) draft.Picker->Eligibility.clear();
        if (changed || draft.FromTree) draft.DragValid = false;
    }
    if (changed) Index(r, b);
    return b;
}

// Alias paths share the same ordered list. Plain leaves need no query.
const std::vector<Entity> &Matches(const state::Registry &r, CollectionKey key, bool reportError = false) {
    auto &b = State(r);
    if (key.Role == CollectionRole::Named && key.Owner != Null) {
        const auto &entry = *b.Entries.at(key.Owner).Source;
        key.Owner = entry.Id;
        if (entry.Leaf()) return entry.Direct;
    }
    if (reportError)
        if (const auto &error = CachedQuery(r, key).Error; !error.empty()) TextWrapped("%s", error.c_str());
    return CollectionMembers(r, b.Scene, key);
}

void Reveal(state::Registry &r, Entity id, bool rules = false) {
    if (State(r).Entries.contains(id)) action::Post(Browse{.Operation = Browse::Reveal, .Target = id, .ShowRules = rules});
}
void ShowObject(state::Registry &r, Entity e, CollectionRole role = CollectionRole::Named) {
    const auto [owner, placement] = SelectionOwner(r, e);
    action::Emit(action::Phase::Record, action::selection::Select{owner, placement}, Browse{.Operation = Browse::ShowObject, .Target = owner, .Role = role});
}

// Test a few sites without enumerating the whole scene. A plain leaf already owns its sorted result.
auto MembershipTest(const state::Registry &r, const Browser::Entry &set) {
    const auto &entry = *set.Source;
    const auto *q = entry.Leaf() ? nullptr : &CachedQuery(r, {entry.Id});
    return [&r, &entry, q](Entity e) { return q ? q->Error.empty() && q->Contains(r, e) : entry.Includes(e); };
}

Browser::Membership MembershipOf(const state::Registry &r, const Browser::Entry &entry, std::span<const Entity> targets) {
    const auto matches = MembershipTest(r, entry);
    size_t direct = 0, count = 0;
    for (auto e : targets)
        if (matches(e)) {
            ++count;
            if (entry.Includes(e)) ++direct;
        }
    if (!count) return {};
    const char *kind = entry.Expression ? "Expression" : direct == count ? "Direct" :
        direct                                                           ? "Mixed" :
                                                                           "Inherited";
    return {entry.Id, targets.size() == 1 ? kind : std::format("{} of {} · {}", count, targets.size(), kind), entry.Simple && direct == count};
}

void PickerRequest(const state::Registry &r, AssignCollection pick) { Draft(r).Picker.emplace(std::move(pick)); }

void Popup(const char *label, bool open, auto &&draw) {
    if (open) OpenPopup(label);
    if (!BeginPopup(label)) return;
    draw();
    EndPopup();
}
} // namespace

static AssignCollection ObjectAssignment(const state::Registry &r, Entity e) {
    if (e == Null || r.all_of<Selected>(e)) return {};
    return {.Route = CollectionRoute(r, e)};
}

void RequestCollectionPicker(const state::Registry &r, Entity single) { PickerRequest(r, ObjectAssignment(r, single)); }

static Entity DraggedItem() {
    const auto *p = GetDragDropPayload();
    return p && p->IsDataType("CollectionItem") ? *static_cast<const Entity *>(p->Data) : Null;
}

// Capture the intent once. The source row can disappear when switching views during a drag.
static void DragSource(const state::Registry &r, Entity e, bool fromTree = false) {
    if (!BeginDragDropSource(ImGuiDragDropFlags_SourceNoPreviewTooltip)) return;
    if (DraggedItem() == Null) {
        auto &b = State(r);
        auto &draft = Draft(r);
        draft.DragValid = true;
        draft.FromTree = fromTree;
        if (fromTree) draft.Drag = ObjectAssignment(r, e);
        else if (r.all_of<SceneCollection>(e)) draft.Drag = {.Link = e};
        else draft.Drag = {.Route = CollectionRoute(r, e)};
        draft.DragCount = fromTree && draft.Drag.Route.empty() ? b.SelectedObjects(r).size() : 1;
        if (draft.Drag.Link != Null) draft.DragLabel = "Include set " + CollectionLabel(r, {e});
        else draft.DragLabel = draft.DragCount > 1 ? std::format("{} objects", draft.DragCount) : GetName(r, e);
    }
    SetDragDropPayload("CollectionItem", &e, sizeof(e));
    EndDragDropSource();
}

static std::string VisibilityReason(const state::Registry &r, Entity e) {
    const auto scene = FrameScene(r);
    const auto *shown = r.try_get<const SceneBuffers>(scene);
    if (!InScene(r, e, scene)) return "Outside the current scene";
    if (PlacedHidden(r, e)) {
        if (const auto source = PlacedSource(r, e); r.all_of<Hidden>(source)) {
            for (auto at = source; at != Null; at = ParentOrNull(r, at)) {
                if (LocallyVisible(r, at)) continue;
                const bool animated = animation::ActiveChannel(r, at, animation::Target<&Visibility::Visible>()) != nullptr;
                const auto subject = at == source ? std::string{"Object"} : "Parent " + GetName(r, at);
                if (animated) return std::format("{} is invisible at frame {:g} (animated)", subject, r.get<const TimelinePlayback>(state::Document).CurrentFrame);
                return subject + " is set to Invisible";
            }
        }
        return "Hidden by the instancer or placement";
    }
    if (!shown || !shown->Filtered(r, e)) return {};
    const auto &filters = r.get<const ViewportFilters>(scene);
    if (MatchesPlacement(r, e, [&](Entity site) { return filters.HiddenObjects.contains(site); })) return "Hidden in this scene’s viewports";
    if (shown->Isolated) return "Outside isolated collection " + CollectionLabel(r, {filters.Solo});
    const auto &muted = filters.Muted;
    for (auto id : muted)
        if (DefinitionOf(r, {id}) && (muted.size() == 1 || MatchesPlacement(r, e, MembershipTest(r, State(r).Entries.at(id)))))
            return "Hidden by " + Definition(r, id).Label();
    return "Filtered";
}

namespace {
void Icon(const SvgResource &icon, ImVec2 pos, ImU32 tint) {
    const float h = GetFrameHeight();
    icon.DrawIcon({pos.x + h * .5f, pos.y + h * .5f}, h * ui::IconScale, tint);
}

struct ObjectDisplay {
    const char *Label;
    const SvgResource &Icon;
    bool Bone{};
};
ObjectDisplay DisplayOf(const state::Registry &r, Entity object, const OutlinerIcons &icons) {
    if (r.all_of<BoneIndex>(object)) return {"Bone", icons.Bone, true};
    const auto *kind = r.try_get<const ObjectKind>(object);
    switch (kind ? kind->Value : ObjectType::Empty) {
        case ObjectType::Empty:
            if (r.all_of<AudioEmitter>(object)) return {"Sound", icons.Sound};
            return {"Empty", icons.Empty};
        case ObjectType::Mesh:
            if (const auto *geometry = r.try_get<const ObjectGeometry>(object))
                if (const auto *record = TryRecordOf(r, geometry->Entity); record && !record->Grids.empty()) return {"Volume", icons.Volume};
            return {"Mesh", icons.Mesh};
        case ObjectType::Armature: return {"Armature", icons.Bone};
        case ObjectType::Camera: return {"Camera", icons.Camera};
        case ObjectType::Light: return {"Light", icons.Light};
    }
    std::unreachable();
}

// Submit the control before a full-width tree row and paint it after the selection background.
struct EyeButton {
    ImVec2 Pos{GetCursorScreenPos()};
    bool Closed, Dim, Clicked, Hovered;
    EyeButton(bool closed, bool dim) : Closed(closed), Dim(dim) {
        Clicked = InvisibleButton("##eye", {GetFrameHeight(), GetFrameHeight()}, ImGuiButtonFlags_EnableNav);
        Hovered = IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);
    }
    void Draw(const OutlinerIcons &icons) const {
        const float alpha = Hovered ? 1.f : Dim ? .34f :
            Closed                              ? .65f :
                                                  1.f;
        Icon(Closed ? icons.Hidden : icons.Visible, Pos, GetColorU32(Hovered ? ImGuiCol_CheckMark : ImGuiCol_Text, alpha));
    }
};

EyeButton ObjectEye(state::Registry &r, Entity e, bool hidden) {
    const auto scene = FrameScene(r);
    const auto owner = SelectionOwner(r, e).first;
    const bool available = r.all_of<ViewportFilters>(scene) && InScene(r, owner, scene);
    const bool closed = available && r.get<const ViewportFilters>(scene).HiddenObjects.contains(owner);
    BeginDisabled(!available);
    EyeButton eye{closed, hidden && !closed};
    if (eye.Clicked) action::Emit(EyeAction{closed ? EyeAction::Show : EyeAction::Hide, owner, GetIO().KeyShift});
    if (eye.Hovered) {
        auto help = VisibilityReason(r, e);
        if (available) {
            if (!help.empty()) help += ". ";
            help += closed ? "Show " : "Hide ";
            help += (owner == e ? "this object" : "instance " + GetName(r, owner)) + std::string{" in this scene’s viewports. Shift-click includes children. Export is unchanged."};
        }
        CollectionInfo("Viewport visibility", std::move(help));
    }
    EndDisabled();
    return eye;
}

// Reserve the same trailing column for the eye and unlink buttons.
void Label(ImVec2 pos, float x, float right, const std::string &name, std::string_view detail, ImU32 color) {
    const float h = GetFrameHeight(), y = pos.y + GetStyle().FramePadding.y;
    auto *draw = GetWindowDrawList();
    float end = right - GetStyle().ItemSpacing.x;
    if (!detail.empty()) {
        const auto width = CalcTextSize(detail.data(), detail.data() + detail.size()).x;
        if (end - x > width + 3 * h) {
            end -= width;
            draw->AddText({end, y}, color, detail.data(), detail.data() + detail.size());
            end -= GetStyle().ItemSpacing.x;
        }
    }
    if (end > x) RenderTextEllipsis(draw, {x + GetStyle().FramePadding.x, y}, {end, pos.y + h}, end, name.data(), name.data() + name.size(), nullptr);
}

// Look up the authored row only when removing it. Display order is independent of rule order.
void RemoveInclude(const state::Registry &r, Entity id, const CollectionTarget &target) {
    const auto &list = Definition(r, id).Rules.Includes;
    if (auto it = std::ranges::find(list, target); it != list.end())
        action::Emit(Edit{{id}, Edit::Remove, true, uint32_t(it - list.begin())});
}

void UnlinkIcon(const OutlinerIcons &icons, ImVec2 pos, bool hovered) {
    const float h = GetFrameHeight();
    if (hovered) GetWindowDrawList()->AddCircleFilled({pos.x + h * .5f, pos.y + h * .5f}, h * .43f, GetColorU32(ImGuiCol_ButtonHovered));
    Icon(icons.Remove, pos, GetColorU32(ImGuiCol_Text, hovered ? 1.f : .58f));
}

bool IconButton(const char *id, const SvgResource &icon) {
    const auto pos = GetCursorScreenPos();
    const float h = GetFrameHeight();
    const bool pressed = Button(id, {h, h});
    Icon(icon, pos, GetColorU32(ImGuiCol_Text));
    return pressed;
}
} // namespace

void ObjectIdentity(state::Registry &r, Entity e, std::string name) {
    const auto &icons = r.Resources.get<const ViewportIcons>().Outliner;
    const float h = GetFrameHeight();
    Icon(DisplayOf(r, e, icons).Icon, GetCursorScreenPos(), GetColorU32(ImGuiCol_Text));
    Dummy({h, h});
    SameLine();
    SetNextItemWidth(-h - GetStyle().ItemSpacing.x);
    ui::Gesture(InputText("##name", &name), [&] { return action::nodes::RenameItem{e, name}; });
    ui::Describe("Object name", "Rename this object.");
    SameLine();
    ObjectEye(r, e, !VisibleInViewport(r, e)).Draw(icons);
}

void CollectionSummary(state::Registry &r, Entity e, bool single) {
    if (!r.all_of<CollectionView>(FrameScene(r))) return;
    auto &b = State(r);
    const auto &icons = r.Resources.get<const ViewportIcons>().Outliner;
    const bool selected = !single && r.all_of<Selected>(e);
    if (std::exchange(b.SummaryObject, e) != e || selected != b.SummarySelected) {
        b.SummarySelected = selected;
        b.Summary.clear();
        b.DetailWidth = 0;
        const auto objects = selected ? std::span{b.SelectedObjects(r)} : std::span<const Entity>{&e, 1};
        for (auto *entry : b.Order) {
            auto item = MembershipOf(r, *entry, objects);
            if (item.Detail.empty()) continue;
            b.DetailWidth = std::max(b.DetailWidth, CalcTextSize(item.Detail.c_str()).x);
            b.Summary.push_back(std::move(item));
        }
    }

    const float h = GetFrameHeight(), width = GetContentRegionAvail().x;
    const float rowWidth = std::max(1.f, width - h - GetStyle().ItemSpacing.x);
    const auto *add = "Add to Collection...";
    if (Button(rowWidth < CalcTextSize(add).x + 2 * GetStyle().FramePadding.x ? "Add..." : add, {rowWidth, h})) PickerRequest(r, selected ? AssignCollection{} : AssignCollection{.Route = CollectionRoute(r, e)});
    ui::Describe("Add to Collection", "Choose a collection or type a new name. Press M in the viewport to open the same picker.");
    SameLine();
    if (IconButton("##newCollection", icons.NewCollection)) {
        action::Emit(TextEdit{{}, {}, TextEdit::FromSelection, selected ? Null : e});
        Draft(r).RenameRequested = true;
    }
    ui::Describe("New collection", "Add to a new collection and edit its name in the Scene panel.");

    // Use a uniform height for clipped rows, even when only one needs a second line.
    const bool stacked = rowWidth <= b.DetailWidth + 4 * h;
    const float height = h + (stacked ? GetTextLineHeight() : 0.f);
    ui::ClippedRows(b.Summary, [&](const Browser::Membership &item, int) {
        const auto &entry = b.Entries.at(item.Id);
        const auto pos = GetCursorScreenPos();
        if (Selectable("##collection", false, 0, {rowWidth, height})) {
            Reveal(r, item.Id, !item.Removable);
        }
        if (IsItemHovered()) CollectionInfo(entry.Label, item.Detail + (item.Removable ? ". Show in the Scene panel." : ". Show the collection rules."), entry.Path);
        Icon(icons.Collection, pos, GetColorU32(ImGuiCol_Text, .8f));
        const float x = pos.x + h, right = pos.x + width - h;
        const auto muted = GetColorU32(ImGuiCol_Text, .65f);
        Label(pos, x, right, entry.Label, stacked ? std::string_view{} : item.Detail, muted);
        if (stacked) {
            PushStyleColor(ImGuiCol_Text, muted);
            Label({pos.x, pos.y + GetTextLineHeight()}, x, pos.x + width, item.Detail, {}, 0);
            PopStyleColor();
        }
        if (item.Removable) {
            SameLine();
            const auto button = GetCursorScreenPos();
            if (InvisibleButton("Remove", {h, h}, ImGuiButtonFlags_EnableNav)) {
                if (selected) action::Emit(Edit{{item.Id}, Edit::UnlinkSelection});
                else RemoveInclude(r, item.Id, {CollectionRoute(r, e)});
            }
            UnlinkIcon(icons, button, IsItemHovered());
            ui::Describe("Remove from collection", selected ? "Remove selected objects from this collection without deleting them." : "Remove this object from the collection without deleting it.");
        }
    });
}

namespace {
void Uses(state::Registry &r, Entity id, bool navigate = false, std::string *info = nullptr) {
    auto &b = State(r);
    auto &users = b.Users[{id}];
    const auto link = [&](const std::string &label, CollectionKey key) {
        if (info) {
            *info += "\n" + label;
            return;
        }
        if (navigate && r.all_of<ObjectKind>(key.Owner) && !InScene(r, key.Owner, b.Scene)) TextDisabled("%s  (outside this scene)", label.c_str());
        else if (!navigate || (!DefinitionOf(r, key) && key.Role != CollectionRole::Named)) TextWrapped("%s", label.c_str());
        else if (Selectable(label.c_str())) {
            if (b.Entries.contains(key.Owner)) Reveal(r, key.Owner);
            else {
                if (r.all_of<ObjectKind>(key.Owner)) ShowObject(r, key.Owner, key.Role);
                else action::Emit(action::selection::Select{key.Owner});
            }
        }
    };
    for (auto [user, ref] : users.Live) {
        auto label = b.Entries.contains(user.Owner) ? b.Entries.at(user.Owner).Label : CollectionLabel(r, user);
        if (ref.List && ref.Expression) label += "  (list and expression)";
        else label += ref.Expression ? "  (expression)" : "  (list)";
        link(label, user);
    }
    for (auto e : users.Materials) link(GetName(r, e) + "  (material binding)", {e});
    for (auto &[e, paths] : users.Inactive)
        for (auto &path : paths) {
            const auto label = GetName(r, e) + "  (inactive variant)  " + path;
            if (info) *info += "\n" + label;
            else TextDisabled("%s", label.c_str());
        }
}

void Drop(state::Registry &r, CollectionKey key, std::optional<bool> rule = {}) {
    const auto id = key.Owner;
    if (!BeginDragDropTarget()) return;
    auto &draft = Draft(r);
    if (const auto source = DraggedItem(); source != Null && (!rule || draft.FromTree)) {
        draft.DragTarget = true;
        auto a = draft.Drag;
        a.To = id;
        std::string error;
        if (!draft.DragValid || !r.valid(source)) error = "Scene or selection changed. Drag again.";
        else if (!rule) error = CheckAssignment(r, a);
        const auto verb = !rule ? "Add" : *rule ? "Include" :
                                                  "Exclude";
        auto help = !error.empty() ? error : a.Link != Null ? draft.DragLabel :
                                                              std::format("{} {} object{}", verb, draft.DragCount, draft.DragCount == 1 ? "" : "s");
        if (error.empty() && key.Role == CollectionRole::Named) Uses(r, id, false, &help);
        CollectionInfo(CollectionLabel(r, key), std::move(help), CollectionPath(r, key));
        if (error.empty() && AcceptDragDropPayload("CollectionItem")) {
            if (rule) action::Emit(Edit{key, a.Route.empty() ? Edit::Selection : Edit::Set, *rule, 0, std::move(a.Route)});
            else action::Emit(std::move(a));
        }
    }
    EndDragDropTarget();
}
} // namespace

static void AssignmentMenu(state::Registry &r, Browser &b, ui::CollectionDraft::Assignment &menu) {
    auto &pick = menu.Target;
    const auto single = pick.Route.empty() ? Null : CollectionObject(r, {pick.Route});
    const auto objects = pick.Route.empty() ? std::span{b.SelectedObjects(r)} : std::span{&single, 1};
    if (objects.empty()) {
        TextUnformatted("Collections target the entire point instancer.");
        for (auto e : SelectedInstancers(r))
            if (Button(("Use all placements of " + GetName(r, e)).c_str())) menu.Target.Route = {e};
        if (Button("Cancel")) CloseCurrentPopup();
        return;
    }
    if (!r.valid(objects.front()) || (pick.From != Null && !DefinitionOf(r, {pick.From}))) {
        CloseCurrentPopup();
        return;
    }
    const bool move = pick.From != Null;
    if (move) Text("Move %s from %s", GetName(r, objects.front()).c_str(), Definition(r, pick.From).Label().c_str());
    else if (objects.size() == 1) Text("Add %s", GetName(r, objects.front()).c_str());
    else Text("Add %zu selected objects", objects.size());
    if (pick.Route.empty() && HasSelectedPlacements(r)) TextDisabled("Individual point placements will be skipped.");
    if (std::ranges::any_of(objects, [&](Entity e) { return HiddenIn(r, e, b.Scene); })) TextDisabled("Includes hidden objects");
    Spacing();
    if (std::exchange(menu.Focus, false)) SetKeyboardFocusHere();
    const float width = std::min(GetFontSize() * 26, GetIO().DisplaySize.x - 40);
    SetNextItemWidth(width);
    auto &search = menu.Search;
    search.Input("Find a collection or type a new name");
    auto &to = pick.To;
    if (search.Changed) to = Null;
    const auto query = action::scene::TrimCollectionName(search.Text);
    std::vector<Entity> choices;
    for (auto *entry : b.Order)
        if (entry->Id != pick.From && MatchesSearch(entry->Label, query)) choices.push_back(entry->Id);
    // Prefer a full name over incidental substring matches.
    if (!query.empty()) {
        const auto match = std::ranges::find_if(choices, [&](Entity id) { return Definition(r, id).Label() == query; });
        if (match != choices.end()) std::rotate(choices.begin(), match, match + 1);
    }
    if (!move && pick.Route.size() < 2) choices.insert(query.empty() ? choices.begin() : choices.end(), Null);
    const auto assignment = [&](Entity id) { return AssignCollection{id, pick.From, pick.Route}; };
    const auto error = [&](Entity id) -> const std::string & {
        static const std::string empty;
        if (id == Null) return empty;
        // Adding to any alias has the same requirements. A move must also check the actual destination for dependencies.
        auto [it, fresh] = menu.Eligibility.try_emplace(move ? id : b.Entries.at(id).Source->Id);
        if (fresh) it->second = CheckAssignment(r, assignment(id));
        return it->second;
    };
    const auto draw = [&](int i, bool highlighted) {
        const auto id = choices[i];
        const auto &message = error(id);
        std::string label;
        if (id == Null) label = query.empty() ? "+ New collection" : "+ Create “" + std::string{query} + "”";
        else {
            const auto &entry = b.Entries.at(id);
            label = entry.Label;
            if (auto membership = MembershipOf(r, entry, objects); !membership.Detail.empty()) label += "   " + membership.Detail;
            if (!message.empty()) label += "   · Rules";
        }
        ui::ScopedID itemID{id};
        SetCursorPosX(GetCursorPosX() + GetStyle().FramePadding.x);
        const bool clicked = ui::SelectableRow(label.c_str(), highlighted, 0, ImGuiSelectableFlags_NoAutoClosePopups);
        if (id == Null) ui::Describe("New collection", "Create a collection from the selection and keep existing memberships.");
        else if (IsItemHovered()) {
            auto help = message.empty() ? "Add the selection to this collection." : message;
            Uses(r, id, false, &help);
            const auto &entry = b.Entries.at(id);
            CollectionInfo(entry.Label, std::move(help), entry.Path);
        }
        return clicked;
    };
    if (const auto chosen = search.Results(int(choices.size()), width, draw, "No matching collections")) {
        const auto id = choices[*chosen];
        to = Null;
        if (id == Null) {
            action::Emit(TextEdit{{}, std::string{query}, TextEdit::FromSelection, pick.Route.empty() ? Null : pick.Route.front()});
            if (query.empty()) Draft(r).RenameRequested = true;
        } else if (!error(id).empty()) {
            Reveal(r, id, true);
        } else if (move && (b.Users[{id}].Count() || b.Users[{pick.From}].Count())) to = id;
        else action::Emit(assignment(id));
        if (to == Null) CloseCurrentPopup();
    }
    if (to != Null && DefinitionOf(r, {to}) && error(to).empty()) {
        SeparatorText("Affected users");
        Uses(r, pick.From);
        Uses(r, to);
        if (Button(("Confirm move to " + Definition(r, to).Label()).c_str())) {
            action::Emit(pick);
            CloseCurrentPopup();
        }
    }
}

void CollectionPicker(state::Registry &r) {
    auto &picker = Draft(r).Picker;
    Popup("Assign collection", picker && std::exchange(picker->Open, false), [&] {
        if (!picker) return CloseCurrentPopup();
        AssignmentMenu(r, State(r), *picker);
    });
    if (picker && !IsPopupOpen("Assign collection")) picker.reset();
}

const CollectionKey *PendingCollectionControl(const state::Registry &r) {
    const auto &b = r.Resources.get<const SceneChanges>().Browser;
    return b && b->Scene == FrameScene(r) ? &b->Pending : nullptr;
}

static void MemberRows(const state::Registry &r, std::span<const Entity> members, bool paths) {
    ui::ClippedRows(members, [&](Entity e, int) {
        const auto [owner, placement] = SelectionOwner(r, e);
        const auto label = paths ? usd::PrimPathOf(r, e) : GetName(r, e);
        if (paths ? Selectable(label.c_str()) : ui::SelectableRow(label.c_str(), r.all_of<Selected>(owner), 0))
            action::Emit(action::selection::Select{owner, placement});
        if (owner != e && IsItemHovered()) CollectionInfo(GetName(r, e), "Selects instance " + GetName(r, owner), usd::PrimPathOf(r, e));
    });
}

static void MemberCommands(CollectionKey key) {
    const auto button = [&](const char *label, Edit::Op op) {
        if (Button(label)) action::Emit(Edit{key, op});
    };
    button("Select members", Edit::Select);
    SameLine();
    button("Frame", Edit::Frame);
    button("Add to selection", Edit::AddSelection);
    SameLine();
    button("Deselect", Edit::Deselect);
}

void CollectionEditor(state::Registry &r, CollectionKey key) {
    auto &b = State(r);
    auto &draft = Draft(r).Expression;
    if (b.Pending == key) {
        SetScrollHereY();
        b.Pending = {};
    }
    const auto edit = [&](Edit::Op op, bool include = false, uint32_t row = 0, std::vector<state::Entity> route = {}) {
        action::Emit(Edit{key, op, include, row, std::move(route)});
    };
    const auto nextButton = [&](const char *label, Edit::Op op, bool include = false) {
        SameLine();
        if (Button(label)) edit(op, include);
    };
    const bool named = key.Role == CollectionRole::Named;
    const auto &data = *DefinitionOf(r, key);
    const auto picker = [&](const char *label, std::optional<Edit::Op> op = {}) {
        if (!BeginCombo(label, op ? "Choose collection" : "Choose expression")) return;
        for (auto *candidate : b.Order) {
            const auto id = candidate->Id;
            if (id == key.Owner) continue;
            const auto &set = Definition(r, id);
            const auto &rules = set.Rules;
            if (!op && (rules.Expression.empty() || set.Name.contains(':') || set.Name == "_")) continue;
            if (op == Edit::Include && rules.Mode == CollectionMode::Expression && rules.Includes.empty() && rules.Excludes.empty() && !rules.Root(false)) continue;
            const auto &entry = *candidate;
            ui::ScopedID candidateID{id};
            if (Selectable(entry.Label.c_str())) {
                if (op) edit(*op, true, 0, {id});
                else {
                    auto path = entry.Path;
                    path.replace(path.find(".collection:"), 12, ":");
                    draft.Pattern += (draft.Pattern.empty() ? "%" : " + %") + path;
                    draft.ClearPreview();
                }
            }
            if (IsItemHovered()) CollectionInfo(entry.Label, "Use this collection in the rule.", entry.Path);
        }
        EndCombo();
    };
    const bool expression = named ? b.Entries.at(key.Owner).Expression : UsesCollectionExpression(r, key);
    if (!named) {
        const auto *ref = SharedCollectionInput(data, key.Role, expression);
        const bool simple = !expression && data.Includes.empty() && data.Excludes.empty();
        const char *label = simple ? (data.Root(CollectionDefaultsToAll(key.Role)) ? "All" : "None") : "Custom";
        TextUnformatted(ref ? CollectionLabel(r, ref->Set).c_str() : label);
        if (Button("All")) edit(Edit::Reset, true);
        nextButton("None", Edit::Reset);
        const auto gap = GetStyle().ItemSpacing.x;
        if (GetContentRegionAvail().x - (GetItemRectMax().x - GetCursorScreenPos().x) >= CalcTextSize("Choose collection").x + 2 * GetStyle().FramePadding.x + GetFrameHeight() + gap) SameLine();
        SetNextItemWidth(-FLT_MIN);
        picker("##Share", Edit::Share);
        ui::Describe("Share collection", "Use a named collection to drive this rule.");
        if (ref && DefinitionOf(r, ref->Set) && ref->Route.empty()) {
            if (Button("Go to collection")) Reveal(r, ref->Set.Owner);
            nextButton("Make local", Edit::Local);
        }
        if (!TreeNode("Custom rules")) return;
        if (Button("Promote to named")) edit(Edit::Promote);
    }
    if (data.Mode == CollectionMode::Automatic) {
        if (expression) TextDisabled("Expression active · no list rules apply");
        else TextDisabled("%s", data.Expression.empty() ? "List active · no expression" : "List rules take precedence");
    }
    int mode = int(data.Mode);
    if (Combo("Mode", &mode, "Automatic\0List\0Expression\0")) edit(Edit::Mode, false, uint32_t(mode));
    ui::Describe("Mode", "Automatic uses list rules when present. Included sets supply their list rules. Pattern references read their expressions.");
    if (expression || !data.Expression.empty()) TextWrapped("%s", CollectionExpression(r, key, data).c_str());
    Popup("Expression", Button("Edit expression"), [&] {
        if (IsWindowAppearing()) draft = {.Key = key, .Pattern = CollectionExpression(r, key, data)};
        if (draft.Key != key) return CloseCurrentPopup();
        SetNextItemWidth(GetFontSize() * 26);
        const bool enter = InputText("##pattern", &draft.Pattern, ImGuiInputTextFlags_EnterReturnsTrue);
        if (IsItemEdited()) draft.ClearPreview();
        TextDisabled("USD pattern, e.g. /World//Window*");
        picker("Insert reference");
        TextDisabled("Applying selects expression mode and retains list rules.");
        const bool preview = Button("Preview");
        SameLine();
        if (enter || preview || Button("Apply")) {
            auto query = QueryPattern(r, key, data, draft.Pattern);
            draft.Error = std::move(query.Error);
            if (draft.Error.empty()) {
                if (preview) draft.Matches = query.Members(r, b.Scene);
                else {
                    action::Emit(TextEdit{key, draft.Pattern, TextEdit::Expression});
                    CloseCurrentPopup();
                }
            }
        }
        SameLine();
        if (Button("Cancel")) CloseCurrentPopup();
        if (!draft.Error.empty()) TextWrapped("%s", draft.Error.c_str());
        else if (draft.Matches) {
            const auto &hits = *draft.Matches;
            Text("%zu preview matches", hits.size());
            if (BeginChild("preview", {0, GetTextLineHeightWithSpacing() * 5}))
                ui::ClippedRows(hits, [&](Entity e, int) { TextUnformatted(usd::PrimPathOf(r, e).c_str()); });
            EndChild();
        }
    });
    nextButton("Capture as list", Edit::Capture);
    for (const auto &ref : data.References)
        if (b.Entries.contains(ref.Set.Owner) && Selectable(("Expression input   " + CollectionPath(r, ref.Set)).c_str())) Reveal(r, ref.Set.Owner);
    if (!expression || TreeNode("Stored list rules")) {
        int expansion = int(data.Expand);
        if (Combo("Expansion", &expansion, "Include descendants\0Only listed objects\0Descendants and properties\0")) edit(Edit::Expand, false, uint32_t(expansion));
        BeginDisabled(data.Expand == Expansion::Exact);
        bool root = data.Root(CollectionDefaultsToAll(key.Role));
        if (Checkbox("Start with all", &root)) edit(Edit::Root, root);
        EndDisabled();
        TextDisabled("Later includes take precedence at the same path.");
        for (bool include : {true, false}) {
            const auto &targets = data.Targets(include);
            const char *name = include ? "Include" : "Exclude";
            ui::ScopedID listID{name};
            ui::ClippedRows(targets, [&](const CollectionTarget &target, uint32_t row) {
                if (ui::RemoveButton("Clear rule", "Remove this entry and resume inherited membership.")) edit(Edit::Remove, include, row);
                SameLine();
                if (include && targets.size() > 1)
                    for (bool up : {true, false}) {
                        BeginDisabled(up ? !row : row + 1 == targets.size());
                        if (Button(up ? "Up" : "Down")) edit(up ? Edit::Earlier : Edit::Later, true, row);
                        EndDisabled();
                        SameLine();
                    }
                if (target.Set.Owner == state::Null && target.Path.empty() && !target.Route.empty()) {
                    if (Button(include ? "Exclude" : "Include")) edit(Edit::Set, !include, 0, target.Route);
                    SameLine();
                }
                std::string text = name;
                for (auto part : target.Route) text += " / " + GetName(r, part);
                if (target.Set.Owner != state::Null) text += " / " + CollectionLabel(r, target.Set);
                text += target.Path;
                if (Selectable(text.c_str())) {
                    if (b.Entries.contains(target.Set.Owner)) Reveal(r, target.Set.Owner);
                    else if (!target.Route.empty()) action::Emit(action::selection::Select{target.Route.front()});
                }
            });
            if (Button("Selection")) edit(Edit::Selection, include);
            SameLine();
            if (BeginCombo(name, "Choose object")) {
                const auto &members = Matches(r, key);
                ui::ClippedRows(Matches(r, {}), [&](state::Entity e, int) {
                    BeginDisabled(e == key.Owner);
                    if (Selectable(usd::PrimPathOf(r, e).c_str(), std::ranges::binary_search(members, e) == include))
                        edit(Edit::Set, include, 0, action::scene::CollectionRoute(r, e));
                    EndDisabled();
                });
                EndCombo();
            }
            Drop(r, key, include);
            ui::Describe(name, "Choose an object or drop it here from the object tree. Checkmarks show effective membership.");
        }
        picker("Include set", Edit::Include);
        if (expression) TreePop();
    }
    const auto active = FindActiveEntity(r);
    if (active != state::Null && r.all_of<ObjectKind>(active) && !r.all_of<SubElementOf>(active) && TreeNode("USD properties and subsets")) {
        TextWrapped("%s", usd::PrimPathOf(r, active).c_str());
        if (b.Inspect != active) {
            b.Inspect = active;
            b.Paths = CollectionPaths(r, active);
            b.Properties.clear();
        }
        auto [it, fresh] = b.Properties.try_emplace(key);
        if (fresh) it->second = ResolveCollection(r, key, Null, {.Inspect = active, .Paths = b.Paths});
        if (!it->second.Error.empty()) TextWrapped("%s", it->second.Error.c_str());
        if (expression) TextDisabled("Edit the expression to change these matches.");
        ui::ClippedRows(b.Paths, [&](const std::string &path, int) {
            const bool included = it->second.Contains(r, active, path);
            if (Selectable(path.c_str(), included, expression ? ImGuiSelectableFlags_Disabled : 0))
                action::Emit(TextEdit{key, path, included ? TextEdit::ExcludePath : TextEdit::IncludePath});
        });
        TreePop();
    }
    if (named) return;
    MemberCommands(key);
    if (TreeNode("Members")) {
        const auto &members = Matches(r, key, true);
        Text("%zu paths in this scene", members.size());
        MemberRows(r, members, true);
        TreePop();
    }
    TreePop();
}

static void CollectionBindings(const state::Registry &r, state::Entity set, const CollectionUsage &users) {
    using Edit = action::scene::EditSiteBinding;
    if (!TreeNode("Material bindings")) return;
    const auto picker = [&](state::Entity owner, uint32_t row, state::Entity current) {
        const bool add = row == InvalidOffset;
        ui::ChoiceCombo("##material", current, [&] { return SortedEntities(r.view<const Material>()); }, [&](state::Entity e) -> std::string_view {
            if (e == state::Null && add) return "Bind material";
            if (const auto *material = r.try_get<const Material>(e)) return material->Name;
            return "Missing material"; }, [&](auto material) { action::Emit(Edit{owner, add ? Edit::Add : Edit::Assign, row, set, material}); });
    };
    const auto active = FindActiveEntity(r);
    if (active != state::Null && r.all_of<ObjectKind>(active) && !r.all_of<SubElementOf>(active)) {
        TextWrapped("Bind at %s and its descendants", GetName(r, active).c_str());
        picker(active, InvalidOffset, state::Null);
    } else TextDisabled("Select the object defining the binding scope.");
    for (auto e : users.Materials) {
        const auto &site = r.get<const ObjectMaterialVariants>(e).Site;
        ui::ScopedID ownerID{e};
        for (uint32_t i = 0; i < site.size(); ++i) {
            const auto &b = site[i];
            if (b.Set != set) continue;
            ui::ScopedID bindingID{int(i)};
            SeparatorText(GetName(r, e).c_str());
            TextDisabled("%s.%s", MaterialSubsetsOf(r, e).Path(b.Slot).c_str(), b.Relationship.c_str());
            picker(e, i, b.Material);
            auto strong = b.Strong;
            if (Checkbox("Stronger than descendants", &strong)) action::Emit(Edit{e, Edit::Strength, i});
            int purpose = int(b.Purpose);
            if (Combo("Purpose", &purpose, "All\0Full\0Preview\0")) action::Emit(Edit{e, Edit::Purpose, i, set, b.Material, BindingPurpose(purpose)});
            if (i && site[i - 1].Slot == b.Slot && Button("Earlier")) action::Emit(Edit{e, Edit::Earlier, i});
            if (i + 1 < site.size() && site[i + 1].Slot == b.Slot && Button("Later")) action::Emit(Edit{e, Edit::Later, i});
            if (Button("Unbind")) action::Emit(Edit{e, Edit::Remove, i});
        }
    }
    TreePop();
}

namespace {
void BuildRows(state::Registry &r, Browser &b, const OutlinerRows &tree, bool reveal) {
    auto &view = View(r);
    const auto focusPath = b.FocusRow ? b.SpanAt(*b.FocusRow).Path : 0;
    b.Rows.clear();
    b.Count = 0;
    b.FocusRow.reset();
    b.Rebuild = false;
    // Collection disclosure only rearranges spans. Keep already ordered branches until their inputs change.
    if (std::exchange(b.TreeRevision, tree.Revision) != tree.Revision) b.Branches.clear();

    const auto objects = [&](Entity id, uint64_t path, int depth, std::span<const OutlinerRows::Row> rows) {
        if (rows.empty()) return;
        b.Rows.push_back({id, Null, path, b.Count, depth, rows});
        b.Count += int(rows.size());
    };
    if (!view.ShowCollections || b.Order.empty()) {
        if (view.ShowObjects) objects(Null, 0, 0, tree.Rows);
        return;
    }
    const bool filter = !tree.Search.empty();
    // Disclosure and search never change the graph. Keep one route per collection for reveal.
    const bool all = view.All || r.view<const Scene>().size() < 2;
    if (std::exchange(b.IncludeOtherScenes, all) != all) {
        b.Branches.erase(Null);
        b.Grouped.clear();
        b.Roots.clear();
        auto visible = b.Order | std::views::filter([&](auto *e) { return all || e->Listed; });
        for (auto *entry : b.Order) {
            entry->Nested = false;
            entry->Parent = nullptr;
        }
        for (auto *entry : visible) {
            for (auto *child : entry->Children) child->Nested = true;
            if (entry->Simple)
                for (auto e : entry->Direct) b.Grouped.emplace(e);
        }
        for (auto *entry : visible)
            if (!entry->Nested) b.Roots.push_back(entry);
        auto pending = b.Roots;
        for (size_t i = 0; i < pending.size(); ++i)
            for (auto *child : pending[i]->Children)
                if (!child->Parent) {
                    child->Parent = pending[i];
                    pending.push_back(child);
                }
        // Cycles imported from USD can have no root.
        for (auto *entry : visible)
            if (entry->Nested && !entry->Parent) b.Roots.push_back(entry);
    }
    std::vector<uint64_t> opening;
    if (reveal) b.ForEachBranchTo(view.Focus, [&](uint64_t prefix) {
        if (!view.Open.contains(prefix)) opening.push_back(prefix);
    });
    if (!opening.empty()) action::Post(Browse{Browse::ExpandTo, view.Focus});
    const auto visit = [&](this auto &&self, Browser::Entry &entry, Entity owner, uint64_t prefix, int depth) -> void {
        const auto id = entry.Id;
        const auto path = Browser::Branch(prefix, id);
        if (view.Focus == id && (!b.FocusRow || path == focusPath)) b.FocusRow = b.Count;
        b.Rows.push_back({id, owner, path, b.Count++, depth, {}, entry.Visiting});
        if (entry.Visiting || (!view.Open.contains(path) && !std::ranges::contains(opening, path))) return;
        entry.Visiting = true;
        if (!filter)
            for (auto *child : entry.Children) self(*child, id, path, depth + 1);
        if (view.ShowObjects) {
            const bool direct = entry.Simple && !filter;
            const auto source = direct ? id : entry.Source->Id;
            auto [it, fresh] = b.Branches.try_emplace(source);
            if (fresh) {
                const auto &members = direct ? entry.Direct : Matches(r, {id});
                it->second = CollectionObjectRows(r, tree, members, b.SceneOrder);
            }
            objects(id, path, depth + 1, it->second);
        }
        entry.Visiting = false;
    };
    for (auto *entry : filter ? b.Order : b.Roots)
        if (!filter || ((all || entry->Listed) && MatchesSearch(entry->Label, tree.Search))) visit(*entry, Null, 0, 0);
    if (!view.ShowObjects) return;
    if (filter) return objects(Null, 0, 0, tree.Rows);
    auto [root, fresh] = b.Branches.try_emplace(Null);
    if (fresh && !b.Grouped.empty()) root->second = UngroupedObjectRows(r, tree, b.Grouped);
    objects(Null, 0, 0, b.Grouped.empty() ? tree.Rows : root->second);
}

// All rows and inspector controls in this panel read the same scene and workspace.
struct CollectionPanel {
    state::Registry &r;
    Browser &b;
    const CollectionView &view;
    const ViewportFilters &filters;
    const OutlinerRows &tree;
    ui::CollectionDraft &draft;
    const OutlinerIcons &icons = r.Resources.get<const ViewportIcons>().Outliner;
    Entity revealObject{Null};

    void Eye(Entity id, std::optional<size_t> count) {
        const bool solo = id == filters.Solo;
        const bool closed = filters.Muted.contains(id);
        EyeButton eye{closed && filters.Solo == Null, filters.Solo != Null && !solo};
        const bool isolate = CtrlClick(eye.Clicked);
        if ((eye.Clicked || isolate || eye.Hovered) && !count) count = Matches(r, {id}).size();
        if ((eye.Clicked || isolate) && (*count || (isolate ? solo : closed || filters.Solo != Null))) {
            if (isolate || filters.Solo != Null) action::Emit(EyeAction{EyeAction::Isolate, isolate && !solo ? id : Null});
            else action::Emit(EyeAction{closed ? EyeAction::Show : EyeAction::Hide, id});
        }
        eye.Draw(icons);
        if (eye.Hovered) {
            std::string help;
            if (filters.Solo != Null) help = "Click to restore collection filters.";
            else if (!*count && !closed) help = "No matching objects in this scene.";
            else if (closed) help = "Show this collection. Other hidden collections still apply.";
            else help = "Hide matching objects in this scene’s viewports.";
            if (*count || solo) help += " Command-click or Control-click to toggle isolation.";
            CollectionInfo("Collection visibility", std::move(help));
        }
    }

    void EditName(Entity id) {
        SetNextItemWidth(-GetFrameHeight() - GetStyle().ItemSpacing.x);
        // Keep the focus outline inside the fixed-height tree row.
        PushStyleColor(ImGuiCol_NavCursor, 0u);
        auto &text = draft.Name;
        const bool enter = InputText("##rename", &text, ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
        PopStyleColor();
        RenderNavCursor({GetItemRectMin(), GetItemRectMax()}, GetItemID(), ImGuiNavRenderCursorFlags_Compact);
        if (enter || IsItemDeactivated()) {
            const auto name = action::scene::TrimCollectionName(text);
            if (!IsKeyPressed(ImGuiKey_Escape) && !name.empty() && name != Definition(r, id).Label()) {
                action::Emit(TextEdit{{id}, std::string{name}, TextEdit::Rename});
                if (!MatchesSearch(name, tree.Search)) {
                    Reveal(r, id);
                } else draft.ScrollToFocus = true;
            }
            draft.Editing.reset();
        } else if (!IsItemActive()) SetKeyboardFocusHere(-1);
    }

    static float Indent(int depth) {
        return std::min(std::max(0.f, GetContentRegionAvail().x - 6 * GetFrameHeight()), GetStyle().IndentSpacing * depth);
    }

    void ObjectRow(const Browser::Span &span, const OutlinerRows::Row &item, int row) {
        const auto id = span.Id, e = item.Entity;
        const auto [owner, placement] = SelectionOwner(r, e);
        const auto [label, icon, bone] = DisplayOf(r, e, icons);
        const auto *entry = id != Null ? &b.Entries.at(id) : nullptr;
        const bool direct = entry && entry->Simple && entry->Includes(e);
        bool context = false;
        if (item.Depth && !bone && view.ShowCollections) {
            if (!entry) context = tree.Search.empty() && b.Grouped.contains_index(state::Index(e));
            else if (entry->Simple && tree.Search.empty()) context = !direct;
            else context = !std::ranges::binary_search(Matches(r, {id}), e);
        }
        const auto *placements = placement != InvalidOffset ? r.try_get<const PlacementSelection>(owner) : nullptr;
        const bool selected = r.any_of<Selected, BoneSelection>(owner) || (placements && placements->Placements.contains(placement));
        const bool ancestor = !selected && tree.SelectedAncestors.contains(e);
        const bool hidden = !bone && HiddenIn(r, e, b.Scene);
        const bool searching = id == Null && !tree.Search.empty();
        auto flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_OpenOnDoubleClick | ImGuiTreeNodeFlags_SpanFullWidth |
            ImGuiTreeNodeFlags_FramePadding | ImGuiTreeNodeFlags_NoTreePushOnOpen;
        if (!item.HasChildren) flags |= ImGuiTreeNodeFlags_Leaf;
        if (selected || ancestor) flags |= ImGuiTreeNodeFlags_Selected;
        const auto pos = GetCursorScreenPos();
        const float h = GetFrameHeight(), width = GetContentRegionAvail().x, indent = Indent(span.Depth + item.Depth);
        ui::ScopedID objectID{e};
        // Claim the trailing hit area first so selection still spans the entire row.
        std::optional<EyeButton> eye;
        if (!bone) {
            SetCursorScreenPos({pos.x + width - h, pos.y});
            eye = ObjectEye(r, e, hidden);
            SetCursorScreenPos(pos);
        }
        const float right = pos.x + width - (direct ? 2 : 1) * h;
        bool unlinkHovered = false;
        if (direct) {
            SetCursorScreenPos({right, pos.y});
            if (InvisibleButton("Remove", {h, h}, ImGuiButtonFlags_EnableNav)) RemoveInclude(r, id, {CollectionRoute(r, e)});
            unlinkHovered = IsItemHovered();
            if (unlinkHovered) CollectionInfo("Remove from collection", "Remove this object from " + Definition(r, id).Label() + " without deleting it.");
            SetCursorScreenPos(pos);
        }
        if (ancestor) PushStyleColor(ImGuiCol_Header, GetColorU32(ImGuiCol_Header, .4f));
        if (context || hidden) PushStyleColor(ImGuiCol_Text, GetColorU32(ImGuiCol_Text, selected ? .72f : .55f));
        SetCursorPosX(GetCursorPosX() + indent);
        SetNextItemOpen(searching || tree.Open.contains(e));
        SetNextItemSelectionUserData((ImGuiSelectionUserData(row) << 32) | state::Integral(e));
        const bool open = TreeNodeEx("##object", flags);
        if (item.HasChildren && !searching && open != tree.Open.contains(e)) {
            if (const auto at = PlacedAtOf(r, e)) action::Post(action::scene::ExpandObject{at->Owner, open, at->Node, at->Placement});
            else action::Post(action::scene::ExpandObject{e, open});
        }
        const auto name = GetName(r, e);
        auto color = GetColorU32(ImGuiCol_Text, .6f);
        if (!context && (placement == InvalidOffset ? r.any_of<Active, BoneActive>(owner) : placements && placements->Active == placement)) {
            const auto &theme = r.get<const ViewportTheme>(state::Document);
            const auto c = bone ? DeriveThemeColors(theme).BoneActive : theme.Colors.ObjectActive;
            color = GetColorU32(ImVec4{c.x, c.y, c.z, 1.f});
        }
        Icon(icon, {pos.x + indent + h, pos.y}, color);
        Label(pos, pos.x + indent + 2 * h, right, name, label, color);
        if (context || hidden) PopStyleColor();
        if (ancestor) PopStyleColor();
        if (IsItemHovered()) {
            std::string help;
            if (context) help = "Shown here because its parent is " + GetName(r, ParentOrNull(r, e)) + ". " +
                (entry ? "It isn’t a member of " + entry->Label + "." : "It belongs to another collection.");
            else if (owner != e) help = "Selects instance " + GetName(r, owner);
            else if (!bone) help = "Drag to a collection or press M to add the selection.";
            if (hidden) help += "\n" + VisibilityReason(r, e);
            CollectionInfo(name, std::move(help), usd::PrimPathOf(r, e));
        }
        const bool addressable = r.all_of<ObjectKind>(e) && !r.all_of<SubElementOf>(e) && (!state::IsDerived(e) || !CollectionRoute(r, e).empty());
        if (addressable) DragSource(r, e, !state::IsDerived(e));
        if (BeginPopupContextItem()) {
            if (id != Null && MenuItem("Show in object hierarchy")) revealObject = e;
            if (addressable && MenuItem("Add to collection...")) RequestCollectionPicker(r, e);
            if (direct && addressable && MenuItem(("Move from " + Definition(r, id).Label() + "...").c_str())) PickerRequest(r, {.From = id, .Route = CollectionRoute(r, e)});
            if (entry && !context && MenuItem("Edit rules")) {
                action::Emit(Browse{Browse::Rules, id});
            }
            if (MenuItem("Copy USD path")) SetClipboardText(usd::PrimPathOf(r, e).c_str());
            EndPopup();
        }
        if (direct) UnlinkIcon(icons, {right, pos.y}, unlinkHovered);
        if (eye) eye->Draw(icons);
    }

    void HeaderRow(const Browser::Span &span) {
        const auto id = span.Id;
        const auto &entry = b.Entries.at(id);
        const auto pos = GetCursorScreenPos();
        const float h = GetFrameHeight(), width = GetContentRegionAvail().x, indent = Indent(span.Depth);
        const bool open = view.Open.contains(span.Path);
        std::optional<size_t> count;
        if (entry.Leaf()) count = entry.Direct.size();
        else if (open || view.Focus == id) count = Matches(r, {id}).size();
        else {
            const auto &results = r.Resources.get<const SceneChanges>().Results;
            if (auto it = results.find({b.Scene, {id}}); it != results.end() && it->second.Members) count = it->second.Members->size();
        }
        auto detail = count ? std::to_string(*count) : std::string{};
        if (span.Cycle) detail = "Cycle";
        else if (entry.Expression) detail = "Expression   " + detail;
        else if (span.Parent != Null) detail = "Linked   " + detail;
        const bool editing = draft.Editing == span.Row;
        const auto focus = [&](bool rename) {
            draft.RenameRequested = rename;
            action::Post(Browse{.Operation = Browse::Focus, .Target = id, .Row = span.Row});
        };
        SetCursorPosX(GetCursorPosX() + indent + h);
        if (editing) {
            Icon(icons.Collection, GetCursorScreenPos(), GetColorU32(ImGuiCol_Text, .8f));
            SetCursorPosX(GetCursorPosX() + h);
            EditName(id);
        } else {
            if (InvisibleButton("##row", {std::max(1.f, width - indent - 2 * h), h}, ImGuiButtonFlags(ImGuiButtonFlags_EnableNav) | ImGuiButtonFlags_PressedOnClickRelease | ImGuiButtonFlags_PressedOnDoubleClick))
                focus(IsMouseDoubleClicked(ImGuiMouseButton_Left));
            const bool hovered = IsItemHovered();
            if (view.Focus == id || hovered)
                GetWindowDrawList()->AddRectFilled(pos, {pos.x + width, pos.y + h}, hovered ? GetColorU32(ImGuiCol_HeaderHovered, .8f) : GetColorU32(ImGuiCol_Header), 3.f);
            Icon(icons.Collection, {pos.x + indent + h, pos.y}, GetColorU32(ImGuiCol_Text, .8f));
            Label(pos, pos.x + indent + 2 * h, pos.x + width - h, entry.Label, detail, GetColorU32(ImGuiCol_Text, hovered ? 1.f : .65f));
            if (IsItemHovered()) CollectionInfo(entry.Label, span.Parent == Null ? "Double-click or press F2 to rename." : "Linked collection. Editing it changes every use.", entry.Path);
            DragSource(r, id);
            Drop(r, {id});
            if (BeginPopupContextItem()) {
                if (MenuItem("Inspect")) focus(false);
                if (MenuItem("Rename", "F2")) focus(true);
                if (MenuItem("Copy USD path")) SetClipboardText(entry.Path.c_str());
                if (span.Parent != Null && MenuItem("Remove link"))
                    RemoveInclude(r, span.Parent, {.Set = {id}});
                EndPopup();
            }
        }
        SameLine();
        SetCursorScreenPos({pos.x + indent, pos.y});
        PushStyleColor(ImGuiCol_Button, ImVec4{});
        const bool expandable = (!entry.Children.empty() && tree.Search.empty()) || (view.ShowObjects && (!count || *count));
        if (!span.Cycle && expandable && ArrowButton("##open", open ? ImGuiDir_Down : ImGuiDir_Right)) {
            action::Emit(Browse{Browse::OpenBranch, Null, !open, span.Path});
        }
        PopStyleColor();
        SameLine();
        SetCursorScreenPos({pos.x + width - h, pos.y});
        Eye(id, count);
    }

    void Toolbar(bool quickCreate) {
        const float h = GetFrameHeight(), gap = h + GetStyle().ItemSpacing.x;
        const bool multiple = r.view<const Scene>().size() > 1;
        if (b.IncludeOtherScenes && *b.IncludeOtherScenes != (view.All || !multiple)) b.Rebuild = true;
        SetNextItemWidth(-2 * gap);
        const auto hint = !view.ShowObjects ? "Search collections" : !view.ShowCollections ? "Search objects" :
                                                                                             "Search scene";
        auto search = tree.Search;
        if (InputTextWithHint("##search", hint, &search)) action::Emit(action::scene::SetOutlinerSearch{std::move(search)});
        SameLine();
        const auto pos = GetCursorScreenPos();
        const bool filtered = !view.ShowCollections || !view.ShowObjects || !tree.ShowChildren || (multiple && view.All);
        if (filtered) PushStyleColor(ImGuiCol_Button, GetStyleColorVec4(ImGuiCol_HeaderActive));
        const bool toggle = IconButton("##filters", icons.Filter);
        if (filtered) PopStyleColor();
        ui::Describe("Filters", "Choose which rows to show and how to sort them.");
        if (toggle) SetNextWindowPos({pos.x + h, pos.y + h + GetStyle().ItemSpacing.y}, ImGuiCond_Appearing, {1, 0});
        Popup("Filters", toggle, [&] {
            const auto option = [](Browse::Op op, const char *name, bool checked, const char *help, bool enabled = true) {
                BeginDisabled(!enabled);
                if (Checkbox(name, &checked)) action::Emit(Browse{op, Null, checked});
                ui::Describe(name, help);
                EndDisabled();
            };
            option(Browse::Collections, "Collections", view.ShowCollections, "Group objects by collection. Turn off to see the object hierarchy alone.");
            option(Browse::Objects, "Objects", view.ShowObjects, "Show objects in the tree. Turn off to browse collections alone.");
            option(Browse::Children, "Object children", tree.ShowChildren, "Nest objects under their parents. Turn off to list objects side by side.", view.ShowObjects);
            option(Browse::CurrentScene, "Current scene only", !multiple || !view.All, multiple ? "Limit collections to those available in this scene." : "This document has one scene.", multiple && view.ShowCollections);
            Separator();
            option(Browse::Alphabetical, "Sort alphabetically", tree.Alphabetical, "Sort objects by name at each level. Turn off to use scene order.", view.ShowObjects);
        });
        SameLine();
        const bool create = IconButton("##newCollection", icons.NewCollection);
        ui::Describe("New collection", "Create an empty collection and edit its name. Press C to keep the default name. Use M to group selected objects.");
        if (create || quickCreate) {
            action::Emit(TextEdit{{}, {}, TextEdit::New});
            if (create) draft.RenameRequested = true;
        }
    }

    void Rows() {
        using Clear = action::selection::ApplyTreeSelection::ClearKind;
        action::selection::ApplyTreeSelection out;
        // The same object may appear on several paths. Anchor ranges to the precise occurrence.
        const auto object = [&](int row) {
            const auto &s = b.SpanAt(row);
            return s.Objects.empty() ? Null : s.Objects[row - s.Row].Entity;
        };
        const auto position = [&](ImGuiSelectionUserData data) -> std::optional<int> {
            const int row = int(data >> 32);
            if (row < 0 || row >= b.Count || object(row) != Entity(uint32_t(data))) return {};
            return row;
        };
        const auto range = [&](int first, int last, bool selected) {
            state::IndexSet seen;
            for (auto *s = &b.SpanAt(first), *stop = &b.SpanAt(last); s <= stop; ++s) {
                const auto from = size_t(std::max(0, first - s->Row));
                const auto to = std::min(s->Objects.size(), size_t(last - s->Row + 1));
                for (const auto &item : s->Objects.subspan(from, to - from)) {
                    const auto e = SelectionOwner(r, item.Entity).first;
                    if (seen.contains_index(state::Index(e))) continue;
                    seen.emplace(e);
                    out.Add(e, selected);
                }
            }
        };
        const auto resolve = [&](const ImGuiMultiSelectIO &ms) {
            const auto nav = position(ms.NavIdItem);
            for (const auto &request : ms.Requests) {
                if (request.Type == ImGuiSelectionRequestType_SetAll) {
                    if (request.Selected) {
                        range(0, b.Count - 1, true);
                        if (nav) out.NavToActive = SelectionOwner(r, object(*nav)).first;
                    } else out.Clear = nav && r.all_of<BoneIndex>(object(*nav)) ? Clear::BonesOnly : Clear::All;
                } else if (request.Type == ImGuiSelectionRequestType_SetRange) {
                    const auto first = position(request.RangeFirstItem), last = position(request.RangeLastItem);
                    if (!first || !last) continue;
                    const auto [owner, placement] = SelectionOwner(r, object(request.RangeDirection >= 0 ? *last : *first));
                    if (*first == *last && placement != InvalidOffset) {
                        if (GetIO().KeyCtrl || GetIO().KeySuper) action::Emit(action::selection::ToggleSelected{owner, placement});
                        else action::Emit(action::selection::Select{owner, placement});
                        out = {};
                        continue;
                    }
                    if (request.Selected) out.NavToActive = owner;
                    range(std::min(*first, *last), std::max(*first, *last), request.Selected);
                }
            }
        };
        // Focusing the inline name editor must not clear object selection.
        const auto *ms = BeginMultiSelect(draft.Editing ? ImGuiMultiSelectFlags_NoAutoSelect : ImGuiMultiSelectFlags_None);
        resolve(*ms);
        const auto anchor = position(ms->RangeSrcItem);
        auto scroll = std::exchange(draft.ScrollToFocus, false) ? b.FocusRow : std::nullopt;
        if (b.ScrollToObject != Null) {
            const auto it = std::ranges::find(tree.Rows, std::exchange(b.ScrollToObject, Null), &OutlinerRows::Row::Entity);
            if (it != tree.Rows.end()) scroll = int(it - tree.Rows.begin());
        }
        ui::VisibleRows(b.Count, [&](int i) {
            const auto &s = b.SpanAt(i);
            ui::ScopedID pathHigh{int(s.Path >> 32)};
            ui::ScopedID pathLow{int(s.Path)};
            if (s.Objects.empty()) HeaderRow(s);
            else ObjectRow(s, s.Objects[i - s.Row], i);
            if (scroll == i && !IsItemVisible()) SetScrollHereY();
        },
                        GetFrameHeightWithSpacing(), {scroll, draft.Editing, anchor});
        resolve(*EndMultiSelect());
        if (!out.Entities.empty() || out.Clear != Clear::None || out.NavToActive != Null) action::Emit(std::move(out));
        if (revealObject != Null) ShowObject(r, revealObject);
    }

    void Tree(bool rename) {
        const bool reveal = std::exchange(b.Reveal, false) || (rename && view.Focus != Null && !b.FocusRow);
        if (reveal || b.Rebuild || b.TreeRevision != tree.Revision) {
            draft.Editing.reset();
            BuildRows(r, b, tree, reveal);
        }
        if ((reveal || rename) && b.FocusRow) draft.ScrollToFocus = true;
        if (rename && b.FocusRow) {
            draft.Editing = b.FocusRow;
            draft.Name = Definition(r, view.Focus).Label();
        }
        if (BeginChild(tree.Search.empty() ? "Scene tree" : "Matches", {0, 0})) {
            PushStyleVarY(ImGuiStyleVar_ItemSpacing, 2.f);
            const bool root = view.ShowCollections && tree.Search.empty();
            if (root && draft.ScrollToFocus) SetNextItemOpen(true);
            if (!root || TreeNodeEx("Scene Collection", ImGuiTreeNodeFlags_DefaultOpen | ImGuiTreeNodeFlags_SpanAvailWidth | ImGuiTreeNodeFlags_FramePadding | ImGuiTreeNodeFlags_NoTreePushOnOpen)) {
                if (b.Count) Rows();
                else TextDisabled(!tree.Search.empty() ? "No matches" : view.ShowObjects ? "No objects" :
                                                                                           "No collections");
            }
            PopStyleVar();
        }
        EndChild();
    }

    void MembershipInfo(Entity id, Entity active) {
        const auto &entry = b.Entries.at(id);
        const auto &rules = Definition(r, id).Rules;
        const auto *query = entry.Leaf() ? nullptr : &CachedQuery(r, {id});
        const auto [member, origin] = query ? query->Lookup(r, active) : CollectionQuery::Match{entry.Includes(active), active};
        auto help = GetName(r, active) + (member ? " belongs to " : " does not belong to ") + Definition(r, id).Label() + ".";
        if (!query) help += member ? "\nDirect member." : "\nNo matching include.";
        else if (entry.Expression) help += "\nExpression  " + CollectionExpression(r, {id}, rules);
        else if (origin == Null) help += query->Root ? "\nStarts with all objects." : "\nNo matching include.";
        else {
            help += (member ? "\nIncluded by " : "\nExcluded by ") + usd::PrimPathOf(r, origin);
            if (!std::ranges::any_of(rules.Excludes, [&](auto &t) { return CollectionObject(r, t) == origin; }))
                for (auto &target : rules.Includes | std::views::reverse) {
                    if (CollectionObject(r, target) == origin) break;
                    if (target.Set.Owner == Null) continue;
                    Collection one{.Mode = CollectionMode::Relationship, .Includes = {target}};
                    if (ResolveCollection(r, {id}, Null, {}, &one).Rules.contains(origin)) {
                        help += "\nThrough " + CollectionPath(r, target.Set);
                        break;
                    }
                }
        }
        if (auto reason = VisibilityReason(r, active); !reason.empty()) help += "\n" + reason;
        CollectionInfo("Collection membership", std::move(help), usd::PrimPathOf(r, active));
    }

    void Members(Entity id) {
        const auto &members = Matches(r, {id}, true);
        if (std::exchange(b.StatsFor, id) != id) {
            b.Visible = b.Selected = 0;
            const auto *shown = r.try_get<const SceneBuffers>(b.Scene);
            state::IndexSet owners;
            // Matches already restricts paths to this scene.
            for (auto e : members) {
                owners.emplace(state::IsDerived(e) ? SelectionOwner(r, e).first : e);
                b.Visible += !PlacedHidden(r, e) && !(shown && shown->Filtered(r, e));
            }
            b.Owners = owners.size();
            for (auto e : b.SelectedObjects(r)) b.Selected += owners.contains_index(state::Index(e));
        }
        if (members.size() == b.Owners) Text("%zu member%s", b.Owners, b.Owners == 1 ? "" : "s");
        else Text("%zu paths across %zu object%s", members.size(), b.Owners, b.Owners == 1 ? "" : "s");
        if (b.Visible != members.size()) {
            SameLine();
            TextDisabled("%zu hidden", members.size() - b.Visible);
        }
        if (auto total = b.SelectedObjects(r).size()) {
            Text("%zu of %zu selected here", b.Selected, total);
            const auto active = FindActiveEntity(r);
            if (active != Null && r.all_of<ObjectKind>(active)) {
                if (IsItemHovered()) MembershipInfo(id, active);
                if (const auto &entry = b.Entries.at(id); !entry.Simple && !entry.Expression) {
                    const auto [member, origin] = CachedQuery(r, {id}).Lookup(r, active);
                    if (member && origin != Null && origin != active) {
                        if (Button("Exclude here")) action::Emit(Edit{{id}, Edit::Set, false, 0, CollectionRoute(r, active)});
                        ui::Describe("Exclude here", "Also excludes descendants without a stronger rule.");
                        SameLine();
                    }
                }
            }
            if (Button("Add selection")) {
                if (CheckAssignment(r, {id}).empty()) action::Emit(AssignCollection{id});
                else action::Emit(Browse{Browse::Rules, id});
            }
        }
        MemberCommands({id});
        if (!view.ShowObjects || !view.ShowCollections) MemberRows(r, members, false);
    }

    void Inspector(Entity id) {
        const auto &entry = b.Entries.at(id);
        const CollectionKey key{id};
        const auto &users = b.Users[key];
        SetNextItemOpen(true, b.Rules ? ImGuiCond_Always : ImGuiCond_Once);
        const bool expanded = CollapsingHeader((entry.Label + "###Inspector").c_str());
        if (IsItemHovered()) CollectionInfo(entry.Label, "Inspect membership, rules and links.", entry.Path);
        Drop(r, key);
        if (!expanded) return;
        ui::ScopedID inspectorID{id};
        const bool solo = filters.Solo == id;
        BeginDisabled(!solo && Matches(r, key).empty());
        if (Button(solo ? "Exit isolate" : "Isolate")) action::Emit(EyeAction{EyeAction::Isolate, solo ? Null : id});
        EndDisabled();
        ui::Describe("Isolate", solo ? "Restore the previous collection filters." : "Show only matching objects and lights.");
        SameLine();
        if (Button("Rename")) draft.RenameRequested = true;
        SameLine();
        bool remove = false;
        Popup("Collection commands", Button("More..."), [&] {
            if (MenuItem("Duplicate")) action::Emit(Edit{key, Edit::Duplicate});
            if (MenuItem("Copy USD path")) SetClipboardText(entry.Path.c_str());
            if (MenuItem("Capture as list")) action::Emit(Edit{key, Edit::Capture});
            remove = MenuItem("Delete collection...");
        });
        Popup("Delete collection?", remove, [&] {
            Text("Delete %s", Definition(r, id).Label().c_str());
            Uses(r, id);
            if (!users.Count()) {
                if (Selectable("Delete collection")) action::Emit(Edit{key, Edit::Delete});
            } else {
                TextDisabled("Replace all references and bindings with");
                for (auto *other : b.Order)
                    if (other->Id != id && Selectable(other->Path.c_str())) action::Emit(Edit{key, Edit::ReplaceUsers, false, 0, {other->Id}});
                Separator();
                TextUnformatted("Detaching removes bindings and references.");
                TextUnformatted("Sole light links reset to All. Sole collider links reset to None.");
                if (Selectable("Detach users and delete")) action::Emit(Edit{key, Edit::DetachUsers});
            }
            if (Button("Cancel")) CloseCurrentPopup();
        });
        if (BeginTabBar("Collection inspector")) {
            const auto tab = [](const char *label, auto &&draw, bool select = false) {
                if (!BeginTabItem(label, nullptr, select ? ImGuiTabItemFlags_SetSelected : 0)) return;
                draw();
                EndTabItem();
            };
            tab("Members", [&] { Members(id); });
            tab("Rules", [&] { CollectionEditor(r, key); }, std::exchange(b.Rules, false));
            tab(std::format("Used by ({})###Users", users.Count()).c_str(), [&] {
                Uses(r, id, true);
                CollectionBindings(r, id, users);
            });
            EndTabBar();
        }
    }
};
} // namespace

void SceneBrowser(state::Registry &r) {
    const auto scene = FrameScene(r);
    if (!r.all_of<CollectionView>(scene)) return;
    auto &view = View(r);
    auto &b = State(r);
    auto &draft = Draft(r);
    draft.DragTarget = false;
    if (std::exchange(b.LastFocus, view.Focus) != view.Focus) {
        draft.Editing.reset();
        if (view.ShowCollections && view.Focus != Null) b.Reveal = true;
    }
    ui::ScopedID sceneID{scene};
    const auto &filters = r.get<const ViewportFilters>(scene);
    CollectionPanel panel{r, b, view, filters, r.get<const OutlinerRows>(state::Document), draft};
    // Creation sets the new focus when its action runs at frame end.
    const bool rename = std::exchange(draft.RenameRequested, false) || (view.ShowCollections && !draft.Editing && Shortcut(ImGuiKey_F2));
    const bool quickCreate = !draft.Editing && Shortcut(ImGuiKey_C);
    const float h = GetFrameHeight();
    if (BeginChild("Browser", {0, h * view.Rows}, ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
        panel.Toolbar(quickCreate);
        Spacing();
        panel.Tree(rename);
    }
    EndChild();
    InvisibleButton("Divider", {-1, 6});
    if (IsItemHovered() || IsItemActive()) SetMouseCursor(ImGuiMouseCursor_ResizeNS);
    if (IsItemActive() && GetIO().MouseDelta.y != 0) action::Emit(Browse{.Operation = Browse::Resize, .RowDelta = GetIO().MouseDelta.y / h});
    const auto lo = GetItemRectMin(), hi = GetItemRectMax();
    GetWindowDrawList()->AddLine({lo.x, lo.y + 3}, {hi.x, lo.y + 3}, GetColorU32(IsItemHovered() ? ImGuiCol_SeparatorHovered : ImGuiCol_Separator), 2);
    const auto *shown = r.try_get<const SceneBuffers>(scene);
    const auto hidden = shown ? shown->HiddenObjects.size() : 0;
    if (filters.Solo != Null || !filters.Muted.empty() || hidden) {
        if (filters.Solo != Null) {
            if (shown && shown->Isolated) TextWrapped("Isolated %s · collection mutes suspended", CollectionLabel(r, {filters.Solo}).c_str());
            else TextDisabled("Isolation unavailable");
            if (Button("Exit isolate")) action::Emit(EyeAction{EyeAction::Isolate});
        } else if (!filters.Muted.empty()) {
            const auto count = size_t(std::ranges::count_if(filters.Muted, [&](Entity id) { return DefinitionOf(r, {id}) != nullptr; }));
            AlignTextToFramePadding();
            Text("%zu collection%s hidden", count, count == 1 ? "" : "s");
            if (count < filters.Muted.size()) TextDisabled("%zu unavailable", filters.Muted.size() - count);
        }
        if (hidden) {
            AlignTextToFramePadding();
            Text("%zu object%s hidden", hidden, hidden == 1 ? "" : "s");
        }
        if (GetContentRegionAvail().x > 14 * GetFontSize()) SameLine();
        if (Button("Clear filters")) action::Emit(EyeAction{EyeAction::ClearFilters});
    }
    if (view.Focus != Null && b.Entries.contains(view.Focus)) panel.Inspector(view.Focus);
    if (!draft.DragTarget && DraggedItem() != Null) CollectionInfo(draft.DragLabel, "Drop on a collection to add it.");
}
