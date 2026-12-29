#include "FileDialog.h"
#include "SortUnique.h"
#include "action/Dispatch.h"
#include "action/Io.h"
#include "action/Object.h"
#include "action/Physics.h"
#include "action/Scene.h"
#include "action/Selection.h"
#include "action/View.h"
#include "graph/AudioGraphs.h"
#include "graph/NodeEditor.h"
#include "graph/NodeView.h"
#include "physics/PhysicsUi.h"
#include "render/MaterialComponents.h"
#include "render/Textures.h"
#include "scene/Instance.h"
#include "scene/SceneControlsUi.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionComponents.h"
#include "ui/ChoiceCombo.h"
#include "ui/CtrlShortcut.h"
#include "ui/FieldEdit.h"
#include "ui/InterfaceUi.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportIcons.h"

#include <imgui_stdlib.h>
#include <numeric>

namespace graph {
using namespace ImGui;

state::Entity EditorGraph(const state::Registry &r, const NodesPanel &panel) {
    const auto graph = PageGraph(panel.Canvas);
    if (graph == state::Document || r.valid(graph)) return graph;
    if (graph != state::Null) {
        for (const auto &location : panel.Canvas.Locations | std::views::reverse) {
            if (location.Graph == state::Document || r.valid(location.Graph)) return location.Graph;
        }
    }
    return FrameScene(r);
}

void EnterGraph(NodesPanel &panel, state::Entity graph, state::Entity object, std::vector<state::Entity> path) {
    auto &canvas = panel.Canvas;
    auto at = std::ranges::find(canvas.Locations, PageGraph(canvas), &GraphCanvas::Graph);
    if (at != canvas.Locations.end()) canvas.Locations.erase(at);
    canvas.Locations.push_back({PageGraph(canvas), canvas.Offset, canvas.Zoom});
    canvas.Root = graph;
    canvas.Object = object;
    canvas.Path = std::move(path);
    canvas.Inspected = state::Null;
    at = std::ranges::find(canvas.Locations, PageGraph(canvas), &GraphCanvas::Graph);
    canvas.Offset = at == canvas.Locations.end() ? vec2{} : at->Offset;
    canvas.Zoom = at == canvas.Locations.end() ? 1.f : at->Zoom;
    panel.Drag = NodeDrag::None;
    panel.Expanded = UINT32_MAX;
    panel.LinkingAdd.reset();
}

void DrawGraphNavigation(const state::Registry &r, NodesPanel &panel) {
    const auto graph = EditorGraph(r, panel);
    const auto &subgraphs = panel.Canvas.Path;
    const bool holds_items = r.all_of<SubgraphItems>(graph);
    const auto root = subgraphs.empty() ? graph : panel.Canvas.Root;
    if (Button("Document")) EnterGraph(panel, state::Document);
    SameLine();
    const auto audio = AudioGraphOf(r);
    if (Button("Audio")) {
        if (audio == state::Null) action::Emit(action::nodes::AddAudioGraph{});
        panel.EnteringAudio = true;
    }
    ui::Describe("Audio", "Show the document's audio graph, which plays generators and files through effects.");
    if (panel.EnteringAudio && audio != state::Null) {
        panel.EnteringAudio = false;
        EnterGraph(panel, audio);
    }
    // User subgraphs, materials and the audio graph follow the document page.
    if (!r.any_of<MaterialGraph, AudioGraph>(root) && !r.all_of<Subgraph, GraphNodes>(root)) {
        SameLine();
        if (Button(SceneLabel(r, FrameScene(r)).c_str())) EnterGraph(panel, state::Null);
    }
    if (holds_items || !subgraphs.empty() || r.all_of<GraphNodes>(graph) || r.all_of<ArmatureObject>(graph)) {
        const auto owner = holds_items ? GraphRoot(r, graph) : root;
        const auto object = holds_items || r.all_of<Subgraph>(owner) ? state::Null : panel.Canvas.Object;
        const auto button = [&](state::Entity e, std::string label, state::Entity entered, std::vector<state::Entity> path) {
            SameLine();
            ui::ScopedID userID{e};
            if (Button(label.c_str())) EnterGraph(panel, entered, object, std::move(path));
        };
        if (!holds_items || (owner != state::Document && owner != FrameScene(r))) button(owner, r.all_of<AudioGraph>(owner) ? std::string{"Audio graph"} : r.all_of<MaterialGraph>(owner) ? ItemName(r, owner) :
                                                                                                                                                                                            GetName(r, object != state::Null ? object : owner),
                                                                                         owner, {});
        for (size_t i = 0; i < subgraphs.size(); ++i) button(subgraphs[i], SubgraphNodeName(r, subgraphs[i]), owner, {subgraphs.begin(), subgraphs.begin() + i + 1});
        if (holds_items) {
            std::vector<state::Entity> path;
            for (auto e = graph; e != owner && e != state::Null; e = r.get<const SubgraphItems>(e).ParentEntity) path.push_back(e);
            for (const auto e : path | std::views::reverse) button(e, GetName(r, e), e, {});
        }
    }
}

static void ChooseSequence(state::Entity e, bool tiled) {
    FileDialog::ShowOpen(ImageFileExtensions, [e, tiled](const auto &path) { action::Emit(action::object::AddImage{path, e, true, tiled}); });
}
void DrawSequence(const state::Registry &r, state::Entity e, bool interactive, state::Entity owner, uint16_t socket) {
    auto pattern = ImageFile(r, e);
    const bool sequence = IsSequence(pattern);
    if (!sequence && (!pattern.contains(UdimToken) || r.all_of<Udim>(e))) return;
    BeginDisabled(!interactive);
    ui::ScopedID sequenceID{"sequence"};
    if (sequence) {
        if (InputText("Pattern", &pattern, ImGuiInputTextFlags_EnterReturnsTrue) && IsSequence(pattern))
            action::Emit(action::object::AddImage{pattern, e, true, pattern.contains(UdimToken)});
        ui::Describe("Sequence pattern", "Use {frame} or {04frame} for the frame and <UDIM> for a tile. Press Enter to update every use of this image.");
        if (Button("Relink sequence...")) ChooseSequence(e, pattern.contains(UdimToken));
        ui::Describe("Relink sequence", "Choose one numbered frame to replace the entire sequence for all its users.");
    }
    for (const auto &[key, current] : r.Resources.get<const TextureStore>().Inputs)
        if (key.Owner == owner && key.Socket == socket) {
            const auto &file = current->Key.Image.File;
            if (file.empty()) TextDisabled("Outside frame range");
            else {
                TextWrapped("%s", file.c_str());
                if (!current->Binding) TextDisabled("Missing frame or layer");
                else if (file.contains(UdimToken)) {
                    std::string list;
                    for (auto &[number, member] : current->Members)
                        if (member->Get()) list += std::to_string(number) + " ";
                    if (!list.empty()) TextWrapped("Tiles  %s", list.c_str());
                }
            }
        }
    EndDisabled();
}
void DrawUdim(const state::Registry &r, state::Entity entity, bool interactive) {
    const auto *set = r.try_get<const Udim>(entity);
    if (!set) return;
    const auto &store = r.Resources.get<const TextureStore>();
    const bool open = TreeNode("tiles", "Tiles (%zu)", set->Tiles.size());
    ui::Describe("Tiles", "Each whole UV square reads one image. Empty squares use the node's default value.");
    if (!open) return;
    const auto choose = [entity](uint32_t number) {
        FileDialog::ShowOpen(ImageFileExtensions, [entity, number](const auto &path) { action::Emit(action::object::SetUdim{path, entity, number}); });
    };
    BeginDisabled(!interactive);
    if (Button("Relink set...")) choose(0);
    ui::Describe("Relink set", "Choose one numbered tile to replace this set with the matching files in its folder. This affects all users.");
    if (set->Tiles.empty()) TextDisabled("No tiles found");
    for (const auto &[number, e] : set->Tiles) {
        ui::ScopedID tileID{int(number)};
        if (ui::BeginEditPopup(r, "Edit tile", "Change this tile for all users of the set.")) {
            TextWrapped("%s", ImageFile(r, e).c_str());
            if (MenuItem("Replace...")) choose(number);
            EndPopup();
        }
        SameLine();
        const auto it = store.Index.find(e);
        const bool failed = it != store.Index.end() && !store.Textures[it->second].Texture;
        Text("%u  %s%s", number, failed ? "Unavailable  " : "", r.get<const ::Image>(e).Name.c_str());
    }
    EndDisabled();
    TreePop();
}

const char *ItemLabel(const state::Registry &r, state::Entity entity) {
    if (entity == state::Document) return "Document";
    if (r.all_of<Material>(entity)) return "Material";
    if (r.all_of<Udim>(entity)) return "Tiled image";
    if (r.all_of<::Image>(entity)) return "Image";
    if (r.all_of<Subgraph>(entity)) return "Subgraph";
    if (r.all_of<Scene>(entity)) return "Scene";
    if (r.all_of<Instance>(entity)) return "Instance";
    if (r.all_of<PhysicsMaterial>(entity)) return "Physics material";
    if (r.all_of<CollisionFilter>(entity)) return "Collision filter";
    if (r.all_of<CollisionSystem>(entity)) return "Collision system";
    if (r.all_of<JointDescription>(entity)) return "Joint description";
    if (r.all_of<BoneIndex>(entity)) return "Bone";
    if (const auto *object = r.try_get<const ObjectKind>(entity)) {
        constexpr const char *names[]{"Empty", "Mesh", "Armature", "Camera", "Light"};
        return names[uint8_t(object->Value)];
    }
    return "Object";
}

namespace {
state::Entity ItemGraph(const state::Registry &r, state::Entity target) {
    if (const auto *subgraph = r.try_get<const SubgraphItems>(target)) return subgraph->ParentEntity;
    auto graph = state::Document;
    if (r.all_of<BoneIndex>(target)) {
        graph = FindArmatureObject(r, target);
    } else if (r.all_of<ObjectKind>(target)) {
        graph = FrameScene(r);
        if (!InScene(r, target, graph)) {
            for (const auto scene : SortedEntities(r.view<const Scene>()))
                if (InScene(r, target, scene)) {
                    graph = scene;
                    break;
                }
        }
    }
    for (;;) {
        const auto representative = GraphRepresentative(r, graph, target);
        if (representative == target || !r.all_of<SubgraphItems>(representative)) break;
        graph = representative;
    }
    return graph;
}
} // namespace

void Reveal(const state::Registry &r, NodesPanel &panel, state::Entity target) {
    if (r.all_of<GeometryGraph>(target)) return EnterGraph(panel, target);
    const bool bone = r.all_of<BoneIndex>(target);
    if (const auto graph = ItemGraph(r, target); EditorGraph(r, panel) != graph) EnterGraph(panel, graph, bone ? FindArmatureObject(r, target) : state::Null);
    if (bone) action::Emit(action::selection::SelectBone{target});
    else action::Emit(action::selection::Select{target});
}

void FollowActiveNode(const state::Registry &r, NodesPanel &panel) {
    const auto active = FindActiveNode(r);
    // Preserve the restored workspace page on the first frame.
    const auto followed = std::exchange(panel.Followed, active);
    if (!followed || active == *followed || active == state::Null) return;
    const auto shown = EditorGraph(r, panel);
    if (!panel.Canvas.Path.empty() || r.all_of<GeometryGraph>(shown)) {
        const auto mesh = GetMeshEntity(r, active);
        if (mesh == (panel.Canvas.Path.empty() ? shown : panel.Canvas.Root)) {
            panel.Canvas.Object = active;
            return;
        }
        if (r.all_of<GeometryGraph>(mesh)) return EnterGraph(panel, mesh, active);
    }
    if (shown == active || ShowsItem(r, shown, active)) return;
    EnterGraph(panel, ItemGraph(r, active));
}

// Edit instance port overrides on placed entities and underlying fields on the subgraph itself.
void DrawPromotedField(const state::Registry &r, const SubgraphPort &port, state::Entity entity, bool interactive, state::Entity instance) {
    ui::PropertyRow row{instance == state::Null ? "##value" : port.Name.c_str(), ui::PropertyRow::Standard, "Ports reset"};
    if (!row) return;
    const char *label = row.Label;
    const auto &field = std::get<PromotedField>(port.Binding);
    auto update = action::ReadUpdate(r, entity, field.Component, field.Offset);
    if (!update) return TextDisabled("%s (missing field)", port.Name.c_str());
    const auto &range = action::UpdatedField(field.Component, field.Offset).Field;
    std::visit([&]<typename A>(A &value) {
        if constexpr (action::IsUpdate<A>) {
            const auto gesture = [&](bool changed) {
                if (instance == state::Null) return ui::Gesture(changed, [&] { return value; });
                ui::Gesture(changed, [&] {
                    action::nodes::SetPortValue set{instance, port.Id, {}};
                    static_assert(sizeof(value.Value) <= sizeof(set.Words));
                    std::memcpy(set.Words.data(), &value.Value, sizeof(value.Value));
                    return set;
                });
            };
            if constexpr (std::unsigned_integral<decltype(value.Value)>) {
                if (!range.Labels.empty()) return gesture(ui::DrawChoice(label, value.Value, range.Values, range.Labels) && interactive);
            }
            if constexpr (ui::DrawableField<decltype(value.Value)>) gesture(ui::DrawField(label, value.Value, range.Spec) && interactive);
        }
    },
               *update);
}
namespace {
void DrawSubgraphOfItems(state::Registry &r, state::Entity subgraph, bool interactive) {
    if (Button("Expand") && interactive) action::Emit(action::nodes::Expand{subgraph});
    ui::Describe("Expand", "Replace this subgraph with its items.");
    SameLine();
    if (Button("Expand all levels") && interactive) action::Emit(action::nodes::Expand{subgraph, true});
    ui::Describe("Expand all levels", "Also replace each instance among the items with copies of its subgraph's items, at every depth.");
    if (IsSceneSubgraph(r, subgraph)) {
        SameLine();
        if (Button("Instance") && interactive) action::Emit(action::object::Instantiate{subgraph});
        ui::Describe("Instance", "Add an object that shows a copy of this subgraph at its own transform.");
    }
    DrawSubgraphInterface(r, {&r, subgraph}, interactive);
}
} // namespace

UseCounts CountSubgraphUses(const state::Registry &r) {
    UseCounts uses;
    std::vector<state::Entity> users;
    for (const auto [_, node] : r.view<const SubgraphNode>().each()) {
        if (const auto *builtin = std::get_if<BuiltinSubgraphId>(&node.SubgraphId)) ++uses.ByBuiltinSubgraph[size_t(*builtin)];
        else if (const auto subgraph = UserSubgraph(node.SubgraphId); subgraph != state::Null) users.push_back(subgraph);
    }
    for (const auto e : r.view<const Instance>()) users.append_range(UsedSubgraphs(r, e));
    uses.Used = users;
    std::erase(uses.Used, state::Null);
    SortUnique(uses.Used);
    std::ranges::sort(users);
    for (const auto subgraph : users) {
        if (uses.User.empty() || uses.User.back().first != subgraph) uses.User.emplace_back(subgraph, 0u);
        ++uses.User.back().second;
    }
    return uses;
}
bool SubgraphUsed(const UseCounts &uses, state::Entity subgraph) { return std::ranges::binary_search(uses.Used, subgraph); }
uint32_t UseCount(const UseCounts &uses, SubgraphId id) {
    if (const auto *builtin = std::get_if<BuiltinSubgraphId>(&id)) return uses.ByBuiltinSubgraph[size_t(*builtin)];
    const auto subgraph = std::get<state::Entity>(id);
    const auto at = std::ranges::lower_bound(uses.User, subgraph, {}, &std::pair<state::Entity, uint32_t>::first);
    return at != uses.User.end() && at->first == subgraph ? at->second : 0u;
}

namespace {
void DrawUsers(const state::Registry &r, NodesPanel &panel, state::Entity item) {
    if (panel.UsersOf != item || panel.UsersRevision != r.Resources.get<const GraphChanges>().Revision) {
        panel.UsersOf = item;
        panel.UsersRevision = r.Resources.get<const GraphChanges>().Revision;
        panel.Users = ReferencesTo(r, item);
    }
    SeparatorText("Used by");
    if (panel.Users.empty()) TextDisabled("Nothing");
    for (uint32_t i = 0; i < panel.Users.size(); ++i) {
        ui::ScopedID itemID{int(i)};
        if (Button(ItemName(r, panel.Users[i].Owner).c_str())) Reveal(r, panel, panel.Users[i].Owner);
        SameLine();
        TextUnformatted(ReferenceLabel(r, panel.Users[i]).c_str());
    }
}

} // namespace

// Display the subgraph item's field when the instance lacks a corresponding placed entity.
// Edits always set the instance override.
void DrawInstance(state::Registry &r, NodesPanel &panel, state::Entity instance) {
    const auto &held = r.get<const Instance>(instance);
    const auto subgraph = held.Primary().Subgraph;
    if (ui::PropertyMatches("Reveal subgraph make unique expand all levels")) {
        TextWrapped("Instance of %s", GetName(r, subgraph).c_str());
        for (const auto &set : held.Sets | std::views::drop(1)) {
            ui::ScopedID setID{set.Name.c_str()};
            if (Button("Reveal")) Reveal(r, panel, set.Selected().Subgraph);
            SameLine();
            Text("%s / %s", set.Name.c_str(), set.Selection.c_str());
        }
        if (Button("Reveal subgraph")) Reveal(r, panel, subgraph);
        SameLine();
        if (Button("Make unique")) action::Emit(action::nodes::MakeUnique{instance});
        ui::Describe("Make unique", "Make objects of this instance's own from what it places, as the items of a new subgraph, which edits then change alone.");
        if (Button("Expand")) action::Emit(action::nodes::Expand{instance});
        ui::Describe("Expand", "Replace this instance with copies of its subgraph's items.");
        SameLine();
        if (Button("Expand all levels")) action::Emit(action::nodes::Expand{instance, true});
        ui::Describe("Expand all levels", "Also replace each instance among the copies, at every depth.");
    }
    for (const auto &port : r.get<const SubgraphInterface>(subgraph).Ports) {
        if (!ui::PropertyMatches(port.Name) && !ui::PropertyMatches("Ports reset")) continue;
        ui::ScopedID portID{int(port.Id)};
        DrawPromotedField(r, port, PlacedFor(r, instance, std::get<PromotedField>(port.Binding).Entity), true, instance);
        if (PortValueOf(held, port.Id)) {
            if (Button("Reset")) action::Emit(action::nodes::ClearPortValue{instance, port.Id});
            ui::Describe("Reset", "Read the subgraph's value in place of this instance's own.");
        }
    }
}

namespace {
void DrawNodeProperties(state::Registry &r, NodesPanel &panel, state::Entity entity) {
    if (entity == state::Document) {
        RenderDocumentControls(r);
    } else if (r.all_of<Material>(entity)) {
        if (r.all_of<MaterialGraph>(entity)) {
            if (Button("Open graph")) EnterGraph(panel, entity);
            ui::Describe("Open graph", "Show the material's node graph in the node editor.");
        } else {
            if (Button("Add node graph")) {
                action::Emit(action::nodes::AddMaterialGraph{entity});
                EnterGraph(panel, entity);
            }
            ui::Describe("Add node graph", "Compute the material's inputs with a node graph. Link a socket to override its value below.");
        }
        SameLine();
        if (Button("Export MaterialX")) {
            FileDialog::ShowSave("mtlx", r.get<const Material>(entity).Name + ".mtlx", [entity](const std::filesystem::path &path) { action::Emit(action::io::SaveMaterialX{entity, path}); });
        }
        ui::Describe("Export MaterialX", "Write the material, its textures and its node graph as a MaterialX document.");
        DrawMaterialPreview(r, entity, {});
        DrawSurfaceInputs(r, panel, entity);
        DrawUsers(r, panel, entity);
    } else if (r.all_of<Udim>(entity)) {
        TextWrapped("%s", ImageFile(r, entity).c_str());
        DrawUdim(r, entity, true);
    } else if (const auto *image = r.try_get<const ::Image>(entity)) {
        if (const auto *path = std::get_if<std::string>(&image->Source)) TextWrapped("Source: %s", path->c_str());
        else TextUnformatted("Embedded image");
        DrawSequence(r, entity, true, state::Null, 0);
        if (image->MimeType != MimeType::None) Text("Format: %s", std::string{MimeTypeString(image->MimeType)}.c_str());
        DrawUsers(r, panel, entity);
    } else if (r.all_of<SubgraphItems>(entity)) {
        DrawSubgraphOfItems(r, entity, true);
        if (IsSceneSubgraph(r, entity)) DrawUsers(r, panel, entity);
    } else if (r.all_of<Subgraph>(entity)) {
        TextWrapped("%s", UsesText(UseCount(UsesOf(r, panel), entity)).c_str());
        if (Button("Open")) EnterGraph(panel, entity);
        ui::Describe("Open", "Show the subgraph in the node editor.");
        SameLine();
        BeginDisabled(SubgraphUsed(UsesOf(r, panel), entity));
        if (Button("Delete")) action::Emit(action::nodes::DeleteSubgraph{entity});
        EndDisabled();
        ui::Describe("Delete", "Delete this subgraph and its nodes.");
        DrawSubgraphInterface(r, {&r, entity}, true);
    } else if (physics_ui::RenderResourceProperties(r, entity)) {
        DrawUsers(r, panel, entity);
    } else if (r.all_of<Scene>(entity)) {
        if (Button("Choose environment image")) {
            FileDialog::ShowOpen(ImageFileExtensions, [entity](const std::filesystem::path &path) { action::Emit(action::scene::SetEnvironmentImage{entity, path}); });
        }
        ui::Describe("Choose environment image", "Light the scene with an equirectangular image.");
        if (const auto *light = r.try_get<const ImageLight>(entity)) {
            if (const auto *image = std::get_if<LightTexture>(&light->Source)) {
                TextWrapped("Environment image: %s", ItemName(r, image->ImageEntity).c_str());
                DrawLightColorSpace(entity, image->ColorSpace);
            }
            ui::Edit{r, entity}.DrawEach<&ImageLight::Intensity, &ImageLight::Tint>();
        }
    } else {
        RenderEntityControls(r, entity, panel);
    }
}
} // namespace

namespace {
void DrawActivePlacement(const state::Registry &r, NodesPanel &nodes) {
    for (const auto [object, selection] : r.view<const PlacementSelection>().each()) {
        const auto *placements = PlacementsOf(r, object);
        if (selection.Active == InvalidOffset || !placements || selection.Active >= placements->Transforms.size()) continue;
        SeparatorText(std::format("{} placement {}", GetName(r, object), selection.Active).c_str());
        const bool subgraph = placements->Subgraph != state::Null;
        TextUnformatted(std::format("{}: {}", subgraph ? "Subgraph" : "Geometry", GetName(r, subgraph ? placements->Subgraph : placements->MeshEntity)).c_str());
        const auto &transform = placements->Transforms[selection.Active];
        const auto r_euler = Degrees(EulerAngles(transform.R));
        TextUnformatted(std::format("Location {:.3f} {:.3f} {:.3f}", transform.P.x, transform.P.y, transform.P.z).c_str());
        TextUnformatted(std::format("Rotation {:.1f} {:.1f} {:.1f}", r_euler.x, r_euler.y, r_euler.z).c_str());
        TextUnformatted(std::format("Scale {:.3f} {:.3f} {:.3f}", transform.S.x, transform.S.y, transform.S.z).c_str());
        if (Button("Select object")) action::Emit(action::selection::Select{object});
        if (subgraph) {
            SameLine();
            if (Button("Open subgraph")) EnterGraph(nodes, placements->Subgraph);
        }
        return;
    }
}

void DrawObjectProperties(state::Registry &r, NodesPanel &nodes, state::Entity e) {
    auto search = nodes.PropertySearch;
    const float h = GetFrameHeight();
    const bool pinned = r.get<const WorkspaceFocus>(state::Document).PinnedObject != state::Null;
    if (CtrlShortcut(ImGuiMod_Ctrl | ImGuiKey_F)) SetKeyboardFocusHere();
    SetNextItemWidth(-h - GetStyle().ItemSpacing.x);
    InputTextWithHint("##PropertySearch", "Search properties", &search, ImGuiInputTextFlags_EscapeClearsAll);
    if (IsWindowFocused(ImGuiFocusedFlags_ChildWindows) && !IsAnyItemActive() && IsKeyPressed(ImGuiKey_Escape)) search.clear();
    if (search != nodes.PropertySearch) action::Post(action::view::SetPropertySearch{search});
    SameLine();
    const auto pos = GetCursorScreenPos();
    if (!pinned) PushStyleColor(ImGuiCol_Button, ImVec4{});
    if (Button("##Pin", {h, h})) action::Emit(action::view::PinObject{pinned ? state::Null : e});
    if (!pinned) PopStyleColor();
    r.Resources.get<const ViewportIcons>().Outliner.Pin.DrawIcon({pos.x + .5f * h, pos.y + .5f * h}, h * ui::IconScale, GetColorU32(ImGuiCol_Text, pinned ? 1.f : .65f));
    ui::Describe("Pin object", pinned ? "Follow the active selection again." : "Keep editing this object when selection changes. Changes apply only to this object.");
    PushID(int(state::Integral(e)));
    ObjectIdentity(r, e, ItemName(r, e));
    PopID();
    ui::PropertySheet sheet{search};
    RenderEntityControls(r, e, nodes);
}
} // namespace

void DrawPropertiesPanel(state::Registry &r, NodesPanel &nodes, Panel &panel, bool interactive) {
    // Release unused image references after the last frame completes.
    if (auto &shown = nodes.NodeImage; !shown.Hold.empty() && shown.Frame + 1 < GetFrameCount()) HoldShownImage(r, shown, {});
    const auto pin = r.get<const WorkspaceFocus>(state::Document).PinnedObject;
    const bool pinned = pin != state::Null && r.valid(pin) && r.all_of<ObjectKind>(pin);
    if (!panel.Visible) return;
    if (Begin(panel.Name, &panel.Visible)) {
        const auto geometry = pinned ? state::Null : DrawNodeParameters(r, nodes, interactive);
        if (const auto active = pinned ? pin : FindActiveNode(r); active != state::Null && (geometry == state::Null || GetMeshEntity(r, active) == geometry)) {
            if (r.all_of<ObjectKind>(active) && !r.all_of<SubElementOf>(active) && !state::IsDerived(active)) {
                DrawObjectProperties(r, nodes, active);
            } else {
                auto name = r.all_of<Scene>(active) ? SceneLabel(r, active) : ItemName(r, active);
                SeparatorText(name.c_str());
                ui::ScopedID nodeID{"Node"};
                if (active != state::Document && !r.all_of<SubElementOf>(active)) ui::Gesture(InputText("Name", &name), [&] { return action::nodes::RenameItem{active, name}; });
                DrawNodeProperties(r, nodes, active);
            }
        } else if (active == state::Null) {
            DrawActivePlacement(r, nodes);
        }
    }
    End();
}
NodeView ProjectItemGraph(const state::Registry &r, state::Entity graph) {
    NodeView view{.Graph = graph, .InputFirst = {0}, .SocketFirst = {0}};
    const auto items = GraphItems(r, graph);
    const auto &drawers = DrawersOf(r);
    const auto count = uint32_t(items.size());
    const auto is_subgraph = [&](state::Entity item) { return item != state::Document && r.all_of<SubgraphItems>(item); };
    std::vector<std::pair<state::Entity, uint32_t>> leaves;
    for (uint32_t n = 0; n < count; ++n) {
        if (!is_subgraph(items[n])) leaves.emplace_back(items[n], n);
    }
    for (const auto [subgraph, folded] : r.view<const SubgraphItems>().each()) {
        auto child = subgraph;
        while (child != state::Null && r.get<const SubgraphItems>(child).ParentEntity != graph) {
            const auto parent = r.get<const SubgraphItems>(child).ParentEntity;
            child = r.all_of<SubgraphItems>(parent) ? parent : state::Null;
        }
        const auto at = std::ranges::lower_bound(items, child);
        if (child == state::Null || at == items.end() || *at != child) continue;
        for (const auto item : folded.Items) {
            if (!is_subgraph(item)) leaves.emplace_back(item, uint32_t(at - items.begin()));
        }
    }
    std::ranges::sort(leaves);
    const auto node_of = [&](state::Entity item) {
        const auto at = std::ranges::lower_bound(leaves, item, {}, &decltype(leaves)::value_type::first);
        return at != leaves.end() && at->first == item ? at->second : NoNode;
    };
    // Show all leaf references and only references crossing between visible nodes for subgraphs.
    struct Input {
        SceneReference Reference;
        state::Entity Value;
        uint32_t From;
    };
    std::vector<std::vector<Input>> inputs(count);
    std::vector<std::vector<state::Entity>> outputs(count);
    std::vector<ItemReference> shown;
    for (const auto [leaf, node] : leaves) {
        ShownReferences(r, leaf, drawers, shown);
        for (const auto &[kind, index, value] : shown) {
            const SceneReference reference{leaf, kind, index};
            const auto source = value == state::Null ? NoNode : node_of(value);
            const auto from = source == node ? NoNode : source;
            if (items[node] != leaf && from == NoNode) continue;
            if (from != NoNode && items[from] != value && !std::ranges::contains(outputs[from], value)) outputs[from].push_back(value);
            inputs[node].push_back({reference, value, from});
        }
    }
    const auto socket = [&](std::string label, SocketDirection direction, PortBinding binding) {
        view.Labels.push_back(std::move(label));
        view.Sockets.push_back({TypeBit(DataType::Reference), direction});
        view.ShownTypes.push_back(TypeBit(DataType::Reference));
        view.Bindings.push_back(std::move(binding));
    };
    const auto uses = graph == state::Document ? CountSubgraphUses(r) : UseCounts{};
    for (uint32_t n = 0; n < count; ++n) {
        const auto *stored = items[n] != state::Document ? r.try_get<const ItemNode>(items[n]) : nullptr;
        auto title = stored ? stored->Title : ItemName(r, items[n]);
        if (items[n] != state::Document && r.all_of<Subgraph, GraphNodes>(items[n])) {
            const auto count = UseCount(uses, items[n]);
            title += count == 1u ? " (1 use)" : std::format(" ({} uses)", count);
        }
        view.Nodes.push_back({.Item = items[n], .Title = std::move(title)});
        for (const auto &input : inputs[n]) {
            auto label = ReferenceLabel(r, input.Reference);
            if (input.Reference.Owner != items[n]) label = ItemName(r, input.Reference.Owner) + ": " + label;
            // Use item names for off-page references.
            if (input.From == NoNode && input.Value != state::Null) label += ": " + ItemName(r, input.Value);
            socket(std::move(label), SocketDirection::In, input.Reference);
            if (input.From == NoNode) view.Wires.push_back({});
            else view.Wires.push_back({input.From, uint16_t(inputs[input.From].size() + (std::ranges::find(outputs[input.From], input.Value) - outputs[input.From].begin()))});
        }
        view.InputFirst.push_back(view.InputFirst.back() + uint32_t(inputs[n].size()));
        // Leave the leaf's single item output unlabeled.
        if (!is_subgraph(items[n])) socket({}, SocketDirection::Out, items[n]);
        for (const auto item : outputs[n]) socket(ItemName(r, item), SocketDirection::Out, item);
        view.SocketFirst.push_back(uint32_t(view.Sockets.size()));
    }
    view.ByItem.resize(count);
    std::ranges::iota(view.ByItem, 0u);
    return view;
}

void DrawSceneAddMenu(const state::Registry &r, state::Entity graph) {
    const auto root = GraphRoot(r, graph);
    const auto container = r.all_of<SubgraphItems>(graph) ? graph : state::Null;
    if (graph != state::Document && !r.all_of<Scene>(root)) return;
    if (root == state::Document) {
        if (MenuItem("Scene")) action::Emit(action::scene::Add{"Scene"});
        if (MenuItem("Material")) action::Emit(action::object::AddMaterial{});
        if (MenuItem("Image")) FileDialog::ShowOpen(ImageFileExtensions, [](const std::filesystem::path &path) { action::Emit(action::object::AddImage{path}); });
        if (MenuItem("Image sequence...")) ChooseSequence(state::Null, false);
        if (MenuItem("Tiled image sequence...")) ChooseSequence(state::Null, true);
        if (MenuItem("Tiled image...")) FileDialog::ShowOpen(ImageFileExtensions, [](const auto &path) { action::Emit(action::object::SetUdim{path}); });
        if (MenuItem("Physics material")) action::Emit(action::physics::AddPhysicsMaterial{});
        if (MenuItem("Collision system")) action::Emit(action::physics::AddCollisionSystem{});
        if (MenuItem("Collision filter")) action::Emit(action::physics::AddCollisionFilter{});
        if (MenuItem("Joint description")) action::Emit(action::physics::AddJointDescription{});
    } else {
        const auto mesh_info = [&] { return std::make_unique<MeshObjectCreateInfo>(MeshObjectCreateInfo{.Scene = root, .BeginTranslate = false, .Graph = container}); };
        for (const auto &[label, primitive] : primitive::Presets) {
            if (MenuItem(label)) action::Emit(action::object::AddMeshPrimitive{primitive, mesh_info()});
        }
        if (MenuItem("Volume Box")) action::Emit(action::object::AddVolumeBox{mesh_info()});
        Separator();
        const auto info = [&] { return std::make_unique<ObjectCreateInfo>(ObjectCreateInfo{.Scene = root, .BeginTranslate = false, .Graph = container}); };
        if (BeginMenu("Subgraphs")) {
            for (const auto subgraph : SortedEntities(r.view<const SubgraphItems>())) {
                if (!IsSceneSubgraph(r, subgraph)) continue;
                ui::ScopedID graphID{subgraph};
                if (MenuItem(GetName(r, subgraph).c_str())) action::Emit(action::object::Instantiate{subgraph});
            }
            EndMenu();
        }
        if (MenuItem("Empty")) action::Emit(action::object::AddEmpty{info()});
        if (MenuItem("Sound")) action::Emit(action::object::AddEmpty{.Info = info(), .Sound = true});
        if (MenuItem("Armature")) action::Emit(action::object::AddArmature{info()});
        if (MenuItem("Camera")) action::Emit(action::object::AddCamera{info()});
        if (BeginMenu("Light")) {
            DrawLightMenu(info());
            EndMenu();
        }
    }
}

bool EnterNode(const state::Registry &r, NodesPanel &panel, state::Entity item) {
    if (item == state::Document) return false;
    if (r.all_of<SubgraphNode, GraphNode>(item)) {
        auto path = panel.Canvas.Path;
        path.push_back(item);
        EnterGraph(panel, panel.Canvas.Path.empty() ? GraphOf(r, item) : panel.Canvas.Root, panel.Canvas.Object, std::move(path));
    } else if (const auto *instance = r.try_get<const Instance>(item)) {
        EnterGraph(panel, instance->Primary().Subgraph, state::Null);
    } else if (r.all_of<GraphNodes>(item) || r.any_of<Scene, ArmatureObject, SubgraphItems>(item)) {
        EnterGraph(panel, item, state::Null);
    } else if (const auto mesh = GetMeshEntity(r, item); r.all_of<GeometryGraph>(mesh)) {
        EnterGraph(panel, mesh, item);
    } else return false;
    return true;
}

void DrawSceneNodeMenu(const state::Registry &r, NodesPanel &panel, state::Entity entity) {
    const auto graph = EditorGraph(r, panel);
    auto selection = GraphItems(r, graph);
    std::erase_if(selection, [&](auto e) { return !r.any_of<Selected, BoneSelection>(e); });
    if (entity != state::Document && r.all_of<SubgraphItems>(entity)) {
        if (MenuItem("Enter")) EnterGraph(panel, entity);
        const bool can_move = !selection.empty() && !std::ranges::contains(selection, entity);
        if (MenuItem("Move selected into subgraph", nullptr, false, can_move)) action::Emit(action::nodes::MoveItems{graph, entity, selection});
        if (MenuItem("Expand")) action::Emit(action::nodes::Expand{entity});
        if (MenuItem("Expand all levels")) action::Emit(action::nodes::Expand{entity, true});
        if (MenuItem("Instance", nullptr, false, IsSceneSubgraph(r, entity))) action::Emit(action::object::Instantiate{entity});
    }
    if (const auto *instance = entity != state::Document ? r.try_get<const Instance>(entity) : nullptr) {
        if (MenuItem("Enter")) EnterGraph(panel, instance->Primary().Subgraph);
        for (const auto &set : instance->Sets | std::views::drop(1))
            if (MenuItem(("Enter " + set.Name).c_str())) EnterGraph(panel, set.Selected().Subgraph);
        if (MenuItem("Make unique")) action::Emit(action::nodes::MakeUnique{entity});
        if (MenuItem("Expand")) action::Emit(action::nodes::Expand{entity});
        if (MenuItem("Expand all levels")) action::Emit(action::nodes::Expand{entity, true});
    }

    if (!selection.empty()) {
        if (MenuItem("Collapse into subgraph")) action::Emit(action::nodes::Collapse{graph, selection});
        if (const auto *subgraph = r.try_get<const SubgraphItems>(graph)) {
            if (MenuItem("Move selected to parent")) action::Emit(action::nodes::MoveItems{graph, subgraph->ParentEntity, selection});
        }
    }
}

void DrawReferenceCombo(const state::Registry &r, SceneReference reference, const char *label, state::Entity current) {
    const auto choices = [&] {
        auto items = ReferenceCandidates(r, reference);
        items.insert(items.begin(), state::Null);
        return items;
    };
    const auto name = [&](state::Entity e) {
        if (!r.valid(e)) return std::string{"None"};
        auto text = ItemName(r, e);
        return text.empty() ? std::format("<{:x}>", state::Integral(e)) : text;
    };
    ui::ChoiceCombo(label, current, choices, name, [&](state::Entity e) { action::Emit(action::nodes::AssignReference{reference, e}); });
}

void DrawReferenceMenu(const state::Registry &r, NodesPanel &panel, SceneReference reference) {
    const auto value = ReferenceValue(r, reference);
    if (BeginMenu("Assign")) {
        ui::ClippedRows(ReferenceCandidates(r, reference), [&](state::Entity item, int) {
            if (MenuItem(ItemName(r, item).c_str())) action::Emit(action::nodes::AssignReference{reference, item});
        });
        EndMenu();
    }
    const bool geometry = reference.Kind == ReferenceKind::Geometry;
    if (MenuItem(geometry ? "Make unique" : "Clear", nullptr, false, geometry ? GeometryUsers(r, reference.Owner).size() > 1 : value != state::Null)) action::Emit(action::nodes::AssignReference{reference, state::Null});
    if (value != state::Null && MenuItem(("Go to " + ItemName(r, value)).c_str())) Reveal(r, panel, value);
}
} // namespace graph
