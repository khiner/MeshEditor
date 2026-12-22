#include "GraphFixture.h"
#include "audio/AudioOutputConfig.h"
#include "gpu/MaterialPattern.h"
#include "render/MaterialComponents.h"
#include "viewport/FrameState.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/ViewportScene.h"

#include <imgui_internal.h>
#include <random>

using boost::ut::expect;

namespace {
struct HistoryFixture : GraphFixture {
    // Exclude the first viewport panel during rendering because the fixture controls its image size.
    state::Entity AddViewport() {
        const auto before = R.view<const ViewportScene>() | std::ranges::to<std::vector>();
        Do(action::view::AddViewport{});
        const auto viewport = *std::ranges::find_if(R.view<const ViewportScene>(), [&](state::Entity e) { return !std::ranges::contains(before, e); });
        const bool sized = ::Render && viewport == FirstViewport(R);
        [&]<typename... Cs>(TypeList<Cs...>) { (expect((std::same_as<Cs, ViewportPanel> && sized) || R.get<const Cs>(viewport) == ViewDefault<Cs>()), ...); }(ViewValues{});
        return viewport;
    }
    void MoveCamera(state::Entity viewport, vec3 target) {
        Do(action::view::SetViewCameraTarget{viewport, target});
        expect(Camera(viewport) != ViewCameraState{});
    }
    ViewCameraState Camera(state::Entity viewport) const { return R.get<const ViewCameraState>(viewport); }
};

enum class WalkStep {
    AddPrimitive,
    AddEmpty,
    AddLight,
    AddViewport,
    RemoveViewport,
    ChangeView,
    SelectObject,
    ExtendActive,
    ParentToActive,
    MoveActive,
    Delete,
    Duplicate,
    LookThroughCamera,
    SetVisible,
    Instantiate,
    MakeInstanceUnique,
    LoadRig,
    SetFrame,
    AddMaterial,
    ReadTexcoords,
    AssignReference,
    DeleteItems,
    CollapseItems,
    ExpandItems,
    ExposePort,
    InstancePortValue,
    AddNode,
    Link,
    Unlink,
    InsertNode,
    DeleteNodes,
    DuplicateNodes,
    CollapseNodes,
    ExpandNodes,
    MakeUnique,
    ExposeSocket,
    NumericValue,
    SetDisplay,
    SetBypass,
    EditParameter,
    SetOpInput,
    ChangeOp,
    MaterialPage,
    MoveNodes,
    FreezeGraph,
    EnterPage,
    StageParameter,
    ExtrudeDrag,
    LinkOutput,
    AddCapture,
    InsetDrag,
    PokeDrag,
    BevelDrag,
    SolidifyDrag,
    WireframeDrag,
    ViewportOperator,
    EditSelection,
    MakeLinks,
    AddSearch,
    LinkingAdd,
    Count,
};
constexpr std::array<std::string_view, size_t(WalkStep::Count)> WalkStepNames{
    "add primitive", "add empty", "add light", "add viewport", "remove viewport", "change view", "select object", "extend active", "parent to active", "move active", "delete", "duplicate", "look through camera", "set visible", "instantiate", "make instance unique", "load rig", "set frame",
    "add material", "read texcoords", "assign reference", "delete items", "collapse items", "expand items", "expose port", "instance port value",
    "add node", "link", "unlink", "insert node", "delete nodes", "duplicate nodes", "collapse nodes", "expand nodes", "make unique", "expose socket", "port value", "set display", "set bypass", "edit parameter", "set op input", "change op", "material page", "move nodes", "freeze graph", "enter page",
    "stage parameter", "extrude drag", "link output", "add capture", "inset drag", "poke drag", "bevel drag", "solidify drag", "wireframe drag", "viewport operator", "edit selection", "make links", "add search", "linking add"
};

constexpr std::array WalkRules{"index reuse", "fresh identity", "kind change", "name collision", "loop in parents", "viewport removal", "look through", "rejected", "cancelled", "nested port value"};

// List available MaterialX geometry ops by name.
const std::vector<std::string_view> &GeometryOps() {
    static const auto nodes = [] {
        std::vector<std::string_view> found;
        for (const auto &[node, declarations] : mx::Libraries().DeclarationsByNode) {
            const auto *definition = graph::DefinitionOf(node);
            if (definition && definition->Domains && definition->Sockets.size() > definition->Inputs) found.push_back(node);
        }
        return found;
    }();
    return nodes;
}

// Include texcoord and ops whose inputs default to texture coordinates.
const std::vector<std::string_view> &TexcoordOps() {
    static const auto nodes = [] {
        const auto &lib = mx::Libraries();
        const auto defaults_texcoord = [&](const mx::Port &port) { return port.DefaultGeomProp && lib.Declarations[lib.GeomProps[*port.DefaultGeomProp].Declaration].Node == "texcoord"; };
        std::vector<std::string_view> found;
        for (const auto node : GeometryOps()) {
            const auto &declarations = lib.DeclarationsByNode.find(node)->second;
            if (node == "texcoord" || std::ranges::any_of(declarations, [&](uint32_t d) { return std::ranges::any_of(lib.Declarations[d].Inputs, defaults_texcoord); })) found.push_back(node);
        }
        return found;
    }();
    return nodes;
}

struct PageSocket {
    state::Entity Node;
    uint16_t Id;
    graph::Socket Socket;
};
// Include subgraph ports on both nodes and graph boundaries.
std::vector<PageSocket> SocketsFacing(const state::Registry &r, state::Entity graph, state::Entity node, graph::SocketDirection direction) {
    std::vector<PageSocket> sockets;
    if (node == graph || r.all_of<graph::SubgraphNode>(node)) {
        // Reverse port directions at the graph boundary.
        const bool boundary = node == graph;
        for (const auto &port : graph::InterfaceOf(r, node)->Ports) {
            if ((port.Direction == direction) != boundary) sockets.push_back({node, port.Id, graph::PortSocket(r, node, port, direction)});
        }
        return sockets;
    }
    const auto all = graph::SocketsOf(r, node);
    for (uint16_t s = 0; s < all.size(); ++s) {
        if (all[s].Direction == direction) sockets.push_back({node, s, all[s]});
    }
    return sockets;
}
// Enumerate linked inputs including boundary ports by node, socket and per-socket link index.
std::vector<std::tuple<state::Entity, uint16_t, uint16_t>> LinkedInputs(const state::Registry &r, state::Entity graph) {
    std::vector<std::tuple<state::Entity, uint16_t, uint16_t>> linked;
    std::map<std::pair<state::Entity, uint16_t>, uint16_t> counts;
    graph::ForEachGraphInput(r, graph, [&](state::Entity node, uint16_t slot, graph::SocketLink link) {
        const auto socket = node == graph || r.all_of<graph::SubgraphNode>(node) ? slot : graph::SlotSocketOf(r, node, slot);
        const auto index = counts[{node, socket}]++;
        if (link.FromNode != state::Null) linked.emplace_back(node, socket, index);
    });
    return linked;
}
template<typename C> std::vector<state::Entity> NodesWith(const state::Registry &r, const std::vector<state::Entity> &graphs) {
    std::vector<state::Entity> found;
    for (const auto graph : graphs) {
        for (const auto node : graph::NodesOf(r, graph))
            if (r.all_of<C>(node)) found.push_back(node);
    }
    return found;
}
// Convert cells to screen coordinates at the initial canvas offset and zoom.
ImVec2 CanvasPoint(numeric::vec2 cells) {
    const auto *canvas = *std::ranges::find_if(GImGui->Windows, [](const ImGuiWindow *window) { return std::string_view{window->Name}.starts_with("Nodes/Canvas"); });
    const float cell = ImGui::GetFrameHeight();
    return canvas->Pos + ImVec2{(cells.x + .5f) * cell, (cells.y + .5f) * cell};
}

// Check document and workspace invariants after every random edit and history navigation.
// Use live nodes and sockets and track generation reuse per branch.
// Check sibling suffixes, hierarchy cycles, component ownership and viewport defaults on identity reuse.
// Verify camera references across undo and redo and require failed actions and cancelled gestures to preserve history.
void RandomHistoryWalk(HistoryFixture &f, uint32_t seed, uint32_t steps) {
    f.EveryStep = true;
    using action::nodes::AddNode, action::nodes::AssignReference, action::nodes::AutoLayout, action::nodes::ChangeOp, action::nodes::ClearPortValue, action::nodes::FreezeGraph, action::nodes::UserSubgraphNode, action::nodes::DeleteItems, action::nodes::DeleteNodes, action::nodes::DuplicateNodes;
    using action::nodes::EditSelection, action::nodes::ExposeSocket, action::nodes::FinishSelection, action::nodes::Collapse, action::nodes::ExposePort, action::nodes::InsertNode, action::nodes::KindNode, action::nodes::Link, action::nodes::BuiltinSubgraphNode, action::nodes::MakeUnique, action::nodes::MoveNodes;
    using action::nodes::OpNode, action::nodes::SelectItems, action::nodes::SetBypass, action::nodes::SetDisplay, action::nodes::SetOpInput, action::nodes::SetOpOutputType, action::nodes::SetPortValue, action::nodes::Expand, action::nodes::Unlink;
    using graph::SocketDirection;
    auto &r = f.R;
    std::mt19937 rng{seed};
    const auto below = [&](size_t n) { return std::uniform_int_distribution<size_t>{0u, n - 1u}(rng); };
    const auto coordinate = [&] { return std::uniform_real_distribution<float>{-4.f, 4.f}(rng); };
    uint32_t step = 0;
    const auto at = [&] { return std::format("seed {} step {}", seed, step); };
    std::map<std::string_view, uint32_t> reached;
    // Track live entities and minimum reusable generations per index and history node.
    std::map<uint32_t, std::vector<state::Entity>> live;
    std::map<uint32_t, std::vector<uint32_t>> fresh_generation;
    std::map<state::Entity, bool> viewport_kind;
    const auto check = [&] {
        const auto node = f.P->History.Present.value();
        std::vector<state::Entity> alive;
        for (uint32_t i = 0; i < r.EntityCapacity(); ++i) {
            if (const auto e = r.EntityAt(i); e != state::Null) alive.push_back(e);
        }
        if (!fresh_generation.contains(node)) {
            std::vector<uint32_t> generations;
            // Use the nearest checked ancestor because an editor command can record multiple nodes between checks.
            auto parent = f.P->History.Nodes[node].Parent;
            while (parent && !fresh_generation.contains(*parent)) parent = f.P->History.Nodes[*parent].Parent;
            if (parent) {
                generations = fresh_generation.at(*parent);
                for (const auto e : live.at(*parent)) {
                    if (r.valid(e)) continue;
                    generations.resize(std::max<size_t>(generations.size(), state::Index(e) + 1u));
                    generations[state::Index(e)] = std::max(generations[state::Index(e)], state::Generation(e) + 1u);
                }
            }
            fresh_generation.emplace(node, std::move(generations));
            live.emplace(node, alive);
        }
        const auto &generations = fresh_generation.at(node);
        for (const auto e : alive) {
            // Require increasing generations only for document IDs because Derived generations wrap.
            if (!state::IsDerived(e) && state::Index(e) < generations.size() && generations[state::Index(e)] != 0u) {
                expect(state::Generation(e) >= generations[state::Index(e)]) << at() << "index" << state::Index(e);
                ++reached["index reuse"];
            }
            const bool object = r.all_of<ObjectKind>(e), viewport = r.any_of<ViewportScene, ViewCameraState, Viewport>(e);
            expect(!(object && viewport)) << at() << "kinds of" << state::Index(e);
            if (!object && !viewport) continue;
            if (const auto [it, added] = viewport_kind.try_emplace(e, viewport); !added && it->second != viewport) {
                ++reached["kind change"];
                it->second = viewport;
            }
        }
        std::set<std::pair<state::Entity, std::string_view>> names;
        for (const auto [e, name] : r.view<const Name>().each()) expect(names.emplace(ParentOrNull(r, e), name.Value).second) << at() << "name" << name.Value;
        for (const auto e : r.view<const SceneParent>()) {
            uint32_t depth = 0;
            for (auto ancestor = e; ancestor != state::Null && depth <= r.EntityCapacity(); ancestor = ParentOrNull(r, ancestor)) ++depth;
            expect(depth <= r.EntityCapacity()) << at() << "parent cycle at" << state::Index(e);
        }
    };
    f.Step = [record = std::move(f.Step), &check](bool replays) {
        record(replays);
        check();
    };
    check();
    auto &messages = r.Resources.get<action::Errors>().Messages;
    const auto unchanged_since = [&] {
        return [&, document = f.P->History.MaterializeLive(), present = f.P->History.Present, nodes = f.P->History.Nodes.size()] {
            expect(f.P->History.MaterializeLive() == document && f.P->History.Present == present && f.P->History.Nodes.size() == nodes && !f.P->HasStaged()) << at() << "a rejected step changed the document";
        };
    };
    // Rejected steps preserve the document and history but retain workspace inputs at the current node.
    const auto refused = [&](const auto &unchanged, std::string_view rule) {
        messages.clear();
        unchanged();
        ++reached[rule];
        f.Step(true);
        return false;
    };
    const auto attempt = [&](auto a) {
        const auto unchanged = unchanged_since();
        project::Do(*f.P, action::MakeAction(std::move(a)));
        if (!messages.empty()) return refused(unchanged, "rejected");
        f.Audit();
        f.Step(true);
        return true;
    };
    // Cancel the entire gesture if any staged step fails.
    const auto gesture = [&](bool commit, auto &&steps) {
        const auto unchanged = unchanged_since();
        bool rejected = false;
        steps([&](auto a) {
            if (rejected) return;
            action::Emit(action::Phase::Stage, std::move(a));
            f.P->Frame();
            rejected = !messages.empty();
        });
        if (rejected || !commit) {
            action::Cancel();
            f.P->Frame();
            return refused(unchanged, rejected ? "rejected" : "cancelled");
        }
        action::Commit();
        f.P->Frame();
        f.Audit();
        f.Step(true);
        return true;
    };
    const auto pick = [&](const auto &entities) { return entities.empty() ? state::Null : entities[below(entities.size())]; };
    // Restrict action targets to document objects.
    const auto objects = [&] { return SortedEntities(r.view<const ObjectKind>(state::Documents)); };
    const auto viewports = [&] { return SortedEntities(r.view<const ViewportScene>()); };
    // Include user subgraphs alongside the selected mesh graphs.
    const auto meshes = [&] { return SortedEntities(r.view<const graph::GeometryGraph>()); };
    const auto select_mesh = [&] {
        const auto edited = meshes();
        std::vector<state::Entity> drawn;
        for (const auto [e, geometry] : r.view<const ObjectGeometry>(state::Documents).each())
            if (std::ranges::contains(edited, geometry.Entity)) drawn.push_back(e);
        std::ranges::sort(drawn);
        const auto object = pick(drawn);
        if (object == state::Null || !attempt(action::selection::Select{object})) return state::Null;
        return r.get<const ObjectGeometry>(object).Entity;
    };
    // Exclude subgraph nodes and nodes without results.
    const auto result_node = [&](std::vector<state::Entity> nodes) {
        std::erase_if(nodes, [&](state::Entity node) { return r.all_of<graph::SubgraphNode>(node) || !graph::ResultSocket(r, node); });
        return pick(nodes);
    };
    // Apply one gesture to every element in the domain and return to Object mode even on cancellation.
    const auto edit_gesture = [&](Element element, auto &&steps) {
        f.EnterEdit(element);
        f.Do(action::selection::SelectAll{});
        const bool done = gesture(below(3) != 0u, steps);
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        return done;
    };
    // Use a fresh primitive to avoid degenerate inputs from earlier edits.
    // Start in Object mode to isolate the primitive after navigation to an Edit mode state.
    const auto placing_drag = [&](Element element, auto &&at) {
        const std::array<PrimitiveParameters, 2> primitives{primitive::Cube{}, primitive::UVSphere{.Slices = 12, .Stacks = 6}};
        const auto shape = primitives[below(primitives.size())];
        if (r.get<const Interaction>(state::Document).Mode != InteractionMode::Object) f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        if (!attempt(action::object::AddMeshPrimitive{shape, std::make_unique<MeshObjectCreateInfo>(MeshObjectCreateInfo{.Transform = {.P = {coordinate(), 0.f, coordinate()}}})})) return false;
        return edit_gesture(element, [&](auto &&stage) {
            for (size_t i = 0, count = 1u + below(3); i < count; ++i) stage(at(.02f * float(i + 1u)));
        });
    };
    const auto subgraphs = [&] { return SortedEntities(r.view<const graph::Subgraph, const graph::GraphNodes>()); };
    const auto scene_subgraphs = [&] {
        auto found = SortedEntities(r.view<const graph::SubgraphItems>());
        std::erase_if(found, [&](state::Entity e) { return !IsSceneSubgraph(r, e); });
        return found;
    };
    const auto graphs = [&] {
        auto found = meshes();
        found.append_range(subgraphs());
        return found;
    };
    const auto materials = [&] { return SortedEntities(r.view<const graph::MaterialGraph>()); };
    const auto nodes_of = [&](state::Entity graph) { return graph == state::Null ? std::vector<state::Entity>{} : graph::NodesOf(r, graph); };
    const auto uses = [&] { return NodesWith<graph::SubgraphNode>(r, graphs()); };
    const auto some = [&](std::vector<state::Entity> entities, size_t most) {
        std::ranges::shuffle(entities, rng);
        entities.resize(std::min(entities.size(), 1u + below(most)));
        return entities;
    };
    // Create a subgraph from the current scene if none exists.
    const auto some_scene_subgraph = [&] {
        if (scene_subgraphs().empty()) {
            const auto items = graph::GraphItems(r, FrameScene(r));
            if (items.empty() || !attempt(Collapse{FrameScene(r), some(items, 2u)})) return state::Null;
        }
        return pick(scene_subgraphs());
    };
    const auto expose_position = [&](state::Entity subgraph) {
        auto items = graph::GraphItems(r, subgraph);
        std::erase_if(items, [&](state::Entity e) { return !r.all_of<Transform>(e); });
        return !items.empty() && attempt(ExposePort{subgraph, graph::PromotedField{pick(items), state::Key<Transform>(), uint16_t(offsetof(Transform, P))}, std::make_unique<std::string>("Position")});
    };
    // Create an instance if the scene lacks one.
    const auto some_instance = [&] {
        auto instances = SortedEntities(r.view<const Instance>());
        std::erase_if(instances, [&](state::Entity e) { return !RootMembership(r, e) || ParentOrNull(r, e) != state::Null; });
        if (!instances.empty()) return pick(instances);
        const auto subgraph = some_scene_subgraph();
        return subgraph != state::Null && attempt(action::object::Instantiate{subgraph}) ? FindActiveEntity(r) : state::Null;
    };
    const auto linkable = [&](state::Entity graph, state::Entity from, std::span<const state::Entity> tos) {
        std::vector<std::pair<PageSocket, PageSocket>> pairs;
        for (const auto &output : SocketsFacing(r, graph, from, SocketDirection::Out)) {
            for (const auto to : tos) {
                for (const auto &input : SocketsFacing(r, graph, to, SocketDirection::In))
                    if (graph::Links(output.Socket, input.Socket)) pairs.emplace_back(output, input);
            }
        }
        return pairs;
    };
    const auto link_any = [&](state::Entity graph, const std::vector<std::pair<PageSocket, PageSocket>> &pairs) {
        if (pairs.empty()) return false;
        const auto &[from, to] = pairs[below(pairs.size())];
        return attempt(Link{graph, from.Node, from.Id, to.Node, to.Id});
    };
    // Restrict compatible links to those touching the supplied node when specified.
    const auto link_in = [&](state::Entity graph, state::Entity node) {
        if (graph == state::Null) return false;
        auto nodes = nodes_of(graph);
        if (r.all_of<graph::Subgraph>(graph)) nodes.push_back(graph);
        std::vector<std::pair<PageSocket, PageSocket>> pairs;
        for (const auto from : nodes) {
            const auto tos = nodes | std::views::filter([&](state::Entity to) { return to != from && (node == state::Null || from == node || to == node); }) | std::ranges::to<std::vector>();
            pairs.append_range(linkable(graph, from, tos));
        }
        return link_any(graph, pairs);
    };
    const auto parameter_update = [&](state::Entity node, auto &&use) {
        graph::VisitKind(r.get<const graph::GraphNode>(node).Kind, [&]<typename K> {
            if constexpr (!std::is_empty_v<K> && action::Updatable<K>) {
                const auto &value = r.get<const K>(node);
                size_t count = 0;
                field::ForEach(value, [&](const auto &, auto) { ++count; });
                const auto chosen = below(count);
                field::ForEach(value, [&]<size_t I>(const auto &member, std::integral_constant<size_t, I>) {
                    using T = std::remove_cvref_t<decltype(member)>;
                    const auto offset = uint16_t(reinterpret_cast<const std::byte *>(&member) - reinterpret_cast<const std::byte *>(&value));
                    const auto update = [&](auto v) { use(action::Update<decltype(v)>{node, state::Key<K>(), offset, v}); };
                    if (I != chosen) return;
                    if constexpr (std::same_as<T, bool>) {
                        update(!member);
                    } else if constexpr (std::is_enum_v<T>) {
                        if constexpr (field::EnumCount<T> > 0u) update(std::underlying_type_t<T>(field::EnumValues<T>[below(field::EnumValues<T>.size())]));
                    } else if constexpr (std::floating_point<T>) {
                        update(member == T(0) ? T(below(2) ? .25 : -.25) : T(member * (below(2) ? 1.25 : .8)));
                    } else if constexpr (std::is_arithmetic_v<T>) {
                        update(T(member > T(0) && (member > T(3) || below(2)) ? member - T(1) : member + T(1)));
                    } else if constexpr (std::same_as<T, vec3>) {
                        update(vec3{coordinate(), coordinate(), coordinate()} * .25f);
                    } else if constexpr (std::same_as<T, state::Entity>) {
                        update(below(4) ? pick(objects()) : state::Null);
                    }
                });
            }
        });
    };
    const auto op_input = [&](state::Entity node) -> std::optional<SetOpInput> {
        const auto &op = r.get<const graph::Op>(node);
        const auto &definition = *graph::DefinitionOf(op.Node);
        if (!definition.Texts.empty() && (definition.Inputs == 0u || below(3) == 0u)) {
            const auto name = definition.Texts[below(definition.Texts.size())].first;
            const auto &lib = mx::Libraries();
            for (const auto d : lib.DeclarationsByNode.find(op.Node)->second) {
                const auto &inputs = lib.Declarations[d].Inputs;
                const auto input = std::ranges::find(inputs, name, &mx::Port::Name);
                if (input != inputs.end() && !input->EnumNames.empty()) return OpInputOf(node, name, input->EnumNames[below(input->EnumNames.size())]);
            }
            return {};
        }
        if (definition.Inputs == 0u) return {};
        const auto &socket = definition.Sockets[below(definition.Inputs)];
        std::vector<mx::Type> types;
        for (const auto type : {mx::Type::Boolean, mx::Type::Integer, mx::Type::Float, mx::Type::Vector2, mx::Type::Vector3, mx::Type::Vector4, mx::Type::Color3, mx::Type::Color4}) {
            if (const auto data = graph::DataTypeOf(type); data && (socket.Types & graph::TypeBit(*data))) types.push_back(type);
        }
        if (types.empty()) return {};
        const auto type = types[below(types.size())];
        std::vector<uint32_t> words(mx::Words(type));
        for (auto &word : words) word = type == mx::Type::Boolean ? uint32_t(below(2)) : type == mx::Type::Integer ? std::bit_cast<uint32_t>(int32_t(below(5)) - 1) :
                                                                                                                     std::bit_cast<uint32_t>(float(int32_t(below(9)) - 4) * .25f);
        return OpInputOf(node, socket.Name, action::nodes::OpLiteral{type, std::move(words)});
    };
    // Return Null on rejection.
    const auto add_node = [&](state::Entity graph, action::nodes::NodeSpec spec) { return attempt(AddNode{graph, std::move(spec)}) ? graph::NodesOf(r, graph).back() : state::Null; };
    auto &panels = *f.Panels;
    ImGui::SetCurrentContext(panels.Context);
    auto &io = ImGui::GetIO();
    const auto ui_frame = [&] {
        DrawPanels(f, panels, true);
        f.P->Frame();
    };
    const auto press = [&](ImGuiKey key) {
        io.AddKeyEvent(key, true);
        ui_frame();
        io.AddKeyEvent(key, false);
        ui_frame();
    };
    const auto canvas_on = [&](state::Entity graph) {
        graph::EnterGraph(panels.Nodes, graph);
        io.AddMousePosEvent(500.f, 500.f);
        for (int i = 0; i < 2; ++i) ui_frame();
    };
    // Return whether the editor command recorded a history node.
    const auto finish_command = [&](size_t nodes) {
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        ui_frame();
        messages.clear();
        f.Audit();
        // Workspace changes can update the current node even without a new history entry.
        f.Step(true);
        return f.P->History.Nodes.size() != nodes;
    };
    const auto search_text = [&] {
        std::string text;
        if (below(2)) graph::VisitKind(uint16_t(below(graph::KindCount)), [&]<typename K> { text = field::TypeLabel<K>.c_str(); });
        else text = std::string{GeometryOps()[below(GeometryOps().size())]};
        return text;
    };
    const auto parent_to_active = [&](bool loop) {
        const auto unchanged = unchanged_since();
        project::Do(*f.P, action::MakeAction(action::object::ParentToActive{}));
        if (messages.empty()) {
            expect(!loop) << at() << "a parent loop was accepted";
            f.Audit();
            f.Step(true);
            return true;
        }
        expect(messages == std::vector<std::string>{"Loop in parents"}) << at();
        return refused(unchanged, "loop in parents");
    };
    // Draw steps from a shuffled deck that holds each step once and each node step twice, so every pass through the deck draws every step.
    std::vector<WalkStep> deck;
    for (; step < steps; ++step) {
        if (below(4) == 0u) {
            boost::ut::log << std::format("{} history", at());
            if (const auto choice = below(3); choice == 0u) f.Undo();
            else if (choice == 1u) f.Redo();
            else f.Navigate(uint32_t(below(f.P->History.Nodes.size())));
            continue;
        }
        if (deck.empty()) {
            for (size_t i = 0; i < size_t(WalkStep::Count); ++i) deck.insert(deck.end(), i < size_t(WalkStep::AddNode) ? 1u : 2u, WalkStep(i));
            std::ranges::shuffle(deck, rng);
        }
        const auto entry = deck.back();
        deck.pop_back();
        // Report the seed and step before each check for reproducible failures.
        boost::ut::log << std::format("{} {}", at(), WalkStepNames[size_t(entry)]);
        // Verify unchanged geometry across grouping, expansion, Make Unique, port exposure, freezing and page navigation.
        bool keeps_shapes = entry == WalkStep::CollapseNodes || entry == WalkStep::ExpandNodes || entry == WalkStep::MakeUnique || entry == WalkStep::ExposeSocket || entry == WalkStep::FreezeGraph || entry == WalkStep::EnterPage;
        const auto shapes = keeps_shapes ? Live::DrawnShapes(f) : std::map<state::Entity, Shape>{};
        const bool done = [&] {
            switch (entry) {
                case WalkStep::AddPrimitive: {
                    const std::array<PrimitiveParameters, 8> primitives{primitive::Plane{.Subdivisions = {2u, 2u}}, primitive::Circle{.Segments = 8}, primitive::Cube{}, primitive::IcoSphere{.Subdivisions = 1}, primitive::UVSphere{.Slices = 12, .Stacks = 6}, primitive::QuadSphere{.Segments = 2}, primitive::Torus{.MajorSegments = 12, .MinorSegments = 6}, primitive::Cylinder{.Slices = 8}};
                    const auto shape = primitives[below(primitives.size())];
                    if (!attempt(action::object::AddMeshPrimitive{shape, std::make_unique<MeshObjectCreateInfo>(MeshObjectCreateInfo{.Transform = {.P = {coordinate(), 0.f, coordinate()}}})})) return false;
                    // Start half the meshes with frozen Source records.
                    return below(2) || attempt(FreezeGraph{r.get<const ObjectGeometry>(FindActiveEntity(r)).Entity});
                }
                case WalkStep::AddEmpty: {
                    const std::string requested = below(2) ? "Thing" : "Other";
                    // Request the name again when it was free, so the step always meets a name collision.
                    for (bool taken = false; !taken;) {
                        uint64_t past = 0;
                        for (const auto [e, name] : r.view<const Name>().each()) {
                            taken |= name.Value == requested;
                            if (name.Value.size() > requested.size() && NameStem(name.Value) == requested) past = std::max(past, std::stoull(name.Value.substr(requested.size() + 1u)));
                        }
                        const auto expected = taken ? std::format("{}_{}", requested, past + 1u) : requested;
                        expect(r.get<const Name>(f.AddEmpty(requested)).Value == expected) << at() << expected;
                    }
                    ++reached["name collision"];
                    return true;
                }
                case WalkStep::AddLight: return attempt(action::object::AddLight{std::make_unique<ObjectCreateInfo>()});
                case WalkStep::AddViewport: {
                    const auto viewport = f.AddViewport();
                    if (below(2)) return true;
                    // Undo removes the viewport because camera motion adds no history node.
                    f.MoveCamera(viewport, {coordinate(), coordinate(), 1.f});
                    f.Undo();
                    expect(!r.valid(viewport) && f.AddViewport() == viewport) << at();
                    ++reached["fresh identity"];
                    return true;
                }
                case WalkStep::RemoveViewport: {
                    // Add a viewport if only one exists, so another remains.
                    if (viewports().size() < 2u) f.AddViewport();
                    const auto viewport = pick(viewports());
                    std::map<state::Entity, ViewCameraState> cameras;
                    for (const auto e : viewports())
                        if (e != viewport) cameras.emplace(e, f.Camera(e));
                    if (cameras.empty()) return false;
                    f.Do(action::view::RemoveViewport{viewport});
                    expect(!r.valid(viewport)) << at();
                    for (const auto &[e, camera] : cameras) expect(f.Camera(e) == camera) << at() << "camera of" << state::Index(e);
                    ++reached["viewport removal"];
                    return true;
                }
                case WalkStep::ChangeView: {
                    const auto viewport = pick(viewports());
                    const auto node = f.P->History.Present;
                    const auto nodes = f.P->History.Nodes.size();
                    if (below(2)) {
                        f.MoveCamera(viewport, {coordinate(), coordinate(), 1.f});
                    } else {
                        const auto lod_error = 1.f + float(below(4));
                        f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(viewport, lod_error));
                        expect(r.get<const ViewportDisplay>(viewport).LodErrorPixels == lod_error) << at();
                    }
                    expect(f.P->History.Present == node && f.P->History.Nodes.size() == nodes) << at() << "a view change recorded a node";
                    return true;
                }
                case WalkStep::SelectObject: {
                    const auto e = pick(objects());
                    return e != state::Null && attempt(action::selection::Select{e});
                }
                case WalkStep::ExtendActive: {
                    const auto e = pick(objects());
                    return e != state::Null && attempt(action::selection::ExtendActive{e});
                }
                case WalkStep::ParentToActive: {
                    bool loop = false;
                    if (const auto child = pick(objects()), parent = pick(objects()); child != parent && below(2)) {
                        f.Do(action::selection::Select{child});
                        f.Do(action::selection::ExtendActive{parent});
                        parent_to_active(false);
                        if (ParentOrNull(r, child) == parent) {
                            f.Do(action::selection::Select{parent});
                            f.Do(action::selection::ExtendActive{child});
                            loop = true;
                        }
                    }
                    return parent_to_active(loop);
                }
                case WalkStep::MoveActive: {
                    if (FindActiveEntity(r) == state::Null) {
                        if (objects().empty() && !attempt(action::object::AddMeshPrimitive{primitive::Cube{}, std::make_unique<MeshObjectCreateInfo>()})) return false;
                        if (FindActiveEntity(r) == state::Null && !attempt(action::selection::Select{pick(objects())})) return false;
                    }
                    return attempt(action::UpdateOf<&Transform::P>(action::OnActive{}, vec3{coordinate(), coordinate(), coordinate()}));
                }
                case WalkStep::Delete: return attempt(action::object::Delete{});
                case WalkStep::Duplicate: return below(2) ? attempt(action::object::Duplicate{}) : attempt(action::object::DuplicateLinked{});
                case WalkStep::LookThroughCamera: {
                    const auto viewport = pick(viewports());
                    const auto camera = f.Add(action::object::AddCamera{std::make_unique<ObjectCreateInfo>()});
                    f.Do(action::view::SetLookThroughCamera{viewport, camera});
                    expect(LookThroughCamera(r, viewport) == camera) << at();
                    f.Undo();
                    expect(LookThroughCamera(r, viewport) == state::Null && f.Camera(viewport).LookThrough == camera) << at();
                    f.Redo();
                    expect(LookThroughCamera(r, viewport) == camera) << at();
                    ++reached["look through"];
                    return true;
                }
                case WalkStep::SetVisible: {
                    const auto e = pick(objects());
                    return e != state::Null && attempt(action::object::SetVisible{below(2) == 0u, e});
                }
                case WalkStep::Instantiate: {
                    const auto subgraph = some_scene_subgraph();
                    return subgraph != state::Null && attempt(action::object::Instantiate{subgraph});
                }
                case WalkStep::MakeInstanceUnique: {
                    const auto e = some_instance();
                    if (e == state::Null) return false;
                    const auto way = below(3);
                    return way == 0u ? attempt(MakeUnique{e}) : attempt(Expand{e, way == 2u});
                }
                case WalkStep::LoadRig: return r.view<const ArmatureObject>().size() < 2u && attempt(action::io::LoadGltf{std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "external/glTF-Sample-Assets/Models/CesiumMan/glTF-Binary/CesiumMan.glb"});
                case WalkStep::SetFrame: return attempt(action::timeline::SetFrame{1. + int(below(30))});
                case WalkStep::AddMaterial: {
                    const auto mesh = pick(meshes());
                    return mesh != state::Null && attempt(action::object::AddMaterial{0u, mesh});
                }
                case WalkStep::ReadTexcoords: {
                    const auto generators_of = [&](state::Entity mesh) {
                        std::vector<state::Entity> found;
                        for (const auto node : nodes_of(mesh)) {
                            graph::VisitKind(r.get<const graph::GraphNode>(node).Kind, [&]<typename K> { if (graph::Generator<K>) found.push_back(node); });
                        }
                        return found;
                    };
                    auto generated = meshes();
                    std::erase_if(generated, [&](state::Entity mesh) { return generators_of(mesh).empty(); });
                    const auto mesh = pick(generated);
                    if (mesh == state::Null) return false;
                    const auto op = OpNode{std::string{TexcoordOps()[below(TexcoordOps().size())]}};
                    // Exercise the field through Store Named Attribute or a material input.
                    if (below(2)) {
                        const auto generator = pick(generators_of(mesh));
                        const auto store = add_node(mesh, KindNode{graph::KindOf<graph::StoreNamedAttribute>});
                        if (store == state::Null) return false;
                        const auto read = add_node(mesh, op);
                        if (read == state::Null) return false;
                        const auto link = [&](state::Entity from, state::Entity to) {
                            const auto pairs = linkable(mesh, from, std::array{to});
                            return !pairs.empty() && attempt(Link{mesh, from, pairs[0].first.Id, to, pairs[0].second.Id});
                        };
                        return link(generator, store) && link(read, store) && attempt(SetDisplay{mesh, store});
                    }
                    // Use null for the default material.
                    const auto drawn = [&] {
                        const auto &store = f.Store();
                        const auto id = DrawnStoreId(r, mesh);
                        const auto materials = id ? store.Arenas().PrimitiveMaterials.Get(store.Get(*id).PrimitiveMaterials) : std::span<const uint32_t>{};
                        return materials.empty() ? state::Null : MaterialAt(r, materials[0]);
                    };
                    if (drawn() == state::Null && !attempt(action::object::AddMaterial{0u, mesh})) return false;
                    const auto material = drawn();
                    if (material == state::Null) return false;
                    if (!r.all_of<graph::MaterialGraph>(material) && !attempt(action::nodes::AddMaterialGraph{material})) return false;
                    const auto node = add_node(material, op);
                    if (node == state::Null) return false;
                    return link_any(material, linkable(material, node, std::array{graph::SurfaceNodeOf(r, material)}));
                }
                case WalkStep::AssignReference: {
                    const auto object = pick(objects());
                    if (object == state::Null) return false;
                    const std::array kinds{graph::ReferenceKind::Parent, graph::ReferenceKind::Geometry, graph::ReferenceKind::Material};
                    const graph::SceneReference reference{object, kinds[below(kinds.size())], 0u};
                    auto candidates = graph::ReferenceCandidates(r, reference);
                    candidates.push_back(state::Null);
                    return attempt(AssignReference{reference, pick(candidates)});
                }
                case WalkStep::DeleteItems: {
                    // Keep referenced subgraphs available while instances use them.
                    const auto item = pick(below(4) ? graph::GraphItems(r, state::Document) : scene_subgraphs());
                    return item != state::Null && attempt(DeleteItems{{item}});
                }
                case WalkStep::CollapseItems: {
                    const auto items = graph::GraphItems(r, FrameScene(r));
                    return !items.empty() && attempt(Collapse{FrameScene(r), some(items, 2u)});
                }
                case WalkStep::ExpandItems: {
                    // A subgraph with instances does not expand. Collapse scene items into a new subgraph when every subgraph has instances or none exists.
                    const auto free = [&] {
                        auto subgraphs = SortedEntities(r.view<const graph::SubgraphItems>());
                        std::erase_if(subgraphs, [&](state::Entity e) { return SubgraphInstanced(r, e); });
                        return subgraphs;
                    };
                    if (free().empty()) {
                        const auto items = graph::GraphItems(r, FrameScene(r));
                        if (items.empty() || !attempt(Collapse{FrameScene(r), some(items, 2u)}) || free().empty()) return false;
                    }
                    return attempt(Expand{pick(free())});
                }
                case WalkStep::ExposePort: {
                    const auto subgraph = some_scene_subgraph();
                    return subgraph != state::Null && expose_position(subgraph);
                }
                case WalkStep::InstancePortValue: {
                    // Exercise port overrides directly and through nested instances, creating a nested case when necessary.
                    const auto some_nested = [&] {
                        auto nested = SortedEntities(r.view<const Instance>(state::Documents));
                        std::erase_if(nested, [&](state::Entity e) { return !IsSceneSubgraph(r, SubgraphHolding(r, e)); });
                        if (!nested.empty()) return pick(nested);
                        const auto inner = some_instance();
                        if (inner == state::Null || !attempt(Collapse{FrameScene(r), {inner}})) return state::Null;
                        return attempt(action::object::Instantiate{SubgraphHolding(r, inner)}) ? inner : state::Null;
                    };
                    const bool nests = below(2) == 0u;
                    const auto instance = nests ? some_nested() : some_instance();
                    if (instance == state::Null) return false;
                    const auto subgraph = r.get<const Instance>(instance).Primary().Subgraph;
                    if (r.get<const graph::SubgraphInterface>(subgraph).Ports.empty() && !expose_position(subgraph)) return false;
                    const auto &ports = r.get<const graph::SubgraphInterface>(subgraph).Ports;
                    const auto port = ports[below(ports.size())].Id;
                    const vec3 position{coordinate(), coordinate(), coordinate()};
                    // Read the member after setting the port because publication can replace its entity.
                    // Check nested instances through their enclosing blocks.
                    const auto member = std::get<graph::PromotedField>(graph::PortOf(r, instance, port)->Binding).Entity;
                    const auto held = [&] { return !r.all_of<PlacedEntities>(instance) || r.get<const Transform>(PlacedFor(r, instance, member)).P == position; };
                    const bool done = below(3) == 0u ? attempt(ClearPortValue{instance, port}) : [&] {
                        std::array<uint32_t, 4> words{};
                        std::memcpy(words.data(), &position, sizeof(position));
                        return attempt(SetPortValue{instance, port, words}) && (expect(held()) << at(), true);
                    }();
                    if (done && nests) ++reached["nested port value"];
                    return done;
                }
                case WalkStep::AddNode: {
                    const auto graph = pick(graphs());
                    if (graph == state::Null) return false;
                    const auto user = pick(subgraphs());
                    const auto spec = [&]() -> action::nodes::NodeSpec {
                        if (const auto choice = below(8); choice < 3u) {
                            auto kind = uint16_t(below(graph::KindCount - 2u));
                            if (kind >= graph::KindOf<graph::Op>) kind += 2u;
                            return KindNode{kind};
                        } else if (choice < 6u) {
                            return OpNode{std::string{GeometryOps()[below(GeometryOps().size())]}};
                        } else if (choice == 6u || user == state::Null) {
                            return BuiltinSubgraphNode{graph::BuiltinSubgraphId(below(graph::BuiltinSubgraphCount))};
                        } else {
                            return UserSubgraphNode{user};
                        }
                    }();
                    const auto node = add_node(graph, spec);
                    if (node != state::Null && below(4)) link_in(graph, node);
                    return node != state::Null;
                }
                case WalkStep::Link: return link_in(pick(graphs()), state::Null);
                case WalkStep::Unlink: {
                    const auto graph = pick(graphs());
                    if (graph == state::Null) return false;
                    const auto linked = LinkedInputs(r, graph);
                    if (linked.empty()) return false;
                    const auto [node, socket, index] = linked[below(linked.size())];
                    return attempt(Unlink{graph, node, socket, index});
                }
                case WalkStep::InsertNode: {
                    const auto graph = pick(graphs());
                    if (graph == state::Null) return false;
                    const auto linked = LinkedInputs(r, graph);
                    if (linked.empty()) return false;
                    // Insert only unlinked nodes into geometry links.
                    std::set<state::Entity> touched;
                    graph::ForEachGraphInput(r, graph, [&](state::Entity node, uint16_t, graph::SocketLink link) {
                        if (link.FromNode != state::Null) touched.insert({node, link.FromNode});
                    });
                    auto free = nodes_of(graph);
                    std::erase_if(free, [&](state::Entity node) { return touched.contains(node); });
                    std::vector<std::tuple<state::Entity, uint16_t, uint16_t>> geometry;
                    for (const auto &input : linked) {
                        const auto &[to, socket, index] = input;
                        const auto sockets = SocketsFacing(r, graph, to, SocketDirection::In);
                        const auto found = std::ranges::find(sockets, socket, &PageSocket::Id);
                        if (found != sockets.end() && (found->Socket.Types & graph::TypeBit(graph::DataType::Geometry))) geometry.push_back(input);
                    }
                    if (geometry.empty()) return false;
                    // Create Subdivide if every available node is linked.
                    const auto node = free.empty() ? add_node(graph, KindNode{graph::KindOf<action::mesh::Subdivide>}) : pick(free);
                    if (node == state::Null) return false;
                    const auto [to, socket, index] = geometry[below(geometry.size())];
                    return attempt(InsertNode{graph, node, to, socket, uint32_t(below(4)), index});
                }
                case WalkStep::DeleteNodes: {
                    const auto graph = pick(graphs());
                    const auto nodes = nodes_of(graph);
                    return !nodes.empty() && attempt(DeleteNodes{graph, some(nodes, 2u)});
                }
                case WalkStep::DuplicateNodes: {
                    const auto graph = pick(graphs());
                    const auto nodes = nodes_of(graph);
                    return !nodes.empty() && attempt(DuplicateNodes{graph, some(nodes, 2u)});
                }
                case WalkStep::CollapseNodes: {
                    const auto graph = pick(graphs());
                    const auto nodes = nodes_of(graph);
                    return !nodes.empty() && attempt(Collapse{graph, some(nodes, 3u)});
                }
                case WalkStep::ExpandNodes: {
                    const auto use = pick(uses());
                    return use != state::Null && attempt(Expand{use, below(2) == 0u});
                }
                case WalkStep::MakeUnique: {
                    const auto use = pick(uses());
                    return use != state::Null && attempt(MakeUnique{use});
                }
                case WalkStep::ExposeSocket: {
                    const auto subgraph = pick(subgraphs());
                    const auto node = pick(nodes_of(subgraph));
                    if (node == state::Null) return false;
                    auto sockets = SocketsFacing(r, subgraph, node, SocketDirection::In);
                    sockets.append_range(SocketsFacing(r, subgraph, node, SocketDirection::Out));
                    if (sockets.empty()) return false;
                    const auto &socket = sockets[below(sockets.size())];
                    // Replacing a linked input with a port changes the input value.
                    if (socket.Socket.Direction == SocketDirection::In && !socket.Socket.Multi && graph::InputOf(r, node, socket.Id).FromNode != state::Null) keeps_shapes = false;
                    return attempt(ExposeSocket{subgraph, node, socket.Id, {}});
                }
                case WalkStep::NumericValue: {
                    const auto numeric_ports = [&](state::Entity holder) {
                        std::vector<const graph::SubgraphPort *> ports;
                        for (const auto &port : graph::InterfaceOf(r, holder)->Ports)
                            if (graph::ReadsDefault(port)) ports.push_back(&port);
                        return ports;
                    };
                    auto holders = uses();
                    holders.append_range(subgraphs());
                    std::erase_if(holders, [&](state::Entity holder) { return numeric_ports(holder).empty(); });
                    // Add a Fill Holes node, whose Sides port is numeric, if no holder has a numeric input, and a cube if no graph exists.
                    if (holders.empty() && graphs().empty() && !attempt(action::object::AddMeshPrimitive{primitive::Cube{}, std::make_unique<MeshObjectCreateInfo>()})) return false;
                    const auto holder = holders.empty() ? add_node(pick(graphs()), BuiltinSubgraphNode{graph::BuiltinSubgraphId::FillHoles}) : pick(holders);
                    if (holder == state::Null) return false;
                    const auto ports = numeric_ports(holder);
                    const auto &port = *ports[below(ports.size())];
                    if (below(4) == 0u) return attempt(ClearPortValue{holder, port.Id});
                    const bool real = port.Types & (graph::NumericTypes & ~(graph::TypeBit(graph::DataType::Int) | graph::TypeBit(graph::DataType::Bool)));
                    std::array<uint32_t, 4> words{};
                    for (auto &word : words) word = real ? std::bit_cast<uint32_t>(.25f * float(1u + below(8))) : uint32_t(below(4));
                    return attempt(SetPortValue{holder, port.Id, words});
                }
                case WalkStep::SetDisplay: {
                    const auto mesh = pick(meshes());
                    if (mesh == state::Null) return false;
                    std::vector<SetDisplay> displays{{mesh}};
                    for (const auto node : nodes_of(mesh)) {
                        if (const auto port = graph::ResultSocket(r, node)) displays.push_back({mesh, node, port});
                        if (!r.all_of<graph::SubgraphNode>(node)) continue;
                        const auto inner = graph::SubgraphOf(r, node);
                        for (const auto n : graph::NodesOf(*inner.Registry, inner.Entity))
                            if (const auto port = graph::ResultSocket(*inner.Registry, n)) displays.push_back({mesh, n, port, {node}});
                    }
                    return attempt(std::move(displays[below(displays.size())]));
                }
                case WalkStep::SetBypass: {
                    auto bypassed = nodes_of(pick(graphs()));
                    std::erase_if(bypassed, [&](state::Entity node) { return !r.all_of<graph::SubgraphNode>(node) && !graph::BypassInput(r.get<const graph::GraphNode>(node).Kind); });
                    const auto node = pick(bypassed);
                    return node != state::Null && attempt(SetBypass{node, !r.all_of<graph::NodeBypassed>(node)});
                }
                case WalkStep::EditParameter: {
                    const auto node = pick(nodes_of(pick(graphs())));
                    if (node == state::Null) return false;
                    bool done = false;
                    parameter_update(node, [&](auto update) { done = attempt(std::move(update)); });
                    return done;
                }
                case WalkStep::SetOpInput: {
                    const auto node = pick(NodesWith<graph::Op>(r, graphs()));
                    if (node == state::Null) return false;
                    auto input = op_input(node);
                    return input && attempt(std::move(*input));
                }
                case WalkStep::ChangeOp: {
                    const auto node = pick(NodesWith<graph::Op>(r, graphs()));
                    if (node == state::Null) return false;
                    const auto &definition = *graph::DefinitionOf(r.get<const graph::Op>(node).Node);
                    if (definition.StoresOutput && below(2)) return attempt(SetOpOutputType{node, definition.OutputTypes[below(definition.OutputTypes.size())]});
                    return attempt(ChangeOp{node, std::string{GeometryOps()[below(GeometryOps().size())]}});
                }
                case WalkStep::MaterialPage: {
                    // Create a material and graph if necessary before editing an op literal, linking to Surface or grouping nodes.
                    if (materials().empty()) {
                        if (r.view<const Material>().empty() && (meshes().empty() || !attempt(action::object::AddMaterial{0u, pick(meshes())}))) return false;
                        if (!attempt(action::nodes::AddMaterialGraph{pick(SortedEntities(r.view<const Material>()))})) return false;
                    }
                    const auto material = pick(materials());
                    const auto op = add_node(material, OpNode{std::string{GeometryOps()[below(GeometryOps().size())]}});
                    if (op == state::Null) return false;
                    if (const auto choice = below(3); choice == 0u) {
                        auto input = op_input(op);
                        return input && attempt(std::move(*input));
                    } else if (choice == 1u) {
                        return link_any(material, linkable(material, op, std::array{graph::SurfaceNodeOf(r, material)}));
                    }
                    auto collapsed = nodes_of(material);
                    std::erase(collapsed, graph::SurfaceNodeOf(r, material));
                    return attempt(Collapse{material, some(collapsed, 3u)});
                }
                case WalkStep::MoveNodes: {
                    const auto graph = pick(graphs());
                    const auto node = pick(nodes_of(graph));
                    if (node == state::Null) return false;
                    if (below(3) == 0u) return attempt(AutoLayout{graph});
                    return attempt(MoveNodes{graph, {{node, {uint32_t(below(24)), uint32_t(below(16))}}}});
                }
                case WalkStep::FreezeGraph: {
                    const auto mesh = pick(meshes());
                    return mesh != state::Null && attempt(FreezeGraph{mesh});
                }
                case WalkStep::EnterPage: {
                    auto pages = graphs();
                    pages.push_back(state::Document);
                    pages.append_range(SortedEntities(r.view<const Scene>()));
                    pages.append_range(SortedEntities(r.view<const graph::SubgraphItems>()));
                    pages.append_range(SortedEntities(r.view<const Instance>()));
                    const auto nodes = uses();
                    pages.append_range(nodes);
                    const auto page = pick(pages);
                    if (std::ranges::contains(nodes, page)) graph::EnterGraph(panels.Nodes, graph::GraphOf(r, page), state::Null, {page});
                    else graph::EnterGraph(panels.Nodes, page);
                    return true;
                }
                case WalkStep::StageParameter: {
                    const auto node = pick(nodes_of(pick(graphs())));
                    if (node == state::Null) return false;
                    return gesture(below(3) != 0u, [&](auto &&stage) {
                        for (size_t i = 0, count = 2u + below(2); i < count; ++i) parameter_update(node, stage);
                    });
                }
                case WalkStep::ExtrudeDrag: {
                    if (select_mesh() == state::Null) return false;
                    const auto mode = field::EnumValues<action::mesh::ExtrudeMode>[below(field::EnumValues<action::mesh::ExtrudeMode>.size())];
                    return edit_gesture(Element::Face, [&](auto &&stage) {
                        stage(action::mesh::Extrude{.Mode = mode});
                        for (size_t i = 0, count = 1u + below(3); i < count; ++i) stage(action::view::TransformElements{{.P = {0.f, 0.f, .1f * float(i + 1u)}}});
                    });
                }
                case WalkStep::LinkOutput: {
                    // Use a downstream selection input for newly created elements or append an operator and Delete to exercise the link.
                    const auto mesh = pick(meshes());
                    const auto nodes = nodes_of(mesh);
                    const auto created = [&](state::Entity node) {
                        std::vector<uint16_t> outputs;
                        if (r.all_of<graph::SubgraphNode>(node) || r.all_of<graph::Op>(node)) return outputs;
                        const auto sockets = graph::SocketsOf(r, node);
                        for (uint16_t s = 0u; s < sockets.size(); ++s) {
                            if (sockets[s].Direction == SocketDirection::Out && sockets[s].Varies && sockets[s].Types == graph::TypeBit(graph::DataType::Bool)) outputs.push_back(s);
                        }
                        return outputs;
                    };
                    std::vector<std::pair<state::Entity, state::Entity>> pairs;
                    for (const auto reader : nodes) {
                        const auto sockets = r.all_of<graph::SubgraphNode>(reader) ? std::span<const graph::Socket>{} : graph::SocketsOf(r, reader);
                        if (std::ranges::none_of(sockets, &graph::Socket::Selection)) continue;
                        for (auto from = graph::InputOf(r, reader, 0u).FromNode; from != state::Null && r.all_of<graph::NodeInputs>(from) && !r.all_of<graph::SubgraphNode>(from); from = graph::InputOf(r, from, 0u).FromNode) {
                            if (!created(from).empty()) pairs.emplace_back(from, reader);
                            if (graph::InputCountOf(r, from) == 0u) break;
                        }
                    }
                    if (!pairs.empty()) {
                        const auto [producer, reader] = pairs[below(pairs.size())];
                        const auto outputs = created(producer);
                        const auto sockets = graph::SocketsOf(r, reader);
                        return attempt(Link{mesh, producer, outputs[below(outputs.size())], reader, uint16_t(std::ranges::find_if(sockets, &graph::Socket::Selection) - sockets.begin())});
                    }
                    const auto from = result_node(nodes);
                    if (from == state::Null) return false;
                    constexpr std::array producers{graph::KindOf<graph::Extrude>, graph::KindOf<action::mesh::Inset>, graph::KindOf<action::mesh::Bevel>, graph::KindOf<action::mesh::Poke>, graph::KindOf<action::mesh::Subdivide>, graph::KindOf<action::mesh::Duplicate>};
                    const auto producer = add_node(mesh, KindNode{producers[below(producers.size())]});
                    const auto reader = add_node(mesh, KindNode{graph::KindOf<action::mesh::Delete>});
                    if (producer == state::Null || reader == state::Null) return false;
                    const auto outputs = created(producer);
                    return attempt(Link{mesh, from, *graph::ResultSocket(r, from), producer, 0u}) && attempt(Link{mesh, producer, *graph::ResultSocket(r, producer), reader, 0u}) &&
                        attempt(Link{mesh, producer, outputs[below(outputs.size())], reader, 1u}) && attempt(SetDisplay{mesh, reader, graph::ResultSocket(r, reader)});
                }
                case WalkStep::AddCapture: {
                    const auto mesh = pick(meshes());
                    const auto from = result_node(nodes_of(mesh));
                    if (from == state::Null) return false;
                    const auto capture = add_node(mesh, KindNode{graph::KindOf<graph::Capture>});
                    const auto position = add_node(mesh, OpNode{"position"});
                    const auto store = add_node(mesh, KindNode{graph::KindOf<graph::StoreNamedAttribute>});
                    if (capture == state::Null || position == state::Null || store == state::Null) return false;
                    return attempt(Link{mesh, from, *graph::ResultSocket(r, from), capture, 0u}) && attempt(Link{mesh, position, graph::InputCountOf(r, position), capture, 1u}) &&
                        attempt(Link{mesh, capture, *graph::ResultSocket(r, capture), store, 0u}) && attempt(Link{mesh, capture, uint16_t(*graph::ResultSocket(r, capture) + 1u), store, 1u}) && attempt(SetDisplay{mesh, store, graph::ResultSocket(r, store)});
                }
                case WalkStep::InsetDrag: {
                    const bool individual = below(2) != 0u, even = below(2) != 0u;
                    return placing_drag(Element::Face, [individual, even](float s) { return action::mesh::Inset{.Thickness = s, .Depth = -s, .Individual = individual, .Even = even}; });
                }
                case WalkStep::PokeDrag: return placing_drag(Element::Face, [](float s) { return action::mesh::Poke{.Offset = s}; });
                case WalkStep::BevelDrag: {
                    const bool vertices = below(2) != 0u;
                    const uint32_t segments = 1u + uint32_t(below(3));
                    return placing_drag(vertices ? Element::Vertex : Element::Edge, [vertices, segments](float s) { return action::mesh::Bevel{.Width = s, .Segments = segments, .Vertices = vertices}; });
                }
                case WalkStep::SolidifyDrag: return placing_drag(Element::Face, [](float s) { return action::mesh::Solidify{.Thickness = s}; });
                case WalkStep::WireframeDrag: return placing_drag(Element::Face, [offset = below(2) ? 0.f : .5f](float s) { return action::mesh::Wireframe{.Thickness = s, .Offset = offset}; });
                case WalkStep::ViewportOperator: {
                    if (select_mesh() == state::Null) return false;
                    f.EnterEdit(std::array{Element::Vertex, Element::Edge, Element::Face}[below(3)]);
                    f.Do(action::selection::SelectAll{});
                    const bool done = [&] {
                        switch (below(4)) {
                            case 0: return attempt(action::mesh::Subdivide{});
                            case 1: return attempt(action::mesh::Extrude{});
                            case 2: return attempt(action::mesh::Delete{action::mesh::DeleteMode::Faces});
                            default: return attempt(action::mesh::Unsubdivide{1u});
                        }
                    }();
                    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
                    return done;
                }
                case WalkStep::EditSelection: {
                    const auto mesh = select_mesh();
                    if (mesh == state::Null) return false;
                    std::vector<state::Entity> selecting;
                    for (const auto node : nodes_of(mesh)) {
                        const auto sockets = graph::SocketsOf(r, node);
                        if (!r.all_of<graph::SubgraphNode>(node) && std::ranges::contains(sockets, true, &graph::Socket::Selection)) selecting.push_back(node);
                    }
                    const auto node = pick(selecting);
                    if (node == state::Null) return false;
                    const auto commit = below(3) != 0u;
                    const auto unchanged = unchanged_since();
                    action::Emit(EditSelection{node, FindActiveEntity(r)});
                    f.P->Frame();
                    if (!messages.empty()) {
                        action::Cancel();
                        f.P->Frame();
                        return refused(unchanged, "rejected");
                    }
                    action::Emit(action::view::SetEditMode{Element::Face});
                    action::Emit(below(2) ? action::selection::Action{action::selection::SelectAll{}} : action::selection::Action{action::selection::DeselectAll{}});
                    f.P->Frame();
                    if (commit) return attempt(FinishSelection{});
                    action::Cancel();
                    f.P->Frame();
                    return refused(unchanged, "cancelled");
                }
                case WalkStep::MakeLinks: {
                    const auto graph = pick(meshes());
                    auto nodes = nodes_of(graph);
                    if (nodes.size() < 2u) return false;
                    // Favor free geometry inputs for Make Links.
                    const auto linked = LinkedInputs(r, graph);
                    auto free = nodes;
                    std::erase_if(free, [&](state::Entity node) {
                        const auto sockets = SocketsFacing(r, graph, node, SocketDirection::In);
                        return std::ranges::contains(linked, node, [](const auto &input) { return std::get<0>(input); }) || std::ranges::none_of(sockets, [](const PageSocket &socket) { return bool(socket.Socket.Types & graph::TypeBit(graph::DataType::Geometry)); });
                    });
                    auto chosen = free.size() >= 2u && below(4) ? free : nodes;
                    std::ranges::shuffle(chosen, rng);
                    chosen.resize(std::min<size_t>(chosen.size(), 3u));
                    if (!attempt(SelectItems{graph, chosen.back(), chosen})) return false;
                    const auto count = f.P->History.Nodes.size();
                    const auto selected = f.P->History.Present;
                    canvas_on(graph);
                    const bool replace = below(2);
                    const auto planned = graph::MakeLinksOf(r, panels.Nodes, replace);
                    if (replace) io.AddKeyEvent(ImGuiMod_Shift, true);
                    press(ImGuiKey_J);
                    io.AddKeyEvent(ImGuiMod_Shift, false);
                    // Reject the entire command for any invalid link, including fields connected to single-value subgraph inputs.
                    const bool rejected = !messages.empty();
                    const bool completed = finish_command(count);
                    // Check all new sources whether Make Links commits one node or reuses a matching state.
                    if (planned.empty() || rejected) {
                        expect(f.P->History.Nodes.size() == count) << at() << "make links recorded a node without a link to make";
                        if (rejected) ++reached["rejected"];
                        return false;
                    }
                    const bool recorded_node = f.P->History.Nodes.size() == count + 1u;
                    expect(recorded_node || (f.P->History.Nodes.size() == count && f.P->History.Present != selected)) << at() << "make links recorded" << f.P->History.Nodes.size() - count << "nodes";
                    const auto &recorded = project::DraftOf(*f.P, *f.P->History.Present).RecordedActions;
                    expect(!recorded_node || recorded.size() == planned.size()) << at() << "make links planned" << planned.size() << "links and recorded" << recorded.size();
                    for (const auto &link : planned) {
                        bool linked = false;
                        graph::ForEachGraphInput(r, graph, [&](state::Entity node, uint16_t, graph::SocketLink from) { linked |= node == link.ToNode && from.FromNode == link.FromNode && from.FromSocket == link.FromSocket; });
                        expect(linked) << at() << "make links left a planned link out";
                    }
                    return completed;
                }
                case WalkStep::AddSearch: {
                    const auto graph = pick(graphs());
                    if (graph == state::Null) return false;
                    const auto count = f.P->History.Nodes.size();
                    canvas_on(graph);
                    io.AddKeyEvent(ImGuiMod_Shift, true);
                    press(ImGuiKey_A);
                    io.AddKeyEvent(ImGuiMod_Shift, false);
                    ui_frame();
                    io.AddInputCharactersUTF8(search_text().c_str());
                    ui_frame();
                    press(ImGuiKey_Enter);
                    press(ImGuiKey_Escape);
                    return finish_command(count);
                }
                case WalkStep::LinkingAdd: {
                    const auto graph = pick(graphs());
                    if (graph == state::Null) return false;
                    const auto count = f.P->History.Nodes.size();
                    canvas_on(graph);
                    const auto boxes = graph::DrawnGeometry(r, panels.Nodes).Nodes;
                    if (boxes.empty()) return finish_command(count);
                    // Drop the wire on empty canvas to open Add with compatible inputs.
                    const auto box = boxes[below(boxes.size())];
                    const auto output = CanvasPoint({box.Max.x - .5f, box.Min.y + 1.5f}), empty = CanvasPoint({box.Max.x + 12.f, box.Max.y + 12.f});
                    io.AddMousePosEvent(output.x, output.y);
                    ui_frame();
                    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
                    ui_frame();
                    io.AddMousePosEvent(empty.x, empty.y);
                    ui_frame();
                    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
                    for (int i = 0; i < 3; ++i) ui_frame();
                    io.AddInputCharactersUTF8(search_text().c_str());
                    ui_frame();
                    press(ImGuiKey_Enter);
                    press(ImGuiKey_Escape);
                    return finish_command(count);
                }
                case WalkStep::Count: break;
            }
            return false;
        }();
        if (done) ++reached[WalkStepNames[size_t(entry)]];
        if (done && keeps_shapes) {
            for (const auto &[mesh, shape] : Live::DrawnShapes(f)) {
                if (const auto before = shapes.find(mesh); before != shapes.end()) expect(shape == before->second) << at() << "changed the shape of mesh" << state::Index(mesh);
            }
        }
    }
    for (const auto rule : WalkRules) expect(reached[rule] > 0u) << "seed" << seed << "never reached" << rule;
    for (const auto name : WalkStepNames) expect(reached[name] > 0u) << "seed" << seed << "never completed" << name;
}

// Preserve the output device across document switches while resetting workspace values.
void TestDocumentSwitch(HistoryFixture &f, HistoryFixture &other) {
    const TestDir dir{"/tmp/mesheditor-scratch/history-switch"}, other_dir{"/tmp/mesheditor-scratch/history-switch-other"}, archives{"/tmp/mesheditor-scratch/history-switch-archive"}, opened{"/tmp/mesheditor-scratch/history-switch-opened"}, next{"/tmp/mesheditor-scratch/history-switch-next"};
    const auto archive = archives.Path / "Scene.actions";
    other.Begin(other_dir.Path);
    const auto viewport = other.AddViewport();
    const auto added = other.P->History.Present.value();
    other.Undo();
    const auto other_workspace = snapshot::SerializeWorkspace(other.R);
    expect(other.P->SaveArchive(archive, project::ArchiveForm::Actions, other_workspace));
    expect(Decompress(archive, opened.Path));

    f.Begin(dir.Path);
    f.MoveCamera(FirstViewport(f.R), {1, 2, 3});
    f.R.replace<ActiveViewport>(state::Document, ActiveViewport{FirstViewport(f.R)});
    f.Do(action::audio::SetOutputDevice{.SampleRate = 96000u});
    expect(f.P->New(next));
    expect(f.Camera(FirstViewport(f.R)) == ViewCameraState{});
    expect(f.R.get<const ActiveViewport>(state::Document) == ActiveViewport{});
    expect(f.R.Resources.get<const AudioOutputConfig>().SampleRate == 96000u);

    f.MoveCamera(FirstViewport(f.R), {1, 2, 3});
    expect(f.AddViewport() == viewport);
    f.MoveCamera(viewport, {4, 5, 6});
    f.Do(action::view::RemoveViewport{viewport});
    expect(f.P->Open(opened));
    expect(f.Camera(FirstViewport(f.R)) == ViewCameraState{});
    f.Navigate(added);
    expect(f.Camera(viewport) == ViewCameraState{});
    expect(f.R.Resources.get<const AudioOutputConfig>().SampleRate == 96000u);

    f.Navigate(0);
    f.AddCube();
    expect(f.R.all_of<primitive::Cube>(viewport));
    snapshot::ApplyWorkspace(f.R, other_workspace);
    expect(!f.R.all_of<ViewCameraState>(viewport));
    expect(snapshot::SerializeWorkspace(f.R) == other_workspace);
    f.Audit();

    // Overwrite four bytes at several offsets in project and action archives, including undecodable logs.
    // Require either a successful audit or a diagnostic with the current document intact.
    const TestDir saved{"/tmp/mesheditor-scratch/history-switch-saved"}, exported{"/tmp/mesheditor-scratch/history-switch-exported"}, undecodable_source{"/tmp/mesheditor-scratch/history-switch-undecodable-source"}, undecodable{"/tmp/mesheditor-scratch/history-switch-undecodable"}, damaged{"/tmp/mesheditor-scratch/history-switch-damaged"};
    other.AddCube();
    expect(other.P->SaveArchive(archives.Path / "Cube.actions", project::ArchiveForm::Actions, other_workspace));
    expect(Decompress(archives.Path / "Cube.actions", exported.Path));
    expect(other.P->SaveAs(saved.Path, other_workspace));
    expect(other.P->History.Begin(undecodable_source.Path, std::vector<std::byte>(8, std::byte{0xff})));
    std::filesystem::create_directories(undecodable.Path);
    std::filesystem::create_directories(damaged.Path);
    expect(other.P->History.WriteActions(undecodable.Path / store::History::ActionsLogName).has_value());
    auto &messages = f.R.Resources.get<action::Errors>().Messages;
    constexpr uint64_t Offsets{8};
    uint32_t copies{};
    using Form = std::tuple<std::filesystem::path, std::filesystem::path, std::filesystem::path>;
    for (const auto &[root, working, saved_file] : std::array<Form, 3>{{{saved.Path, "working", "Saved.project"}, {exported.Path, {}, {}}, {undecodable.Path, {}, {}}}}) {
        for (const auto &file : std::filesystem::recursive_directory_iterator{root}) {
            if (!file.is_regular_file()) continue;
            // Include header words and first-record lengths.
            for (uint64_t i = 0; i < 2 * Offsets; ++i) {
                const auto offset = i < Offsets ? 4 * i : file.file_size() * (i - Offsets) / Offsets;
                if (offset >= file.file_size() && offset) continue;
                const auto copy = damaged.Path / std::to_string(copies++);
                std::filesystem::copy(root, copy, std::filesystem::copy_options::recursive);
                std::fstream{copy / file.path().lexically_relative(root), std::ios::binary | std::ios::in | std::ios::out}.seekp(std::streamoff(offset)).write("\xff\xff\xff\xff", std::streamsize(std::min<uint64_t>(4, file.file_size() - offset)));
                const auto dir = f.P->History.Dir;
                const auto document = f.P->History.MaterializeLive();
                const auto workspace = snapshot::SerializeWorkspace(f.R);
                if (f.P->Open(working.empty() ? copy : copy / working, saved_file.empty() ? saved_file : copy / saved_file)) {
                    f.Audit();
                    continue;
                }
                expect(f.P->History.Dir == dir && f.P->History.MaterializeLive() == document && snapshot::SerializeWorkspace(f.R) == workspace) << file.path().filename().string() << "offset" << offset;
                expect(!messages.empty());
                messages.clear();
                f.Audit();
            }
        }
    }
}

// Compare exported actions followed by per-node stamps and manifest roots.
std::vector<std::byte> RecordedHistory(HistoryFixture &f, auto &&script) {
    const TestDir dir{"/tmp/mesheditor-scratch/history-reset"}, exported{"/tmp/mesheditor-scratch/history-reset-export"};
    f.Begin(dir.Path);
    script(f);
    const auto &history = f.P->History;
    std::filesystem::create_directories(exported.Path);
    expect(f.P->Save());
    expect(history.WriteActions(exported.Path / store::History::ActionsLogName).has_value());
    std::vector<std::byte> bytes;
    for (const auto *name : {store::History::ActionsLogName, history.NodeLog.Name, history.LeafLog.Name}) bytes.append_range(File::Read(exported.Path / name).value());
    for (const auto &node : history.Nodes) {
        bytes.append_range(std::as_bytes(std::span{node.Stamps}));
        bytes.append_range(std::as_bytes(std::span{node.Roots}));
    }
    return bytes;
}

void TestResetRecordsFresh(HistoryFixture &f) {
    const auto script = [](HistoryFixture &h) {
        h.AddCube();
        h.MoveCamera(FirstViewport(h.R), {1, 2, 3});
        h.MoveCamera(h.AddViewport(), {4, 5, 6});
        h.AddEmpty("Thing");
    };
    HistoryFixture fresh;
    const auto expected = RecordedHistory(fresh, script);
    const TestDir larger{"/tmp/mesheditor-scratch/history-reset-larger"};
    f.Begin(larger.Path);
    f.Do(action::io::LoadGltf{RiggedSimple});
    f.MoveCamera(f.AddViewport(), {7, 8, 9});
    expect(RecordedHistory(f, script) == expected);
}

// The new material has the greatest index.
state::Entity AddGraphedMaterial(HistoryFixture &f, action::object::AddMaterial add) {
    f.Do(std::move(add));
    const auto material = std::ranges::max(SortedEntities(f.R.view<const Material>()), {}, [&](state::Entity e) { return f.R.get<const Material>(e).Index; });
    f.Do(action::nodes::AddMaterialGraph{material});
    return material;
}
} // namespace

void TestHistory() {
    HistoryFixture f, other;
    for (const auto phase : {action::Phase::Record, action::Phase::Stage}) {
        Scenario(f, other, phase == action::Phase::Record ? "loop cut gesture" : "staged loop cut gesture", [phase](HistoryFixture &f) {
            const auto cube = f.AddCube();
            f.EnterEdit(Element::Face);
            f.Image();
            const auto hit = RunEditElementPick(f.R, FirstViewport(f.R), Element::Edge, {32, 32});
            expect(hit.has_value());
            const auto before = f.P->History.MaterializeLive();
            const auto nodes = f.P->History.Nodes.size();
            const auto emit = [&](uint32_t cuts) {
                action::Emit(phase, action::view::SetEditMode{Element::Edge}, action::selection::ApplyEditElementClick{false, hit}, action::nodes::AppendSubgraphNode{graph::BuiltinSubgraphId::LoopCut, {{cuts, 0u, 0u, 0u}}});
                action::Emit(action::Phase::Record, action::view::SetEditMode{Element::Vertex}, action::object::Delete{});
                f.P->Frame();
                f.Audit();
            };
            emit(1);
            expect(f.R.get<const EditMode>(state::Document).Value == Element::Edge);
            expect(GetMesh(f.R, cube).VertexCount() == 12u);
            if (phase == action::Phase::Stage) {
                emit(2);
                expect(GetMesh(f.R, cube).VertexCount() == 16u);
                expect(f.P->History.Nodes.size() == nodes);
                action::Cancel();
                f.P->Frame();
                expect(f.P->History.MaterializeLive() == before);
                emit(1);
                action::Commit();
                f.P->Frame();
            }
            expect(f.P->History.Nodes.size() == nodes + 1);
            expect(project::DraftOf(*f.P, *f.P->History.Present).RecordedActions.size() == 3u);
            f.Step(true);
            f.Undo();
            expect(f.P->History.MaterializeLive() == before);
            f.Redo();
            expect(GetMesh(f.R, cube).VertexCount() == 12u);
        });
    }
    Scenario(f, other, "gesture failure and background completion", [](HistoryFixture &f) {
        const auto cube = f.AddCube();
        const auto before = f.P->History.MaterializeLive();
        const auto nodes = f.P->History.Nodes.size();
        action::Emit(action::Phase::Record, action::UpdateOf<&Transform::P>(cube, vec3{1, 0, 0}), action::mesh::Boolean{}, action::object::Delete{});
        f.P->Frame();
        auto &errors = f.R.Resources.get<action::Errors>().Messages;
        expect(errors.size() == 1u);
        errors.clear();
        expect(f.P->History.MaterializeLive() == before);
        expect(f.P->History.Nodes.size() == nodes);
        action::Emit(action::Phase::Record, action::UpdateOf<&Transform::P>(cube, vec3{1, 0, 0}), action::UpdateOf<&Transform::P>(cube, vec3{2, 0, 0}));
        action::Post(action::UpdateOf<&Transform::P>(cube, vec3{3, 0, 0}));
        f.P->Frame();
        expect(f.R.get<const Transform>(cube).P == vec3{3, 0, 0});
        expect(f.P->History.Nodes.size() == nodes + 2);
        f.Audit();
        f.Step(true);
        f.Undo();
        expect(f.R.get<const Transform>(cube).P == vec3{2, 0, 0});
        expect(project::DraftOf(*f.P, *f.P->History.Present).RecordedActions.size() == 2u);
        f.Redo();
    });
    for (const bool orthographic : {false, true}) {
        Scenario(f, other, orthographic ? "orthographic selection replay" : "perspective selection replay", [orthographic](HistoryFixture &f) {
            auto &r = f.R;
            const auto viewport = FirstViewport(r);
            if (orthographic) f.Do(action::view::SetViewCameraLens{viewport, Orthographic{{6.f, 6.f}, std::numeric_limits<float>::infinity(), ViewNearClip}});
            const auto cube = f.AddCube();
            f.AddCube();
            f.Image();
            const auto first = PickObject(r, viewport, {32, 32});
            f.Do(action::selection::Pick{false, first});
            r.Resources.get<FrameState>().DisplayFramebufferScale = {2, 2};
            f.ValidateReplay();
            r.Resources.get<FrameState>().DisplayFramebufferScale = {1, 1};
            f.Image();
            const auto next = PickObject(r, viewport, {32, 32}, true);
            expect(first && next && HitEntity(*first) != HitEntity(*next));
            f.Do(action::selection::Pick{true, next});
            expect(PickObject(r, viewport, {32, 32}, true) == first);
            f.Do(action::selection::DeselectAll{});
            for (const bool through : {false, true}) {
                f.Do(action::UpdateOf<&ViewportDisplay::XRaySolid>(viewport, through));
                f.Do(action::selection::ApplyBoxSelect{{vec2{.45f}, vec2{.55f}}, false});
            }
            const auto box_node = *f.P->History.Present;
            const auto target = f.Camera(viewport).Active.Target;
            f.MoveCamera(viewport, {100, 50, 25});
            auto &draft = project::DraftOf(*f.P, box_node);
            auto &box = std::get<action::selection::ApplyBoxSelect>(std::get<action::selection::Action>(draft.RecordedActions.front()));
            box.Box = {vec2{0}, vec2{1}};
            f.P->RequestRestage();
            f.P->Frame();
            expect(r.all_of<Selected>(cube));
            expect(f.Camera(viewport).Active.Target == vec3{100, 50, 25});
            f.P->CancelGesture();
            f.Do(action::view::SetViewCameraTarget{viewport, target});
            f.Do(action::selection::Select{cube});
            f.EnterEdit(Element::Vertex);
            f.Do(action::selection::ApplyBoxSelect{{vec2{0}, vec2{1}}, false});
            f.Do(action::selection::ApplyEditElementClick{false, RunEditElementPick(r, viewport, Element::Vertex, {32, 32})});
            f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::Wireframe});
            f.MoveCamera(viewport, {100, 50, 25});
        });
    }
    // Scaling the scene and the view together by a power of two leaves the editor image unchanged.
    for (const bool orthographic : {false, true}) {
        Scenario(f, other, orthographic ? "orthographic scale invariance" : "perspective scale invariance", [orthographic](HistoryFixture &f) {
            const auto viewport = FirstViewport(f.R);
            // The grid's line spacing is a world length.
            f.Do(action::UpdateOf<&ViewportDisplay::Overlays, &ViewportOverlays::Grid>(viewport, false));
            if (orthographic) f.Do(action::view::SetViewCameraLens{viewport, Orthographic{{6.f, 6.f}, std::numeric_limits<float>::infinity(), ViewNearClip}});
            const auto empty = *f.P->History.Present;
            std::array<std::vector<std::byte>, 2> unscaled;
            float zoom = 1.f;
            for (const float scale : {1.f, 0x1p-10f, 0x1p10f}) {
                f.Do(action::view::ZoomViewCamera{viewport, scale / zoom});
                zoom = scale;
                for (const float x : {0.f, 1.f}) {
                    f.Add(action::object::AddMeshPrimitive{primitive::Cube{}, std::make_unique<MeshObjectCreateInfo>(MeshObjectCreateInfo{.Transform = {.P = vec3{x, 0, x} * scale, .S = vec3{scale}}})});
                }
                for (const bool edit : {false, true}) {
                    if (edit) f.EnterEdit(Element::Vertex);
                    auto image = f.Image();
                    if (scale == 1.f) unscaled[edit] = std::move(image);
                    else expect(image == unscaled[edit]) << (edit ? "edit" : "object") << "image at scale" << scale;
                }
                f.Navigate(empty);
            }
        });
    }
    // Compare rendering across navigation paths that reuse camera indices and change draw order.
    // Also reuse an identity for an Empty and a bone on different branches with the bone mesh as geometry.
    Scenario(f, other, "paths to one node", [](HistoryFixture &f) {
        auto &r = f.R;
        const auto add_camera = [&] { return f.Add(action::object::AddCamera{std::make_unique<ObjectCreateInfo>()}); };
        add_camera();
        f.Do(action::object::Delete{});
        const auto camera = add_camera();
        f.Do(action::object::DuplicateLinked{});
        const auto linked = FindActiveEntity(r);
        expect(state::Generation(camera) > state::Generation(linked) && r.get<const ObjectGeometry>(camera).Entity == r.get<const ObjectGeometry>(linked).Entity);
        for (const auto e : {camera, linked}) f.Do(action::UpdateOf<&Transform::S>(e, vec3{6.f}));
        f.Do(action::UpdateOf<&Transform::P>(linked, vec3{.3f, .15f, .05f}));
        f.Do(action::UpdateOf<&Transform::R>(linked, AngleAxis(.3f, Normalize(vec3{1, 2, 3}))));
        f.Do(action::selection::Select{camera});
        const auto rig = f.Do(action::io::LoadGltf{RiggedSimple});
        const auto bone = r.get<const ArmatureObject>(*r.view<const ArmatureObject>().begin()).BoneEntities.front();
        const auto bone_mesh = r.get<const ObjectGeometry>(bone).Entity;
        f.Undo();
        auto empty = f.AddEmpty("Empty");
        while (state::Index(empty) < state::Index(bone)) empty = f.AddEmpty("Empty");
        expect(boost::ut::fatal(empty == bone && r.get<const ObjectGeometry>(empty).Entity == bone_mesh));
        const auto branch = *f.P->History.Present;
        for (const auto node : {rig, branch, rig}) f.Navigate(node);
    });
    Scenario(f, other, "restore a faulted material graph", [](HistoryFixture &f) {
        auto &r = f.R;
        f.AddCube();
        const auto material = AddGraphedMaterial(f, {0u});
        // No program transforms a normal from world space to another space.
        const auto turned = f.Append(material, "transformnormal", {Text("fromspace", "world"), Text("tospace", "object")});
        f.Do(action::nodes::Link{material, turned, f.Out(turned), graph::SurfaceNodeOf(r, material), uint16_t(PbrInput::Normal)});
        expect(graph::CookedOf<graph::NodeError>(r, std::array{turned}) != nullptr);
        f.Append(material, "constant");
        f.Undo();
        expect(graph::CookedOf<graph::NodeError>(r, std::array{turned}) != nullptr);
    });
    for (const bool both : {true, false}) {
        Scenario(f, other, both ? "delete nodes that read each other" : "delete a subgraph node that a node reads and feeds", [both](HistoryFixture &f) {
            auto &r = f.R;
            const auto mesh = f.AddGenerated(primitive::Cube{});
            const auto subdivide = graph::KindOf<action::mesh::Subdivide>;
            const auto read = f.Append(mesh, subdivide), unread = f.Append(mesh, subdivide), middle = f.Append(mesh, subdivide), last = f.Append(mesh, subdivide);
            f.Route(mesh, {read, middle, last});
            f.Do(action::nodes::Collapse{mesh, {read, unread}});
            const auto use = NodesWith<graph::SubgraphNode>(r, {mesh}).front();
            const auto subgraph = graph::SubgraphOf(r, use).Entity;
            const auto &ports = r.get<const graph::SubgraphInterface>(subgraph).Ports;
            const auto inner = graph::NodesOf(r, subgraph);
            const auto unread_inner = *std::ranges::find_if(inner, [&](state::Entity node) { return std::ranges::none_of(ports, [&](const graph::SubgraphPort &port) { return port.Source().FromNode == node; }); });
            f.Do(action::nodes::ExposeSocket{subgraph, unread_inner, 0u, {}});
            const auto input = std::ranges::find(r.get<const graph::SubgraphInterface>(subgraph).Ports, graph::SocketDirection::In, &graph::SubgraphPort::Direction)->Id;
            // The subgraph's output does not read its input, so this link closes no cycle.
            f.Do(action::nodes::Link{mesh, middle, f.Out(middle), use, input});
            if (both) {
                f.Do(action::nodes::DeleteNodes{mesh, {use, middle}});
                expect(graph::InputOf(r, last, 0u).FromNode == state::Null);
            } else {
                f.Do(action::nodes::DeleteNodes{mesh, {use}});
                expect(graph::InputOf(r, middle, 0u).FromNode == state::Null && graph::InputOf(r, last, 0u).FromNode == middle);
            }
        });
    }
    // Clearing the geometry reference of a placed object keeps its geometry, which only its placed entities share.
    Scenario(f, other, "clear the geometry of a placed object", [](HistoryFixture &f) {
        auto &r = f.R;
        const auto cube = f.AddCube();
        const auto mesh = r.get<const ObjectGeometry>(cube).Entity;
        f.Instantiate(cube);
        f.Do(action::nodes::AssignReference{{cube, graph::ReferenceKind::Geometry, 0u}, state::Null});
        expect(r.get<const ObjectGeometry>(cube).Entity == mesh && r.view<const graph::GeometryGraph>().size() == 1u);
    });
    // After the Inset changes, the first staged Capture change runs the Inset again and keeps the store at the Capture input before the edit domain derives the Inset's published selection.
    // The second staged change restores that store.
    Scenario(f, other, "restage after a published selection", [](HistoryFixture &f) {
        const auto mesh = f.AddGenerated(primitive::UVSphere{.Slices = 12, .Stacks = 6});
        f.EnterEdit(Element::Face);
        f.Do(action::selection::SelectAll{});
        f.Stage(action::mesh::Inset{});
        f.CommitGesture();
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        const auto sphere = graph::NodesOf(f.R, mesh).front(), inset = graph::NodesOf(f.R, mesh).back();
        const auto subdivide = f.Append(mesh, graph::KindOf<action::mesh::Subdivide>);
        f.Do(action::nodes::Link{mesh, sphere, f.Out(sphere), subdivide, 0u});
        f.Do(action::nodes::Link{mesh, subdivide, f.Out(subdivide), inset, 0u});
        f.Do(action::nodes::Link{mesh, subdivide, uint16_t(f.Out(subdivide) + 1u), inset, 1u});
        const auto capture = f.Append(mesh, graph::KindOf<graph::Capture>);
        f.Do(action::nodes::Link{mesh, inset, f.Out(inset), capture, 0u});
        f.Do(action::nodes::SetDisplay{mesh, capture, graph::ResultSocket(f.R, capture)});
        f.Do(action::UpdateOf<&action::mesh::Inset::Thickness>(inset, .05f));
        for (const auto domain : {AttributeDomain::Face, AttributeDomain::Edge}) f.Stage(action::UpdateOf<&graph::Capture::Domain>(capture, domain));
        f.CommitGesture();
    });
    // Displaying an empty result removes the primitive material that reads UV set 0, so the cylinder stops writing UVs in the same step.
    Scenario(f, other, "display an empty result of a mesh whose material reads UVs", [](HistoryFixture &f) {
        auto &r = f.R;
        const auto mesh = f.AddGenerated(primitive::Cylinder{.Slices = 8});
        const auto material = AddGraphedMaterial(f, {0u, mesh});
        const auto checker = f.Append(material, "checkerboard");
        f.Do(action::nodes::Link{material, checker, f.Out(checker), graph::SurfaceNodeOf(r, material), uint16_t(PbrInput::BaseColor)});
        expect(r.get<const graph::TexcoordWriters>(mesh).All);
        const auto empty = f.Append(mesh, graph::KindOf<action::mesh::Subdivide>);
        f.Do(action::nodes::Link{mesh, graph::NodesOf(r, mesh).front(), 4u, empty, 1u});
        f.Do(action::nodes::SetDisplay{mesh, empty});
        expect(!r.get<const graph::TexcoordWriters>(mesh).All);
        const auto before = r.get<const EvaluatedMesh>(mesh).StoreId;
        f.AddCube();
        expect(r.get<const EvaluatedMesh>(mesh).StoreId == before) << "the next action cooked the mesh again";
    });
    Scenario(f, other, "displace a mesh by a value and by world position", [](HistoryFixture &f) {
        auto &r = f.R;
        const auto cube = f.AddCube();
        const auto mesh = r.get<const ObjectGeometry>(cube).Entity;
        const auto material = AddGraphedMaterial(f, {0u, mesh});
        const auto surface = graph::SurfaceNodeOf(r, material);
        const auto constant = f.Append(material, "constant", {Literal("value", .25f)});
        f.Do(action::nodes::Link{material, constant, f.Out(constant), surface, uint16_t(PbrInput::Displacement)});
        expect(r.all_of<PosedLayout>(mesh));
        f.Do(action::object::DuplicateLinked{});
        f.Do(action::UpdateOf<&Transform::P>(FindActiveEntity(r), vec3{3, 0, 0}));
        expect(r.get<const BoundsRun>(mesh).Entries.Count == 1u);
        const auto position = f.Append(material, "position", {Text("space", "world")});
        f.Do(action::nodes::Link{material, position, f.Out(position), surface, uint16_t(PbrInput::Displacement)});
        expect(r.get<const BoundsRun>(mesh).Entries.Count == 2u);
        f.EnterEdit(Element::Face);
        expect(!r.all_of<PosedLayout>(mesh));
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        f.Do(action::nodes::Unlink{material, surface, uint16_t(PbrInput::Displacement)});
        expect(!r.all_of<PosedLayout>(mesh));
    });
    // The value block of every graph that uses a subgraph copies its values, also those of ops that reach no output.
    for (const bool shades : {true, false}) {
        Scenario(f, other, shades ? "edit the values of a subgraph in a material" : "edit the values of a subgraph in a mesh graph", [shades](HistoryFixture &f) {
            auto &r = f.R;
            const auto graph = shades ? AddGraphedMaterial(f, {0u, r.get<const ObjectGeometry>(f.AddCube()).Entity}) : f.AddGenerated(primitive::Cube{});
            const auto op = f.Append(graph, "add", {Literal("in1", .5f), Literal("in2", .25f)});
            f.Do(action::nodes::Collapse{graph, {op}});
            const auto subgraph = graph::GraphOf(r, op);
            f.Do(action::nodes::ExposeSocket{subgraph, op, f.OpSocket(op, "in1"), "Value"});
            const auto port = r.get<const graph::SubgraphInterface>(subgraph).Ports.back().Id;
            const auto edit = [&](float v) {
                f.Do(action::nodes::SetPortValue{subgraph, port, {std::bit_cast<uint32_t>(v)}});
                for (const auto *input : {"in1", "in2"}) SetLiteral(f, op, input, v);
            };
            edit(1.f);
            if (!shades) return;
            // Values also follow when the only surface link has a type that the input does not take.
            const auto constant = f.Append(graph, "constant", {Literal("value", vec2{1, 2})});
            f.Do(action::nodes::Link{graph, constant, f.Out(constant), graph::SurfaceNodeOf(r, graph), uint16_t(PbrInput::Displacement)});
            edit(2.f);
        });
    }
    // Nodes inside a built-in subgraph have entities of their own registry, which can equal document entities.
    Scenario(f, other, "regroup nodes that share entities with a built-in subgraph", [](HistoryFixture &f) {
        auto &r = f.R;
        const auto mesh = f.AddGenerated(primitive::Cube{});
        const auto source = graph::NodesOf(r, mesh).front();
        f.Do(action::nodes::AddNode{mesh, action::nodes::BuiltinSubgraphNode{graph::BuiltinSubgraphId::Symmetrize}});
        const auto use = graph::NodesOf(r, mesh).back();
        const auto &ports = graph::InterfaceOf(r, use)->Ports;
        f.Do(action::nodes::Link{mesh, source, f.Out(source), use, ports.front().Id});
        f.Do(action::nodes::SetDisplay{mesh, use, ports.back().Id});
        const auto inner = graph::SubgraphOf(r, use);
        const auto shared = graph::NodesOf(*inner.Registry, inner.Entity);
        const auto other = f.AddGenerated(primitive::Cube{});
        auto node = graph::NodesOf(r, other).front();
        for (uint32_t i = 0; i < 256u && !std::ranges::contains(shared, node); ++i) node = f.Append(other, graph::KindOf<primitive::Cube>);
        expect(boost::ut::fatal(std::ranges::contains(shared, node)));
        const auto paths = r.get<const graph::CookPlan>(mesh).Paths;
        const auto tip = r.get<const EvaluatedMesh>(mesh).Tip;
        const auto unchanged = [&] {
            expect(r.get<const graph::CookPlan>(mesh).Paths == paths);
            expect(r.get<const EvaluatedMesh>(mesh).Tip == tip);
        };
        f.Do(action::nodes::Collapse{other, {node}});
        unchanged();
        const auto group = r.get<const graph::GraphActive>(other).Item;
        f.Do(action::nodes::DuplicateNodes{other, {group}});
        f.Do(action::nodes::MakeUnique{group});
        unchanged();
        f.Do(action::nodes::Expand{group});
        unchanged();
        f.Append(mesh, graph::KindOf<primitive::Cube>);
    });
    // UsdUVTexture has two versions with equal inputs and different sets of several outputs. A new op resolves to the default version.
    Scenario(f, other, "add a UsdUVTexture op", [](HistoryFixture &f) {
        auto &r = f.R;
        const auto mesh = r.get<const ObjectGeometry>(f.AddCube()).Entity;
        const auto material = AddGraphedMaterial(f, {0u, mesh});
        const auto texture = f.Append(material, "UsdUVTexture");
        f.Do(action::nodes::Link{material, texture, f.Out(texture), graph::SurfaceNodeOf(r, material), uint16_t(PbrInput::Roughness)});
        const auto plan = graph::Compile(r, material);
        const auto n = graph::IndexOf(plan, texture);
        expect(boost::ut::fatal(n != graph::NoNode));
        const auto &lib = mx::Libraries();
        const auto declaration = graph::LayoutOf(r, plan).Nodes[n].Declaration;
        expect(declaration && lib.Declarations[*declaration].Name == "ND_UsdUVTexture_23");
    });
    boost::ut::test("every op that stores an output type lists one") = [] {
        for (const auto &node : mx::Libraries().DeclarationsByNode | std::views::keys) {
            const auto *definition = graph::DefinitionOf(node);
            expect(!definition || !definition->StoresOutput || !definition->OutputTypes.empty()) << node;
        }
    };
    for (auto seed = WalkSeeds[0]; seed <= WalkSeeds[1]; ++seed) {
        Scenario(f, other, std::format("random history walk {}", seed), [seed](HistoryFixture &f) { RandomHistoryWalk(f, seed, 1200u); });
    }
    boost::ut::test("switching documents") = [&] { TestDocumentSwitch(f, other); };
    boost::ut::test("reset records like a fresh engine") = [&] { TestResetRecordsFresh(f); };
}
