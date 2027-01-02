#include "GraphFixture.h"
#include "audio/AudioOutputConfig.h"
#include "audio/AudioQueries.h"
#include "audio/ModalModelFile.h"
#include "audio/RealImpact.h"
#include "audio/RealImpactComponents.h"
#include "audio/SoundVertices.h"
#include "editor/AudioExcitation.h"
#include "editor/AudioIntegration.h"
#include "editor/AudioJobs.h"
#include "image/ImageEncode.h"
#include "npy.h"
#include "project/Assets.h"
#include "render/MaterialComponents.h"
#include "scene/Collections.h"
#include "selection/SelectionState.h"
#include "viewport/FrameState.h"
#include "viewport/SurfaceFrame.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/ViewportScene.h"
#include <fstream>

#include <imgui_internal.h>
#include <random>

using boost::ut::expect;

namespace {
// The vertices that the sounds of an object name.
struct SoundPoints {
    std::vector<uint32_t> Samples, Modes, Impacts;
    bool operator==(const SoundPoints &) const = default;
};
struct HistoryFixture : GraphFixture {
    // Exclude the first viewport panel during rendering because the fixture controls its image size.
    state::Entity AddViewport() {
        const auto viewport = Created<ViewportScene>(action::view::AddViewport{});
        const bool sized = ::Render && viewport == FirstViewport(R);
        [&]<typename... Cs>(TypeList<Cs...>) { (expect((std::same_as<Cs, ViewportPanel> && sized) || R.get<const Cs>(viewport) == ViewDefault<Cs>()), ...); }(ViewValues{});
        return viewport;
    }
    state::Entity AddScene(std::string name) { return Created<Scene>(action::scene::Add{std::move(name)}); }
    void ShowScene(state::Entity scene) { Do(action::view::SetViewportScene{FirstViewport(R), scene}); }
    // Start a solve without the step check, whose revert would cancel it.
    void StartModalSolve(state::Entity object) {
        project::Do(*P, action::MakeAction(action::audio::StartModalSolve{object}));
        expect(HasPendingModalSolves(R));
    }
    // Return the first viewport's image while the viewport `acting` is the active one.
    std::vector<std::byte> ImageWhileActing(state::Entity acting) {
        R.edit<WorkspaceFocus>(state::Document).Viewport = acting;
        P->Frame();
        return ::Render ? Image() : std::vector<std::byte>{};
    }
    void ExpectTransformTarget(state::Entity scene) {
        ShowScene(scene);
        expect(R.get<const SelectionFlags>(state::Document).HasTransformTarget) << GetName(R, scene);
    }
    void DeleteVertex(state::Entity mesh, uint32_t vertex) {
        EnterEdit(Element::Vertex);
        Do(action::selection::ApplyEditElementClick{false, ElementHit{mesh, vertex}});
        Do(action::mesh::Delete{action::mesh::DeleteMode::Vertices});
    }
    void AssignSamples(std::vector<uint32_t> vertices, state::Entity object) {
        Do(action::audio::AssignVertexSamples{std::move(vertices), std::make_unique<SampleClip>(Fixtures / "AudioSamples/Tap.flac"), object});
    }
    void Strike(state::Entity object, std::initializer_list<uint32_t> vertices) {
        for (const auto vertex : vertices) Do(action::audio::StartExcite{vertex, object});
        Do(action::audio::StopExcite{object});
    }
    SoundPoints SoundsOf(state::Entity object) const {
        SoundPoints points;
        if (const auto *samples = R.try_get<const VertexSamples>(object)) points.Samples.assign_range(std::views::keys(samples->Clips));
        if (const auto *modes = R.try_get<const ModalModes>(object)) points.Modes = modes->Vertices;
        if (const auto *impacts = R.try_get<const RealImpactVertices>(object)) points.Impacts = impacts->Vertices;
        return points;
    }
    void AddModes(state::Entity object, std::vector<uint32_t> vertices) {
        ModalModes modes;
        modes.Freqs = {440};
        modes.T60s = {1};
        modes.Shapes.assign(vertices.size(), {{1, 0, 0}});
        modes.Positions.assign(vertices.size(), {-1, -1, -1});
        modes.Vertices = std::move(vertices);
        R.emplace<ModalModes>(object, modes);
        Commit("Add modes");
    }
    state::Entity AddGraphedMaterial(state::Entity mesh) {
        const auto material = Created<Material>(action::object::AddMaterial{0u, mesh});
        Do(action::nodes::AddMaterialGraph{material});
        return material;
    }
    auto AddDisplacedSurface(state::Entity mesh) {
        const auto material = AddGraphedMaterial(mesh);
        const auto source = R.get<const graph::GeometryGraph>(mesh).DisplayNode;
        const auto sub = Append(mesh, graph::KindOf<graph::SubdivisionSurface>);
        Route(mesh, {source, sub});
        return std::pair{material, sub};
    }
    const SurfaceFrame &DisplacedFrame(state::Entity mesh, bool sampled) {
        const auto &frame = R.get<const Viewport>(FirstViewport(R)).Surfaces;
        expect(boost::ut::fatal(frame && !frame->Fixed));
        expect(bool(frame->Draws.at(mesh).Sites.Count) == sampled && bool(frame->Output.Offsets.UsedSize) == sampled);
        return *frame;
    }
    state::Entity ConstantHeight(state::Entity material, float value) {
        const auto height = Append(material, "constant", {Literal("value", value)});
        LinkInput(*this, material, height, PbrInput::Displacement);
        return height;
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
            expect(!definition || !definition->StoresOutput || !definition->OutputTypes.empty()) << node;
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
        std::vector<std::string_view> found{"texcoord"};
        for (const auto node : GeometryOps()) {
            const auto &declarations = lib.DeclarationsByNode.find(node)->second;
            if (std::ranges::any_of(declarations, [&](uint32_t d) { return std::ranges::any_of(lib.Declarations[d].Inputs, defaults_texcoord); })) found.push_back(node);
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
        f.EditAll(element);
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
                case WalkStep::LoadRig: return r.view<const ArmatureObject>().size() < 2u && attempt(action::io::LoadGltf{SampleModels / "CesiumMan/glTF-Binary/CesiumMan.glb"});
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
                    f.EditAll(std::array{Element::Vertex, Element::Edge, Element::Face}[below(3)]);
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
    f.R.replace<WorkspaceFocus>(state::Document, WorkspaceFocus{FirstViewport(f.R)});
    f.Do(action::audio::SetOutputDevice{.SampleRate = 96000u});
    expect(f.P->New(next));
    expect(f.Camera(FirstViewport(f.R)) == ViewCameraState{});
    expect(f.R.get<const WorkspaceFocus>(state::Document) == WorkspaceFocus{});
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
                action::Post(action::view::PinObject{cube});
                emit(2);
                expect(f.R.get<const WorkspaceFocus>(state::Document).PinnedObject == cube);
                expect(GetMesh(f.R, cube).VertexCount() == 16u);
                expect(f.P->History.Nodes.size() == nodes);
                action::Cancel();
                action::Post(action::view::PinObject{state::Null});
                f.P->Frame();
                expect(f.R.get<const WorkspaceFocus>(state::Document).PinnedObject == state::Null);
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
        const auto linked = f.Add(action::object::DuplicateLinked{});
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
        f.Do(action::view::PinObject{empty});
        using Eye = action::scene::SetViewportVisibility;
        const auto branch = f.Do(Eye{Eye::Hide, empty});
        for (const auto node : {rig, branch, rig}) f.Navigate(node);
        expect(r.get<const WorkspaceFocus>(state::Document).PinnedObject == state::Null);
        expect(!r.get<const ViewportFilters>(FrameScene(r)).HiddenObjects.contains(bone));
    });
    Scenario(f, other, "deleting a subgraph breaks the feedback link", [](HistoryFixture &f) {
        using namespace action::nodes;
        auto &r = f.R;
        const auto mesh = f.AddGenerated(primitive::Cube{});
        const auto subdivide = [&] { return f.Append(mesh, graph::KindOf<action::mesh::Subdivide>); };
        const auto read = subdivide(), unread = subdivide(), middle = subdivide(), last = subdivide();
        f.Route(mesh, {read, middle, last});
        f.Do(Collapse{mesh, {read, unread}});
        const auto use = graph::ActiveNodeOf(r, mesh);
        const auto subgraph = graph::GraphOf(r, unread);
        // The subgraph's output does not read its input, so this link closes no cycle.
        f.Do(ExposeSocket{subgraph, unread, 0u, {}});
        const auto input = r.get<const graph::SubgraphInterface>(subgraph).Ports.back().Id;
        f.Do(Link{mesh, middle, f.Out(middle), use, input});
        f.Do(DeleteNodes{mesh, {use, middle}});
        expect(graph::InputOf(r, last, 0u).FromNode == state::Null);
        f.Undo();
        f.Do(DeleteNodes{mesh, {use}});
        expect(graph::InputOf(r, middle, 0u).FromNode == state::Null && graph::InputOf(r, last, 0u).FromNode == middle);
    });
    // After the Inset changes, the first staged Capture change runs the Inset again and keeps the store at the Capture input before the edit domain derives the Inset's published selection.
    // The second staged change restores that store.
    Scenario(f, other, "restage after a published selection", [](HistoryFixture &f) {
        const auto mesh = f.AddGenerated(primitive::UVSphere{.Slices = 12, .Stacks = 6});
        f.EditAll(Element::Face);
        f.Gesture(action::mesh::Inset{});
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        const auto sphere = graph::NodesOf(f.R, mesh).front(), inset = graph::NodesOf(f.R, mesh).back();
        const auto subdivide = f.Append(mesh, graph::KindOf<action::mesh::Subdivide>, {From(0u, sphere)});
        f.Do(action::nodes::Link{mesh, subdivide, f.Out(subdivide), inset, 0u});
        f.Do(action::nodes::Link{mesh, subdivide, uint16_t(f.Out(subdivide) + 1u), inset, 1u});
        const auto capture = f.Append(mesh, graph::KindOf<graph::Capture>, {From(0u, inset)});
        f.Do(action::nodes::SetDisplay{mesh, capture, graph::ResultSocket(f.R, capture)});
        f.Do(action::UpdateOf<&action::mesh::Inset::Thickness>(inset, .05f));
        const auto capture_on = [&](AttributeDomain domain) { return action::UpdateOf<&graph::Capture::Domain>(capture, domain); };
        f.Gesture(capture_on(AttributeDomain::Face), capture_on(AttributeDomain::Edge));
    });
    Scenario(f, other, "restage after a preview that leaves nothing selected", [](HistoryFixture &f) {
        using action::mesh::Delete, action::mesh::DeleteMode, action::mesh::CycleCornerAttribute;
        auto mesh = GetMeshEntity(f.R, f.AddCube());
        // The last preview must have the result of the action alone.
        const auto expect_last = [&](auto first, auto last, const char *name) {
            const auto start = *f.P->History.Present;
            f.Gesture(first, last);
            const auto staged = f.Shaped(mesh);
            const auto nodes = graph::NodesOf(f.R, mesh).size();
            f.Navigate(start);
            f.Do(last);
            expect(f.Shaped(mesh) == staged && graph::NodesOf(f.R, mesh).size() == nodes) << name;
        };
        f.EnterEdit(Element::Vertex);
        f.Do(action::selection::ApplyEditElementClick{false, ElementHit{mesh, 0u}});
        expect_last(Delete{DeleteMode::Vertices}, Delete{DeleteMode::OnlyEdgesAndFaces}, "delete");
        // The plane passes outside the box, then through it.
        f.EditAll(Element::Face);
        const auto cut = [](float height) { return action::nodes::AppendSubgraphNode{graph::BuiltinSubgraphId::BisectFill, {{0u, 0u, std::bit_cast<uint32_t>(height), 0u}, {0u, 0u, std::bit_cast<uint32_t>(1.f), 0u}}}; };
        expect_last(cut(-5.f), cut(0.f), "cut below");
        f.Undo();
        expect_last(cut(5.f), cut(0.f), "cut above");
        // The quad has texture coordinates and no colors.
        MeshSource quad{.Data = MeshData{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, {{0u, 1u, 2u, 3u}}}};
        quad.Attrs.Custom.push_back(TexcoordAttribute("st", std::array{vec2{0, 0}, vec2{1, 0}, vec2{1, 1}, vec2{0, 1}}));
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        mesh = f.AddSourced(std::move(quad)).first;
        f.EditAll(Element::Face);
        expect_last(CycleCornerAttribute{}, CycleCornerAttribute{.Attribute = action::mesh::CornerAttribute::Colors}, "cycle");
    });
    Scenario(f, other, "restoring an edit selection of another scene", [](HistoryFixture &f) {
        f.AddCube();
        f.EnterEdit(Element::Face);
        f.ShowScene(f.AddScene("Other"));
        f.Do(action::view::SetEditMode{Element::Edge});
        f.AddEmpty("Empty");
        f.Undo();
        f.Redo();
    });
    // Mode changes cover the selected meshes of scenes that are not shown, including one that objects of two scenes draw.
    for (const bool editing : {true, false}) {
        Scenario(f, other, std::format("{} while another scene is shown", editing ? "changing element mode" : "entering Edit mode"), [editing](HistoryFixture &f) {
            const auto first = FrameScene(f.R);
            const auto cube = f.AddCube();
            f.Do(action::object::DuplicateLinked{});
            const auto second = f.AddScene("Second");
            f.Do(action::scene::LinkSelected{second});
            f.Do(action::scene::UnlinkSelected{first});
            f.Do(action::selection::ExtendActive{cube});
            if (editing) f.EnterEdit(Element::Face);
            f.ShowScene(f.AddScene("Empty"));
            f.Do(action::view::SetEditMode{Element::Edge});
            if (!editing) f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
            for (const auto scene : {first, second}) f.ExpectTransformTarget(scene);
        });
    }
    // Bone editing in the acting scene still leaves the other scene in mesh Edit mode.
    Scenario(f, other, "entering bone Edit mode beside a selected mesh of another scene", [](HistoryFixture &f) {
        f.Do(action::io::LoadGltf{RiggedSimple});
        const auto rigged = FrameScene(f.R), scene = f.AddScene("Other");
        f.ShowScene(scene);
        f.AddCube();
        f.ShowScene(rigged);
        f.Do(action::selection::ExtendActive{*f.R.view<const ArmatureObject>().begin()});
        f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
        expect(IsBoneEditMode(f.R));
        f.ExpectTransformTarget(scene);
    });
    // Edit mode does not take volumes, whichever scene shows them.
    Scenario(f, other, "entering Edit mode beside a volume of another scene", [](HistoryFixture &f) {
        const auto mesh = f.AddGenerated(primitive::Cube{});
        f.AppendShown(mesh, graph::KindOf<graph::MeshToVolume>, {Set<&graph::MeshToVolume::Type>(graph::VolumeType::LevelSet), Set<&graph::MeshToVolume::VoxelSize>(.25f)});
        f.ShowScene(f.AddScene("Other"));
        f.AddCube();
        f.EnterEdit(Element::Vertex);
        expect(f.R.get<const Interaction>(state::Document).Mode == InteractionMode::Edit && !f.R.all_of<MeshElementSelection>(mesh));
    });
    // Finishing a node's selection edit restores the prior element mode, which the other selected meshes keep throughout.
    Scenario(f, other, "element mode of a node's selection edit", [](HistoryFixture &f) {
        const auto cube = f.AddCube();
        const auto mesh = f.AddGenerated(primitive::Cube{});
        const auto inset = f.AppendShown(mesh, graph::KindOf<action::mesh::Inset>);
        f.Do(action::selection::ExtendActive{cube});
        f.EnterEdit(Element::Face);
        f.Emit(action::nodes::EditSelection{inset, f.Object(mesh), f.R.get<const graph::GeometryGraph>(mesh).DisplayPath});
        f.Emit(action::view::SetEditMode{Element::Edge});
        f.Do(action::nodes::FinishSelection{});
        expect(f.R.get<const EditMode>(state::Document).Value == Element::Face);
    });
    // The viewport's image follows the scene it shows from the action that changes it.
    Scenario(f, other, "showing a scene with an edit selection", [](HistoryFixture &f) {
        const auto scene = FrameScene(f.R);
        f.AddCube();
        f.EnterEdit(Element::Face);
        f.ShowScene(f.AddScene("Other"));
        f.ShowScene(scene);
    });
    // Removing the acting viewport leaves one that shows another scene.
    Scenario(f, other, "removing a viewport beside a scene with an edit selection", [](HistoryFixture &f) {
        const auto viewport = FirstViewport(f.R);
        f.AddCube();
        f.EnterEdit(Element::Face);
        f.AddViewport();
        f.ShowScene(f.AddScene("Other"));
        f.Do(action::view::RemoveViewport{viewport});
    });
    // A mesh selected in Edit mode holds an element selection from that action on, whichever scene it is in.
    Scenario(f, other, "selecting meshes in Edit mode", [](HistoryFixture &f) {
        const auto scene = FrameScene(f.R), added = f.AddScene("Other");
        f.ShowScene(added);
        const auto elsewhere = f.AddCube();
        f.ShowScene(scene);
        const auto beside = f.AddCube();
        f.AddCube();
        f.EnterEdit(Element::Face);
        for (const auto object : {beside, elsewhere}) f.Do(action::selection::ExtendActive{object});
        f.ExpectTransformTarget(added);
    });
    // A mesh without elements of the element mode is selected in full once it has some.
    Scenario(f, other, "element modes of a selected point cloud", [](HistoryFixture &f) {
        const auto points = f.AddGenerated(primitive::Points{});
        const auto cube = f.AddCube();
        for (const auto selected : {f.Object(points), cube}) f.Do(action::selection::ExtendActive{selected});
        f.Do(action::view::SetEditMode{Element::Face});
        f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
        f.Do(action::view::SetEditMode{Element::Vertex});
        f.Do(action::selection::ApplyEditElementClick{false, ElementHit{points, 2u}});
        for (const auto element : {Element::Edge, Element::Vertex}) f.Do(action::view::SetEditMode{element});
    });
    Scenario(f, other, "gaining elements of the element mode in Edit mode", [](HistoryFixture &f) {
        const auto mesh = f.AddGenerated(primitive::Cube{});
        f.AppendShown(mesh, graph::KindOf<graph::MeshToPoints>);
        const auto cube = f.AddCube();
        for (const auto object : {f.Object(mesh), cube}) f.Do(action::selection::ExtendActive{object});
        f.Do(action::view::SetEditMode{Element::Face});
        f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
        f.Do(action::nodes::SetDisplay{mesh, f.Node(mesh, 0u)});
    });
    // A node's selection edit leaves the mesh's own selection alone until it ends.
    Scenario(f, other, "gaining elements of the element mode from a node's selection edit", [](HistoryFixture &f) {
        const auto mesh = f.AddGenerated(primitive::Cube{});
        const auto removal = f.AppendShown(mesh, graph::KindOf<action::mesh::Delete>);
        f.EnterEdit(Element::Face);
        expect(!f.R.all_of<MeshElementSelection>(mesh));
        f.Emit(action::nodes::EditSelection{removal, f.Object(mesh), f.R.get<const graph::GeometryGraph>(mesh).DisplayPath});
        f.Emit(action::selection::ApplyEditElementClick{false, ElementHit{f.R.get<const graph::SelectionEditing>(state::Document).Mesh, 0u}});
        f.Do(action::nodes::FinishSelection{});
        expect(f.R.get<const EditMode>(state::Document).Value == Element::Face);
    });
    Scenario(f, other, "taking another mesh in Edit mode", [](HistoryFixture &f) {
        const auto unselected = f.AddCube(), object = f.AddCube();
        f.EnterEdit(Element::Face);
        f.Do(action::nodes::AssignReference{{object, graph::ReferenceKind::Geometry, 0u}, unselected});
    });
    // A viewport draws the edit selection and normals of its scene, whichever viewport acts.
    Scenario(f, other, "edit overlay of a scene that is shown beside the acting one", [](HistoryFixture &f) {
        const auto first = FirstViewport(f.R), viewport = f.AddViewport(), scene = FrameScene(f.R);
        f.R.patch<ViewportDisplay>(first, [](auto &display) { display.Selection.FaceNormals = true; });
        f.AddCube();
        f.EnterEdit(Element::Face);
        const auto added = f.AddScene("Other");
        f.Do(action::view::SetViewportScene{viewport, added});
        const auto acting = f.ImageWhileActing(first), beside = f.ImageWhileActing(viewport);
        expect(acting == beside);
        // The first viewport returns to its scene while the other one acts.
        (void)f.ImageWhileActing(first);
        f.ShowScene(added);
        (void)f.ImageWhileActing(viewport);
        f.ShowScene(scene);
        if (Render) expect(f.Image() == acting);
    });
    // Only the acting scene's object is drawn as edited. The other scene's draws as a linked duplicate does in one scene.
    Scenario(f, other, "a mesh that selected objects of two shown scenes draw", [](HistoryFixture &f) {
        const auto first = FirstViewport(f.R), viewport = f.AddViewport(), scene = FrameScene(f.R);
        const auto cube = f.AddCube(), mesh = GetMeshEntity(f.R, cube);
        const auto duplicate = f.Add(action::object::DuplicateLinked{});
        f.Do(action::UpdateOf<&Transform::P>(duplicate, vec3{1000, 0, 0}));
        const auto extend = [&] {
            for (const auto object : {cube, duplicate}) f.Do(action::selection::ExtendActive{object});
        };
        extend();
        f.EnterEdit(Element::Face);
        const auto linked = f.ImageWhileActing(first);
        const auto second = f.AddScene("Second");
        f.Do(action::selection::Pick{false, ObjectHit{{duplicate}}});
        f.Do(action::scene::LinkSelected{second});
        f.Do(action::scene::UnlinkSelected{scene});
        extend();
        f.Do(action::view::SetViewportScene{viewport, second});
        const auto &primaries = f.R.get<const EditPrimaries>(state::Document);
        const auto beside = f.ImageWhileActing(viewport);
        expect(primaries.Drawn.at(mesh) == duplicate && primaries.Transformable.at(mesh) == duplicate);
        const auto edited = f.ImageWhileActing(first);
        expect(primaries.Drawn.at(mesh) == cube && primaries.Transformable.at(mesh) == cube);
        expect(beside == linked);
        if (Render) {
            expect(beside != edited);
            // Center both linked objects in their own views. Face picks on the shaded preview must follow the editable cage.
            f.R.replace<ViewportPanel>(viewport, ViewportPanel{.Extent = {64, 64}});
            f.Do(action::UpdateOf<&Transform::P>(duplicate, vec3{}));
            const auto sub = f.AppendShown(mesh, graph::KindOf<graph::SubdivisionSurface>);
            for (const auto level : {1u, graph::SubdivisionSurface::Auto}) {
                f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(sub, level));
                for (const auto vp : {viewport, first}) {
                    (void)f.ImageWhileActing(vp);
                    const auto hit = RunEditElementPick(f.R, vp, Element::Face, {32, 32});
                    expect(hit && hit->MeshEntity == mesh);
                }
            }
        }
        (void)f.ImageWhileActing(viewport);
        f.Do(action::view::SetEditMode{Element::Edge});
    });
    Scenario(f, other, "a mesh that only the second viewport's scene holds", [](HistoryFixture &f) {
        const auto viewport = f.AddViewport(), added = f.AddScene("Other");
        f.Do(action::view::SetViewportScene{viewport, added});
        (void)f.ImageWhileActing(viewport);
        f.AddCube();
        f.EnterEdit(Element::Edge);
    });
    // Excite mode replaces the element selections until it ends.
    Scenario(f, other, "leaving Excite mode after a restore", [](HistoryFixture &f) {
        const auto cube = f.AddCube();
        f.AddModes(cube, {0});
        f.EnterEdit(Element::Vertex);
        f.Do(action::selection::ApplyEditElementClick{false, ElementHit{GetMeshEntity(f.R, cube), 2u}});
        const auto before = f.P->History.MaterializeLive();
        const auto excite = f.Do(action::view::SetInteractionMode{InteractionMode::Excite});
        const auto leave = [&](const char *when) {
            f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
            expect(f.P->History.MaterializeLive() == before) << when;
        };
        leave("directly");
        f.Navigate(excite);
        leave("after a restore");
        f.Navigate(excite);
        const TestDir away{"/tmp/mesheditor-scratch/excite-away"};
        f.Reopen(away.Path);
        leave("after reopening");
    });
    Scenario(f, other, "leaving Excite mode on meshes without element selections", [](HistoryFixture &f) {
        const auto cube = f.AddCube(), added = f.AddCube();
        f.AddModes(cube, {0, 3});
        const auto before = f.P->History.MaterializeLive();
        f.Do(action::view::SetInteractionMode{InteractionMode::Excite});
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        expect(f.P->History.MaterializeLive() == before);
        // The second mesh gets sound vertices while the mode is on.
        f.Do(action::view::SetInteractionMode{InteractionMode::Excite});
        f.AddModes(added, {1});
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        for (const auto object : {cube, added}) expect(f.Store().GetSelectedElements(*DrawnStoreId(f.R, GetMeshEntity(f.R, object)), Element::Vertex).Count() == 0u);
    });
    // The vertex that audio strikes is not the active element of the edit selection.
    Scenario(f, other, "striking a mesh with an active face", [](HistoryFixture &f) {
        const auto cube = f.AddCube(), mesh = GetMeshEntity(f.R, cube);
        f.EnterEdit(Element::Face);
        f.Do(action::selection::ApplyEditElementClick{false, ElementHit{mesh, 4u}});
        const auto expect_active = [&](const char *when) {
            const auto *active = f.R.try_get<const MeshActiveElement>(mesh);
            expect(active && active->Handle == 4u) << when;
        };
        f.AddModes(cube, {0, 3, 4});
        const auto struck = [&] { return ActiveMeshVertex(f.R, mesh); };
        const auto edit = [&](const char *when) {
            f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
            expect_active(when);
            f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        };
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        expect(struck() == InvalidOffset);
        f.Do(action::audio::SetExciteVertex{3u, cube});
        expect(struck() == 3u);
        edit("after choosing a vertex");
        f.Strike(cube, {0u});
        expect(struck() == 0u);
        edit("after a strike");
        // In Excite mode the view turns to the chosen vertex, not to the face with its handle.
        const auto viewport = FirstViewport(f.R);
        f.Do(action::view::SetInteractionMode{InteractionMode::Excite});
        f.R.replace<OrbitToActive>(viewport, OrbitToActive{true});
        f.Do(action::audio::SetExciteVertex{3u, cube});
        f.R.replace<OrbitToActive>(viewport, OrbitToActive{false});
        const auto id = *DrawnStoreId(f.R, mesh);
        expect(f.Store().Render().MeshRecords.Get({id, 1u})[0].Display.ActiveVertex == 3u);
        auto camera = f.Camera(viewport).Active;
        while (camera.Tick()) {}
        expect(numeric::Length(camera.Orientation * vec3{0, 0, 1} - numeric::Normalize(test::Position(Mesh{f.Store(), id}, he::VH{3u}) - camera.Target)) < 1e-3f);
        f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
        expect_active("after Excite mode");
        // The picked vertex is struck, or the one chosen from the selection.
        f.Do(action::view::SetEditMode{Element::Vertex});
        for (const auto vertex : {4u, 0u}) f.Do(action::selection::ApplyEditElementClick{vertex == 0u, ElementHit{mesh, vertex}});
        expect(struck() == 0u);
        f.Do(action::audio::SetExciteVertex{4u, cube});
        expect(struck() == 4u);
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        expect(struck() == 4u);
    });
    // Vertex handles and ordinals differ in a mesh with a deleted vertex.
    const TestDir sounds{"/tmp/mesheditor-scratch/sound-vertices"};
    Scenario(f, other, "sound vertices of a mesh with a deleted vertex", [&](HistoryFixture &f) {
        auto &r = f.R;
        const auto [mesh, object] = f.AddSourced({.Data = MeshData{
                                                      {{4, 0, 0}, {-1, -.7f, -.4f}, {1, -.7f, -.4f}, {-1, .7f, -.4f}, {1, .7f, -.4f}, {-1, -.7f, .4f}, {1, -.7f, .4f}, {-1, .7f, .4f}, {1, .7f, .4f}},
                                                      {{1, 3, 4, 2}, {5, 6, 8, 7}, {1, 2, 6, 5}, {3, 7, 8, 4}, {1, 5, 7, 3}, {2, 4, 8, 6}},
                                                  }});
        f.DeleteVertex(mesh, 0u);
        expect(!r.all_of<MeshActiveVertex>(mesh));
        constexpr uint32_t Corner{8};
        const auto drawn = [&] { return GetMesh(r, mesh); };
        expect(drawn().VertexCount() == 8u && drawn().VertexOrdinal(he::VH{Corner}) == 7u && test::Position(drawn(), he::VH{Corner}) == vec3{1.f, .7f, .4f});
        const auto vertices = [&] { return f.Store().Arenas().SoundVertices.Get(r.get<const SoundVertices>(object).Vertices) | std::ranges::to<std::vector>(); };
        const auto near = [](vec3 a, vec3 b) { return numeric::Length(a - b) < 1e-3f; };
        const auto solve = [&](const char *when) {
            f.StartModalSolve(object);
            f.FinishModalSolves();
            const auto &modes = r.get<const ModalModes>(object);
            for (const auto [vertex, position] : std::views::zip(modes.Vertices, modes.Positions)) {
                expect(f.Store().IsLiveElement(drawn().GetStoreId(), Element::Vertex, {vertex}) && near(test::Position(drawn(), he::VH{vertex}), position)) << when << vertex;
            }
        };
        const auto expect_exported = [&](const char *name) {
            const auto file = sounds.Path / name;
            const bool gltf = file.extension() == ".gltf";
            // The sound vertices, and the positions of those that the mesh draws. glTF has no vertex samples.
            const auto held = [&](state::Entity e) {
                const auto mesh = GetMesh(r, GetMeshEntity(r, e));
                auto [points, modes, _] = f.SoundsOf(e);
                if (gltf) points.clear();
                points.append_range(modes);
                std::vector<vec3> positions;
                for (const auto v : points) {
                    if (mesh.vertices().contains({v})) positions.push_back(test::Position(mesh, he::VH{v}));
                }
                return std::pair{points.size(), std::move(positions)};
            };
            const auto expected = held(object).second;
            const auto present = *f.P->History.Present;
            f.Export(file);
            const auto [count, loaded] = held(f.Created<SoundVertices>(action::io::Load{file}));
            expect(count == expected.size() && std::ranges::equal(loaded, expected, near)) << name;
            f.Navigate(present);
        };
        // Assign a sample in Edit mode, then strike in Excite mode.
        SelectOrdinals(f, mesh, std::array{7u}, Element::Vertex);
        f.AssignSamples(SelectedSoundVertices(r, mesh), object);
        expect(vertices() == std::vector{Corner});
        expect_exported("samples.usda");
        f.Do(action::view::SetInteractionMode{InteractionMode::Excite});
        f.Do(action::audio::SetExciteVertex{Corner, object});
        const auto id = drawn().GetStoreId();
        const auto marked = f.Store().GetSelectedElements(id, Element::Vertex);
        expect(marked.Count() == 1u && marked.Contains(Corner) && f.Store().Render().MeshRecords.Get({id, 1u})[0].Display.ActiveVertex == Corner);
        expect(SelectedSoundVertices(r, mesh) == std::vector{Corner} && StrikePointAt(r, object, ActiveMeshVertex(r, mesh)).Sample);
        expect(numeric::Dot(ExciteDirection(r, object, Corner), numeric::Normalize(vec3{1, 1, 1})) > .9f);
        // Solve at that vertex, then at every vertex.
        f.Do(action::audio::EnsureModalSettings{object});
        solve("at the sampled vertex");
        expect(vertices() == std::vector{Corner});
        // Deleting the only modal point removes the modal model.
        const auto solved_at_corner = *f.P->History.Present;
        f.AssignSamples({3u}, object);
        f.DeleteVertex(mesh, Corner);
        expect(!r.any_of<ModalModes, ModalEigenSummary>(object) && vertices() == std::vector{3u});
        f.Navigate(solved_at_corner);
        f.Do(action::PatchFields<ModalSolveSettings, ImpactPoints>{action::detail::FieldOffset<&ModalSolveSettings::Points>(), ImpactPoints::Automatic, object});
        solve("at spread vertices");
        expect(vertices().size() == 8u && r.get<const ModalModes>(object).Indices.size() == 36u);
        expect_exported("modes.usda");
        expect_exported("modes.gltf");
        // A graph change hides the corner.
        const auto shown = *f.P->History.Present;
        const auto cut = f.Append(mesh, graph::KindOf<action::mesh::Delete>), result = graph::DisplayLink(r, r.get<const graph::GeometryGraph>(mesh)).FromNode;
        f.Do(action::nodes::SetInlineSelection{cut, std::make_unique<graph::InlineSelection>(graph::SelectionOf(GeometrySelection{.Vertices = {Corner}}, Element::Vertex))});
        f.Route(mesh, {result, cut});
        expect(drawn().VertexCount() == 7u && vertices().size() == 8u);
        expect_exported("hidden.usda");
        expect_exported("hidden.gltf");
        // A strike there leaves the view.
        const auto viewport = FirstViewport(r);
        const auto camera = f.Camera(viewport);
        r.replace<OrbitToActive>(viewport, OrbitToActive{true});
        f.Strike(object, {Corner});
        r.replace<OrbitToActive>(viewport, OrbitToActive{false});
        expect(f.Camera(viewport) == camera);
        f.Navigate(shown);
        f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
        f.Strike(object, {Corner});
        // Deleting a sound vertex removes its samples and points, in one step.
        const auto stored = [&] { return std::tuple{r.get<const ModalModes>(object), r.get<const ModalEigenSummary>(object)}; };
        const auto solved = stored();
        auto [modes, summary] = solved;
        const auto model = SaveModalModelFile(r.Resources.get<project::Assets>(), {modes, r.get<const MassProperties>(object), {}, summary});
        // The corner is the last point.
        const std::vector others{1u, 2u, 3u, 4u, 5u, 6u, 7u};
        modes.Vertices = others;
        modes.Positions.pop_back();
        modes.Shapes.pop_back();
        summary.Shapes.pop_back();
        modes.Indices.clear();
        const std::span corners{std::get<0>(solved).Indices};
        for (size_t t = 0; t < corners.size(); t += 3) {
            if (const auto triangle = corners.subspan(t, 3); !std::ranges::contains(triangle, 7u)) modes.Indices.append_range(triangle);
        }
        const std::tuple left{modes, summary};
        // Recorded strikes go with their vertex.
        const auto before_edit = *f.P->History.Present;
        f.Do(action::UpdateOf<&Animations::Record>(state::Document, true));
        f.Strike(object, {Corner, 1u});
        expect(r.view<const AudioStrike>().size() == 2u);
        f.DeleteVertex(mesh, Corner);
        expect(boost::ut::fatal(r.view<const AudioStrike>().size() == 1u) && r.get<const AudioStrike>(*r.view<const AudioStrike>().begin()).Vertex == 1u);
        expect_exported("struck.usda");
        f.Navigate(before_edit);
        // An edit removes them when its gesture ends, not in its previews.
        const auto merge = [](float distance) { return action::mesh::Merge{.Mode = action::mesh::MergeMode::ByDistance, .Distance = distance}; };
        for (const auto &[first, last, count] : {std::tuple{10.f, 1e-4f, 8u}, {1e-4f, 10.f, 1u}}) {
            f.EditAll(Element::Vertex);
            f.Gesture(merge(first), merge(last));
            expect(drawn().VertexCount() == count && vertices().size() == count) << "merged by" << last;
            f.Navigate(before_edit);
        }
        f.DeleteVertex(mesh, Corner);
        expect(stored() == left && vertices() == others) << "after the deletion";
        expect(!r.all_of<VertexSamples>(object) && !r.all_of<MeshActiveVertex>(mesh));
        expect_exported("others.usda");
        f.Undo();
        const auto appended = graph::AppendedNodes(r, mesh);
        f.Do(action::mesh::Delete{action::mesh::DeleteMode::Vertices});
        // Apply a model solved before the deletion.
        expect(boost::ut::fatal(model.has_value()));
        f.Do(action::audio::ApplyModalModel{object, *model, std::make_unique<std::vector<state::Entity>>(appended)});
        expect(stored() == left && vertices() == others) << "after a solve that the deletion outran";
        // Deleting the last sound vertices removes the sound.
        for (const auto vertex : {1u, 2u, 3u, 4u, 5u, 6u}) f.DeleteVertex(mesh, vertex);
        expect(vertices() == std::vector{7u});
        f.AssignSamples({7u}, object);
        f.DeleteVertex(mesh, 7u);
        expect(!r.any_of<VertexSamples, ModalModes, ModalEigenSummary, SoundVertices>(object));
        f.Undo();
        const auto point = StrikePointAt(r, object, 7u);
        expect(vertices() == std::vector{7u} && point.Sample && point.ModalIndex);
    });
    Scenario(f, other, "samples of vertices that a timeline change and an edit remove", [&](HistoryFixture &f) {
        auto &r = f.R;
        // Delete the vertices with x above a value that falls with the frame.
        const auto mesh = f.AddMesh(primitive::Plane{.Subdivisions = {4u, 4u}}), object = f.Object(mesh);
        const auto x = f.Append(mesh, "extract", {From("in", f.Append(mesh, "position")), Literal("index", 0)});
        const auto scaled = f.Append(mesh, "multiply", {From("in1", f.Append(mesh, "frame")), Literal("in2", -.1f)});
        const auto limit = f.Append(mesh, "add", {From("in1", scaled), Literal("in2", 1.2f)});
        const auto above = f.Append(mesh, "ifgreater", {From("value1", x), From("value2", limit)});
        const auto cut = f.AppendShown(mesh, graph::KindOf<action::mesh::Delete>, {From(1u, above)});
        const auto live = [&](uint32_t v) { return f.Store().IsLiveElement(f.Output(mesh), Element::Vertex, {v}); };
        const auto plane = GetMesh(r, mesh);
        const auto low = *plane.VertexAt(0u), high = *plane.VertexAt(plane.VertexCount() - 1u);
        f.Do(action::selection::Select{object});
        f.AssignSamples({low, high}, object);
        const auto recordings = sounds.Path / "recordings.npy";
        const std::vector<float> frames(size_t(RealImpact::NumListenerPoints) * RealImpact::NumImpactVertices, 1.f);
        WriteFile(recordings, npy::encode_header(std::array{uint32_t(frames.size()), 1u}), std::as_bytes(std::span{frames}));
        const auto microphone = r.create();
        r.emplace<RealImpactMicrophone>(microphone, 0u);
        r.emplace<RealImpactVertices>(object, std::vector{low, high}, recordings);
        f.Commit("Map impacts to vertices");
        const SoundPoints both{.Samples = {low, high}, .Impacts = {low, high}}, later{.Samples = {high}, .Impacts = {InvalidOffset, high}};
        f.Do(action::timeline::SetFrame{16.});
        expect(live(low) && !live(high)) << "at the later frame";
        expect(f.SoundsOf(object) == both) << "a timeline change removed samples";
        // An edit at this frame drops only the vertices that it deletes.
        const auto hidden = *f.P->History.Present;
        f.DeleteVertex(mesh, low);
        expect(f.SoundsOf(object) == later) << "deleted at the later frame";
        f.Do(action::audio::ActivateRealImpactMicrophone{object, microphone});
        expect(f.SoundsOf(object) == later) << "from another microphone";
        f.Undo();
        f.Undo();
        f.Redo();
        f.Navigate(hidden);
        // A gesture of two edits, whose first or second one merges the vertices.
        f.EnterEdit(Element::Vertex);
        const auto editing = *f.P->History.Present;
        const action::mesh::Merge merge{.Mode = action::mesh::MergeMode::ByDistance, .Distance = 10.f};
        for (const bool first : {true, false}) {
            f.Do(action::selection::ApplyEditElementClick{false, ElementHit{mesh, low}});
            f.Do(action::selection::SelectAll{});
            if (first) f.Gesture(merge, action::mesh::SmoothVertices{});
            else f.Gesture(action::mesh::SmoothVertices{}, merge);
            expect(f.SoundsOf(object) == (live(low) ? both : later)) << "merged" << first;
            f.Navigate(editing);
        }
        f.Do(action::view::SetEditMode{Element::Face});
        f.Do(action::selection::ApplyEditElementClick{false, ElementHit{mesh, 0u}});
        f.Do(action::mesh::Separate{});
        expect(!live(low) && f.SoundsOf(object) == later) << "separated";
        f.Navigate(hidden);
        // The timeline drives the selection of a node that an earlier edit appended.
        f.Do(action::timeline::SetFrame{1.});
        f.DeleteVertex(mesh, 12u);
        const auto edited = graph::AppendedNodes(r, mesh);
        expect(boost::ut::fatal(edited.size() == 1u));
        f.Do(action::nodes::Link{mesh, above, f.Out(above), edited.front(), 1u});
        f.Do(action::nodes::SetBypass{cut, true});
        expect(live(high));
        f.Do(action::timeline::SetFrame{16.});
        expect(live(low) && !live(high) && f.SoundsOf(object) == both);
        const auto driven = *f.P->History.Present;
        const auto model = SaveModalModelFile(r.Resources.get<project::Assets>(), {{{.Freqs = {440.f}, .T60s = {1.f}, .Shapes = {{vec3{0, 0, 1}}, {vec3{0, 0, -1}}}, .Positions = {{0, 0, 0}, {1, 0, 0}}}, {low, high}}, {}, {}, {}});
        expect(boost::ut::fatal(model.has_value()));
        for (const bool deleted : {false, true}) {
            if (deleted) f.DeleteVertex(mesh, low);
            f.Do(action::audio::ApplyModalModel{object, *model, std::make_unique<std::vector<state::Entity>>(edited)});
            auto expected = deleted ? later : both;
            expected.Modes = expected.Samples;
            expect(f.SoundsOf(object) == expected) << "solved before" << deleted;
            f.Navigate(driven);
        }
        // An edit appends inside the displayed subgraph.
        f.Do(action::nodes::Collapse{mesh, edited});
        const auto path = r.get<const graph::GeometryGraph>(mesh).DisplayPath;
        expect(boost::ut::fatal(path.size() == 1u));
        const auto collapsed = *f.P->History.Present;
        f.DeleteVertex(mesh, low);
        expect(r.get<const graph::GeometryGraph>(mesh).DisplayPath == path && f.SoundsOf(object) == later) << "deleted in the subgraph";
        f.Navigate(collapsed);
        // Expanding copies the edit's node, which still hides the vertex.
        f.Do(action::nodes::Expand{path.front()});
        expect(live(low) && !live(high) && graph::AppendedNodes(r, mesh).empty() && f.SoundsOf(object) == both) << "expanded";
        f.Navigate(hidden);
        const auto exported = sounds.Path / "frame.usda";
        f.Export(exported);
        const auto loaded = f.Created<VertexSamples>(action::io::Load{exported});
        expect(f.SoundsOf(loaded).Samples == std::vector{GetMesh(r, mesh).VertexOrdinal(he::VH{low})});
        f.Navigate(hidden);
        f.Do(action::timeline::SetFrame{1.});
        expect(live(high) && f.SoundsOf(object) == both);
        // An unlinked selection deletes every vertex until the display returns to the first cut.
        const auto all = f.Append(mesh, graph::KindOf<action::mesh::Delete>);
        f.Route(mesh, {cut, all});
        expect(!live(low) && f.SoundsOf(object) == both) << "a graph change removed samples";
        f.Do(action::nodes::SetDisplay{mesh, cut});
        expect(live(low) && f.SoundsOf(object) == both);
        f.DeleteVertex(mesh, low);
        expect(f.SoundsOf(object) == later);
    });
    Scenario(f, other, "sounds of a primitive that an edit gives another topology", [&](HistoryFixture &f) {
        auto &r = f.R;
        using primitive::Cylinder, primitive::Plane, primitive::UVSphere;
        const std::vector sounding{20u, 33u};
        const std::vector<uint32_t> dropped;
        constexpr uint32_t Aimed{40};
        const auto sampled = [&](state::Entity object) { return f.SoundsOf(object).Samples; };
        const auto slices = [](state::Entity node, uint32_t count) { return action::UpdateOf<&UVSphere::Slices>(node, count); };
        const auto radius = [](state::Entity node, float value) { return action::UpdateOf<&UVSphere::Radius>(node, value); };
        const UVSphere shape{.Slices = 12u, .Stacks = 7u};
        const auto mesh = f.AddGenerated(shape), object = f.Object(mesh), sphere = f.Node(mesh, 0u);
        f.AssignSamples(sounding, object);
        f.AddModes(object, sounding);
        r.emplace<RealImpactVertices>(object, sounding, std::filesystem::path{});
        f.Commit("Map impacts to vertices");
        f.Do(action::UpdateOf<&Animations::Record>(state::Document, true));
        f.Strike(object, {sounding.front()});
        f.Do(action::UpdateOf<&Animations::Record>(state::Document, false));
        f.Do(action::audio::SetExciteVertex{Aimed, object});
        const auto held = [&] { return std::tuple{f.SoundsOf(object), r.view<const AudioStrike>().size(), ActiveMeshVertex(r, mesh)}; };
        const std::tuple all{SoundPoints{sounding, sounding, sounding}, size_t{1}, Aimed}, none{SoundPoints{.Impacts = {InvalidOffset, InvalidOffset}}, size_t{0}, InvalidOffset};
        expect(held() == all);
        const auto ready = *f.P->History.Present;
        f.Do(radius(sphere, 2.f));
        expect(held() == all) << "with another radius";
        const auto resliced = f.Do(slices(sphere, 9u));
        expect(held() == none) << "with other slices";
        f.Undo();
        f.Redo();
        // New sounds belong to the new vertices.
        f.AssignSamples(sounding, object);
        f.Do(radius(sphere, 3.f));
        expect(sampled(object) == sounding);
        // Edit the recorded step.
        for (const auto count : {12u, 10u, 12u}) {
            std::get<action::Update<uint32_t>>(std::get<action::Core>(project::DraftOf(*f.P, resliced).RecordedActions.front())).Value = count;
            f.P->RequestRestage();
            f.P->Frame();
            expect(held() == (count == 12u ? all : none)) << "restaged with" << count;
        }
        f.P->CancelGesture();
        f.Navigate(ready);
        // A gesture drops them once, by its first and last parameters.
        for (const auto last : {12u, 9u}) {
            f.Stage(slices(sphere, 9u));
            expect(held() == all) << "during the gesture";
            f.Gesture(radius(sphere, 2.f), radius(sphere, 3.f), slices(sphere, last));
            expect(held() == (last == 12u ? all : none)) << "after a gesture that ends with" << last;
            f.Navigate(ready);
        }
        const auto count = GetMesh(r, mesh).VertexCount();
        f.Gesture(slices(sphere, 10u), slices(sphere, 9u), action::UpdateOf<&UVSphere::Stacks>(sphere, 9u));
        expect(GetMesh(r, mesh).VertexCount() == count && held() == none) << "with as many vertices";
        f.Navigate(ready);
        f.Stage(slices(sphere, 9u));
        f.P->CancelGesture();
        f.Do(radius(sphere, 2.f));
        expect(held() == all) << "after a cancelled gesture";
        f.Navigate(ready);
        // Each case returns the other objects that draw the primitive, which keep and drop their samples with it.
        const auto read = [&](state::Entity source) {
            const auto reader = f.AddGenerated(primitive::Cube{});
            f.Do(action::nodes::SetDisplay{reader, f.Append(reader, graph::KindOf<graph::ObjectInfo>, {Set<&graph::ObjectInfo::Object>(source)})});
            return f.Object(reader);
        };
        using Objects = std::vector<state::Entity>;
        const std::pair<const char *, std::function<Objects()>> uses[]{
            {"in a subgraph", [&] {
                 f.Do(action::nodes::Collapse{mesh, {sphere}});
                 expect(boost::ut::fatal(r.valid(sphere) && graph::GraphOf(r, sphere) != mesh));
                 return Objects{};
             }},
            {"linked", [&] {
                 f.Do(action::selection::Select{object});
                 return Objects{f.Add(action::object::DuplicateLinked{})};
             }},
            // One object reads the primitive through the other.
            {"read through Object Info", [&] {
                 const auto reader = read(object);
                 return Objects{reader, read(reader)};
             }},
        };
        for (const auto &[use, draw] : uses) {
            const auto others = draw();
            for (const auto e : others) f.AssignSamples(sounding, e);
            f.Do(radius(sphere, 2.f));
            expect(held() == all) << use;
            for (const auto e : others) expect(sampled(e) == sounding) << use;
            f.Do(slices(sphere, 9u));
            expect(held() == none) << use;
            for (const auto e : others) expect(sampled(e) == dropped) << use;
            f.Navigate(ready);
        }
        // A hierarchy's copy keeps its sounds, also when it takes the slots of a primitive that the same gesture edited and removed.
        const auto root = f.AddEmpty("Root");
        f.Do(action::object::SetParent{object, root});
        const auto removed = f.AddGenerated(shape), other_sphere = f.Node(removed, 0u);
        const auto sounds_held = [&] { return r.view<const VertexSamples>().size() + r.view<const ModalModes>().size(); };
        for (const bool edited : {false, true}) {
            const auto before = *f.P->History.Present;
            if (edited) f.Stage(slices(other_sphere, 9u));
            f.Stage(action::object::Delete{});
            f.Stage(action::selection::Select{root}, action::selection::ToggleSelected{object});
            f.Gesture(action::object::Duplicate{});
            expect(!r.valid(other_sphere) && sounds_held() == 4u && held() == all) << "copied after a deletion" << edited;
            f.Navigate(before);
        }
        // A copy made during the edit loses them with the original.
        f.Do(action::selection::Select{root});
        f.Do(action::selection::ToggleSelected{object});
        f.Gesture(slices(sphere, 9u), action::object::Duplicate{});
        expect(sounds_held() == 0u && held() == none) << "copied during the edit";
        f.Navigate(ready);
        // Edit one component of a parameter, then all of it.
        const auto grid = f.AddGenerated(Plane{.Subdivisions = {8u, 8u}}), plane = f.Object(grid), generator = f.Node(grid, 0u);
        f.AssignSamples(sounding, plane);
        const auto planar = *f.P->History.Present;
        for (const auto y : {8u, 7u}) {
            f.Gesture(action::UpdateOf<&Plane::Subdivisions, &uvec2::x>(generator, 4u), action::UpdateOf<&Plane::Subdivisions>(generator, uvec2{8u, y}));
            expect(sampled(plane) == (y == 8u ? sounding : dropped)) << "by components" << y;
            f.Navigate(planar);
        }
        // The timeline changes the topology without dropping them, also during an edit of another parameter.
        const auto tube = f.AddGenerated(Cylinder{.TopRadius = 0.f}), cone = f.Object(tube), cylinder = f.Node(tube, 0u);
        for (const auto [frame, value] : {std::pair{1., 0.f}, {10., .5f}}) {
            f.Do(action::timeline::SetFrame{frame});
            f.Do(action::UpdateOf<&Cylinder::TopRadius>(cylinder, std::optional{value}));
            f.Do(action::animation::InsertKey{{cylinder, ChannelTarget{state::Key<Cylinder>(), offsetof(Cylinder, TopRadius), 1}}});
        }
        const auto height = [&](float value) { return action::UpdateOf<&Cylinder::Height>(cylinder, value); };
        const auto vertices = [&] { return GetMesh(r, tube).VertexCount(); };
        const auto open = vertices();
        f.AssignSamples(sounding, cone);
        f.Do(action::timeline::SetFrame{1.});
        expect(vertices() < open && sampled(cone) == sounding) << "at another frame";
        f.Do(height(3.f));
        expect(sampled(cone) == sounding) << "with another height at another frame";
        f.Gesture(height(4.f), action::timeline::SetFrame{10.}, height(5.f));
        expect(vertices() == open && sampled(cone) == sounding) << "with another height at two frames";
        f.Do(action::UpdateOf<&Cylinder::Slices>(cylinder, 8u));
        expect(sampled(cone) == dropped);
        f.Navigate(planar);
        // The active vertex goes also from a mesh without sounds.
        const auto silent_mesh = f.AddGenerated(shape);
        f.Do(action::audio::SetExciteVertex{Aimed, f.Object(silent_mesh)});
        expect(r.all_of<MeshActiveVertex>(silent_mesh));
        f.Do(slices(f.Node(silent_mesh, 0u), 9u));
        expect(!r.all_of<MeshActiveVertex>(silent_mesh)) << "without sounds";
        f.Navigate(planar);
        // A solve that the edit outran leaves no model on the new vertices.
        const auto bare = f.AddGenerated(shape), silent = f.Object(bare);
        f.Do(action::audio::EnsureModalSettings{silent});
        const auto settled = *f.P->History.Present;
        for (const bool completed : {false, true}) {
            f.StartModalSolve(silent);
            if (completed) f.AwaitModalSolves();
            f.Do(slices(f.Node(bare, 0u), 9u));
            f.FinishModalSolves();
            expect(!r.all_of<ModalModes>(silent)) << "solved before the edit" << completed;
            f.Navigate(settled);
        }
    });
    Scenario(f, other, "restoring a material assigned after a variant change", [](HistoryFixture &f) {
        const auto empty = *f.P->History.Present;
        f.Do(action::io::LoadGltf{SampleModels / "MaterialsVariantsShoe/glTF/MaterialsVariantsShoe.gltf"});
        f.Do(action::UpdateOf<&MaterialVariants::Active>(state::Document, std::optional<uint32_t>{1u}));
        const auto assigned = f.Do(action::object::AddMaterial{0u, *f.R.view<const MaterialVariantMappings>().begin()});
        f.Navigate(empty);
        f.Navigate(assigned);
    });
    Scenario(f, other, "material inputs across display changes and restore", [](HistoryFixture &f) {
        const auto mesh = f.AddGenerated(primitive::Cylinder{.Slices = 8});
        const auto material = f.AddGraphedMaterial(mesh);
        LinkInput(f, material, f.Append(material, "checkerboard"), PbrInput::BaseColor);
        const auto empty = f.Append(mesh, graph::KindOf<action::mesh::Subdivide>);
        f.Do(action::nodes::Link{mesh, f.Node(mesh, 0u), 4u, empty, 1u});
        // The empty output has no primitive reading UVs. Restoring the cylinder must restore its UVs too.
        const auto writes = [&] { return f.R.get<const graph::TexcoordWriters>(mesh).All; };
        expect(writes());
        f.Do(action::nodes::SetDisplay{mesh, empty});
        expect(!writes());
        f.Undo();
        expect(writes());
        // A faulted normal transform must survive a fresh compilation on restore.
        const auto turned = f.Append(material, "transformnormal", {Text("fromspace", "world"), Text("tospace", "object")});
        LinkInput(f, material, turned, PbrInput::Normal);
        expect(f.Fault(turned).has_value());
        LinkInput(f, material, f.Append(material, "UsdUVTexture"), PbrInput::Roughness);
        f.Undo();
        expect(f.Fault(turned).has_value());
    });
    for (bool singular : {false, true}) Scenario(f, other, singular ? "adaptive singular displacement" : "adaptive continuous displacement", [singular](HistoryFixture &f) {
        // On the quad the tangent cross product vanishes at the middle collinear corner.
        MeshData data{{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 1, 0}}, {{0, 1, 2, 3}}};
        const auto mesh = singular ? f.AddSourced({.Data = std::move(data)}).first : f.AddGenerated(primitive::Torus{.MajorSegments = 16, .MinorSegments = 12});
        const auto [material, sub] = f.AddDisplacedSurface(mesh);
        if (singular) f.Do(action::UpdateOf<&graph::SubdivisionSurface::Boundary>(sub, BoundaryInterpolation::EdgeAndCorner));
        const auto height = f.ConstantHeight(material, .08f);
        for (const float value : {.08f, -.03f}) {
            if (value < 0.f) SetLiteral(f, height, "value", value);
            if (!Render) continue;
            const auto &out = f.DisplacedFrame(mesh, singular).Output;
            const auto grid = out.Grids.GetSpan<SurfaceGrid>().front();
            expect(grid.Owner == 0u && bool(grid.Rejected) == singular);
            if (singular) expect(std::ranges::any_of(out.Offsets.GetSpan<vec3>(), [&](vec3 d) { return std::abs(d.z - value) < 1e-5f; }));
            else expect(std::abs(grid.Height - value) < 1.e-6f);
        }
    });
    const TestDir images{"/tmp/mesheditor-scratch/height-images"};
    Scenario(f, other, "adaptive varying displacement", [&](HistoryFixture &f) {
        auto plane = primitive::CreateMesh(primitive::Plane{.Subdivisions = {4, 4}}, true);
        // Translate the left half by one period. The two sides agree only when U repeats.
        auto &words = plane.Attrs.Custom.front().Words;
        for (uint32_t i = 0; i < words.size(); i += 2)
            if ((i / 8) % 4 < 2) words[i] = std::bit_cast<uint32_t>(std::bit_cast<float>(words[i]) - 1.f);
        const auto mesh = f.AddSourced(std::move(plane)).first;
        const auto [material, sub] = f.AddDisplacedSurface(mesh);
        f.Do(action::UpdateOf<&graph::SubdivisionSurface::Boundary>(sub, BoundaryInterpolation::EdgeAndCorner));
        f.Do(action::UpdateOf<&graph::SubdivisionSurface::FaceVarying>(sub, FaceVaryingInterpolation::All));
        const auto vp = FirstViewport(f.R);
        f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(vp, .125f));
        const auto position = f.Append(material, "position", {Text("space", "object")});
        const auto x = f.Append(material, "separate3", {From("in", position)});
        const auto phase = f.Append(material, "multiply", {Literal("in2", 8.f)});
        f.Do(action::nodes::Link{material, x, f.OpSocket(x, "outx"), phase, f.OpSocket(phase, "in1")});
        const auto wave = f.Append(material, "sin", {From("in", phase)});
        const auto height = f.Append(material, "multiply", {From("in1", wave), Literal("in2", .025f)});
        LinkInput(f, material, height, PbrInput::Displacement);
        const auto check = [&](float frequency, bool cubic = false) {
            if (!Render) return;
            const auto &frame = f.DisplacedFrame(mesh, false);
            const auto &out = frame.Output;
            const auto &g = out.Grids.GetSpan<SurfaceGrid>().front();
            expect(g.Owner == 0u && !g.Rejected && g.Function != InvalidOffset && !frame.Draws.at(mesh).Reduction);
            if (!frequency && !cubic) expect(std::ranges::max(frame.Output.Requests.GetSpan<uint32_t>()) <= 4u);
            const auto weight = [&](double t) {
                const double a = std::abs(t);
                if (!cubic) return std::max(1. - a, 0.);
                return (a < 1. ? 4. - 6. * a * a + 3. * a * a * a : std::pow(std::max(2. - a, 0.), 3)) / 6.;
            };
            const auto height = [&](double x, double z) {
                return frequency ? .025 * std::sin(x * frequency) : .12 * weight((x + 1.) * 16. - 5.5) * weight((z + 1.) * 8. - 3.5);
            };
            double error = 0;
            float normal_error = 0, peak = 0;
            for (auto [v, n] : std::views::zip(out.Corners.GetSpan<uint32_t>(), out.Normals.GetSpan<vec3>())) {
                const auto [x, y, z] = out.Positions.GetSpan<vec3>()[v];
                peak = std::max(peak, y);
                error = std::max(error, std::abs(y - height(x, z)));
                // Compare with a centered gradient except where linear filtering has two one-sided slopes.
                constexpr double h = 1.e-6;
                if (!frequency && !cubic && (std::abs(std::remainder(x * 16. - .5, 1.)) < 1e-4 || std::abs(std::remainder(z * 8. - .5, 1.)) < 1e-4)) continue;
                const auto normal = Normalize(vec3{float(height(x - h, z) - height(x + h, z)), float(2. * h), float(height(x, z - h) - height(x, z + h))});
                normal_error = std::max(normal_error, Length(n - normal));
            }
            expect(peak > .02f && error < 2e-5 && normal_error < 2e-5f) << peak << error << normal_error;
        };
        check(8.f);
        SetLiteral(f, phase, "in2", 12.f);
        check(12.f);

        // A one-texel peak entirely between the old grid locations.
        std::vector<uint32_t> pixels(32 * 16, 0xff000000u);
        pixels[3 * 32 + 5] = 0xff0000ffu;
        std::filesystem::create_directories(images.Path);
        const auto file = images.Path / "peak.png";
        const auto png = EncodeImagePngRgba8(std::as_bytes(std::span{pixels}), 32, 16, "peak.png").value();
        std::ofstream{file, std::ios::binary}.write(reinterpret_cast<const char *>(png.data()), png.size());
        f.Do(action::object::AddImage{file});
        const auto image = FindActiveNode(f.R);
        const auto read = f.Append(material, "image", {Literal("default", 0.f)});
        f.Do(OpInputOf(read, "file", ImageRead{image, false}));
        const auto peak = f.Append(material, "multiply", {From("in1", read), Literal("in2", .12f)});
        LinkInput(f, material, peak, PbrInput::Displacement);
        check(0.f);
        f.Do(OpInputOf(read, "filtertype", std::string{"cubic"}));
        check(0.f, true);
        f.Do(action::UpdateOf<&graph::SubdivisionSurface::FaceVarying>(sub, FaceVaryingInterpolation::Boundaries));
        check(0.f, true);
        const auto sampled = [&] {
            if (Render) expect(f.DisplacedFrame(mesh, true).Output.Grids.GetSpan<SurfaceGrid>().front().Owner == InvalidOffset);
        };
        f.Do(OpInputOf(read, "uaddressmode", std::string{"clamp"}));
        sampled();
        f.Do(OpInputOf(read, "uaddressmode", std::string{"periodic"}));
        f.Do(OpInputOf(read, "filtertype", std::string{"closest"}));
        sampled();
    });
    for (bool mixed : {false, true}) Scenario(f, other, mixed ? "adaptive displaced wire junction" : "adaptive material displacement", [mixed](HistoryFixture &f) {
        MeshData data{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {-1, 0, 0}, {-2, 1, 0}}, {{0, 1, 2, 3}}};
        data.Edges = {{0, 4}};
        const auto mesh = mixed ? f.AddSourced({.Data = std::move(data)}).first : f.AddGenerated(primitive::Plane{.Subdivisions = {2, 2}});
        const auto [material, sub] = f.AddDisplacedSurface(mesh);
        const auto height = f.ConstantHeight(material, .25f);
        const auto vp = FirstViewport(f.R);
        f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(sub, 1u));
        const auto fixed = Live::Frame(f);
        f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(sub, graph::SubdivisionSurface::Auto));
        const auto check = [&](float value, bool exact = false) {
            if (!Render) return;
            const auto &frame = f.R.get<const Viewport>(vp).Surfaces;
            expect(boost::ut::fatal(frame && frame->Fixed == exact && frame->Draws.at(mesh).Input->Mixed == mixed));
            const auto &out = frame->Output;
            const auto points = out.Positions.GetSpan<vec3>();
            const auto normal = f.Store().GetCornerNormalView(RecordOf(f.R, mesh).StoreId).FaceNormals[0];
            const auto corners = out.Corners.GetSpan<uint32_t>(frame->Draws.at(mesh).Corners);
            expect(!corners.empty() && std::ranges::all_of(corners, [&](uint32_t v) { return std::abs(Dot(points[v], normal) - value) < 1e-5f; }));
            if (!exact) {
                const auto offsets = f.DisplacedFrame(mesh, true).Output.Offsets.GetSpan<vec3>();
                expect(std::ranges::all_of(offsets, [&](vec3 v) { return Length(v - value * normal) < 1e-5f; }));
            }
            if (!mixed) return;
            const auto first = out.Streams.GetSpan<SurfaceStreams>().front().FirstLoose;
            expect(boost::ut::fatal(first && first < points.size()));
            const auto contains = [](auto range, vec3 p) { return std::ranges::any_of(range, [&](vec3 q) { return Length(q - p) < 1e-5f; }); };
            expect(contains(points.first(first), {0, 0, value}) && contains(points.subspan(first), {0, 0, value}));
            expect(contains(points.subspan(first), {-2, 1, 0}));
        };
        check(.25f);
        f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(vp, 0.f));
        check(.25f, true);
        if (Render) expect(f.Image() == fixed);
        f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(vp, .125f));
        SetLiteral(f, height, "value", -.125f);
        check(-.125f);
        f.EnterEdit(Element::Face);
        expect(!f.R.all_of<MeshDisplacement>(mesh));
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        check(-.125f);

        if (mixed) return;
        // The third placement shares the first pose across a differently displaced middle slot.
        for (float z : {3.f, 0.f}) {
            f.Do(action::object::DuplicateLinked{});
            f.Do(action::UpdateOf<&Transform::P>(FindActiveEntity(f.R), vec3{0, 0, z}));
        }
        LinkInput(f, material, f.Append(material, "position", {Text("space", "world")}), PbrInput::Displacement);
        if (!Render) return;
        const auto &frame = f.R.get<const Viewport>(vp).Surfaces;
        if (!expect(frame && !frame->Fixed && frame->Draws.size() == 2u)) return;
        const auto &a = frame->Draws.begin()->second, &b = frame->Draws.rbegin()->second;
        expect(a.RecordId != b.RecordId && a.Sites.Count && a.Sites.Count == b.Sites.Count);
        expect(a.FirstEnvelope != b.FirstEnvelope);
        expect(a.Slots.size() + b.Slots.size() == 3u);
        for (const auto &draw : {&a, &b})
            for (auto slot : draw->Slots) expect(frame->DrawId(slot, draw->Input->StoreId) == draw->RecordId);
        for (const auto &[p, q] : std::views::zip(frame->Output.Offsets.GetSpan<vec3>(a.Sites), frame->Output.Offsets.GetSpan<vec3>(b.Sites)))
            expect(std::abs(Length(p - q) - 3.f) < 1e-4f);
    });
    Scenario(f, other, "shared values and displacement across linked copies", [](HistoryFixture &f) {
        const auto mesh = f.AddGenerated(primitive::Cube{});
        const auto material = f.AddGraphedMaterial(mesh);
        // CheckOpValues follows exposed and hidden inputs even when the op reaches no output.
        for (const auto owner : {mesh, material}) {
            const auto op = f.Append(owner, "add", {Literal("in1", .5f), Literal("in2", .25f)});
            f.Do(action::nodes::Collapse{owner, {op}});
            const auto subgraph = graph::GraphOf(f.R, op);
            f.Do(action::nodes::ExposeSocket{subgraph, op, f.OpSocket(op, "in1"), "Value"});
            const auto port = f.R.get<const graph::SubgraphInterface>(subgraph).Ports.back().Id;
            const auto edit = [&](float v) {
                f.Do(action::nodes::SetPortValue{subgraph, port, {std::bit_cast<uint32_t>(v)}});
                for (const auto *input : {"in1", "in2"}) SetLiteral(f, op, input, v);
            };
            edit(1.f);
            if (owner == material) {
                // Keep tracking values even with an incompatible displacement input.
                LinkInput(f, material, f.Append(material, "constant", {Literal("value", vec2{1, 2})}), PbrInput::Displacement);
                edit(2.f);
            }
        }
        // CheckLayout follows the change from shared to world-space displacement and back to the unposed mesh.
        LinkInput(f, material, f.Append(material, "constant", {Literal("value", .25f)}), PbrInput::Displacement);
        f.Do(action::UpdateOf<&Transform::P>(f.Add(action::object::DuplicateLinked{}), vec3{3, 0, 0}));
        LinkInput(f, material, f.Append(material, "position", {Text("space", "world")}), PbrInput::Displacement);
        f.EnterEdit(Element::Face);
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        f.Do(action::nodes::Unlink{material, graph::SurfaceNodeOf(f.R, material), uint16_t(PbrInput::Displacement)});
    });
    for (auto seed = WalkSeeds[0]; seed <= WalkSeeds[1]; ++seed) {
        Scenario(f, other, std::format("random history walk {}", seed), [seed](HistoryFixture &f) { RandomHistoryWalk(f, seed, 1200u); });
    }
    boost::ut::test("switching documents") = [&] { TestDocumentSwitch(f, other); };
    boost::ut::test("reset records like a fresh engine") = [&] { TestResetRecordsFresh(f); };
}
