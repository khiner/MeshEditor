#pragma once

#include "MeshProperties.h"
#include "ProjectFixture.h"
#include "editor/AudioIntegration.h"
#include "editor/AudioJobs.h"
#include "gpu/MaterialPattern.h"
#include "graph/NodeEditor.h"
#include "graph/OpNodes.h"
#include "mesh/GeometryRefresh.h"
#include "mesh/MeshClone.h"
#include "mesh/Primitives.h"
#include "render/ViewportSubmission.h"
#include "ui/Context.h"
#include "viewport/ViewportIcons.h"
#include <imgui.h>
#include <thread>

using Matrix33 = std::array<float, 9>;
using OpLiteral = std::variant<float, int32_t, bool, vec2, vec3, vec4, Matrix33>;
struct GraphFixture;

struct PanelContext {
    ui::Context Inputs;
    ImGuiContext *Context{ui::CreateContext(Inputs)};
    NodesPanel Nodes{{"Nodes"}};
    Panel Properties{"Properties"};
    PanelContext() {
        auto &io = ImGui::GetIO();
        io.DisplaySize = {1400, 900};
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.Fonts->Build();
    }
    ~PanelContext() { ImGui::DestroyContext(Context); }
};
inline std::vector<std::byte> DrawPanels(Fixture &f, PanelContext &panels, bool interactive = false) {
    ImGui::SetCurrentContext(panels.Context);
    if (!f.R.Resources.find<ViewportIcons>()) LoadViewportIcons(f.R);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({950, 850});
    graph::DrawNodesPanel(f.R, panels.Nodes, interactive);
    ImGui::SetNextWindowPos({950, 0});
    ImGui::SetNextWindowSize({450, 850});
    graph::DrawPropertiesPanel(f.R, panels.Nodes, panels.Properties, interactive);
    ImGui::Render();
    std::vector<std::byte> drawn;
    for (const auto *list : ImGui::GetDrawData()->CmdLists) {
        drawn.append_range(std::as_bytes(std::span{list->VtxBuffer.Data, size_t(list->VtxBuffer.Size)}));
        drawn.append_range(std::as_bytes(std::span{list->IdxBuffer.Data, size_t(list->IdxBuffer.Size)}));
    }
    boost::ut::expect(!drawn.empty());
    return drawn;
}
// Render the first viewport and require active ray tracing when enabled.
inline const Viewport &Draw(Fixture &f, unsigned frames) {
    const auto viewport = FirstViewport(f.R);
    f.P->Settle();
    for (unsigned i = 0; i < frames; ++i) {
        f.R.edit<Viewport>(viewport).RenderRequested = true;
        SubmitViewports(f.R);
        if (!f.R.Resources.get<const ViewportRenderResources>().RenderPending) throw std::runtime_error("No viewport frame submitted");
        WaitForRender(f.R);
    }
    const auto &view = f.R.get<const Viewport>(viewport);
    if (f.R.get<const ViewportDisplay>(viewport).RayTracing.Enabled && !RayTracingActive(view)) throw std::runtime_error("Ray tracing inactive");
    return view;
}
using NodeUpdate = std::function<void(GraphFixture &, state::Entity)>;
using AppendedKind = std::variant<uint16_t, std::string_view, action::nodes::NodeSpec>;

struct GraphFixture : Fixture {
    // Preserve the Nodes page between steps.
    std::unique_ptr<PanelContext> Panels{std::make_unique<PanelContext>()};
    // Check fresh evaluations and canvas layout after each step or only at script end.
    bool EveryStep{};
    void Begin(const std::filesystem::path &dir) {
        Fixture::Begin(dir);
        Panels->Nodes = NodesPanel{{"Nodes"}};
        EveryStep = false;
    }
    void Reopen(const std::filesystem::path &other) {
        const auto dir = P->History.Dir;
        boost::ut::expect(P->Save() && P->New(other) && P->Open(dir));
    }
    void Fails(auto a) {
        project::Do(*P, action::MakeAction(std::move(a)));
        boost::ut::expect(!R.Resources.get<action::Errors>().Messages.empty());
        R.Resources.get<action::Errors>().Messages.clear();
    }
    state::Entity AddGenerated(PrimitiveParameters parameters) {
        Do(action::object::AddMeshPrimitive{std::move(parameters), std::make_unique<MeshObjectCreateInfo>()});
        return R.get<const ObjectGeometry>(FindActiveEntity(R)).Entity;
    }
    // Freeze the generator output into a Source node.
    state::Entity AddMesh(PrimitiveParameters parameters) {
        const auto mesh = AddGenerated(std::move(parameters));
        Do(action::nodes::FreezeGraph{mesh});
        return mesh;
    }
    // Run prepare before recording the Source state.
    state::Entity AddPrepared(const PrimitiveParameters &shape, auto &&prepare) {
        const auto source = CreateMesh(R, primitive::CreateMesh(shape)).StoreId;
        P->Settle();
        prepare(*this, source);
        const auto mesh = ::AddMesh(R, source, MeshObjectCreateInfo{}).first;
        Commit("Add prepared mesh");
        return mesh;
    }
    // Apply updates to an unlinked node without changing the displayed stage.
    state::Entity Append(state::Entity graph, AppendedKind kind, const std::vector<NodeUpdate> &updates = {}) {
        const auto spec = std::visit(overloaded{[](uint16_t k) -> action::nodes::NodeSpec { return action::nodes::KindNode{k}; }, [](std::string_view op) -> action::nodes::NodeSpec { return action::nodes::OpNode{std::string{op}}; }, [](const action::nodes::NodeSpec &named) { return named; }}, kind);
        Do(action::nodes::AddNode{graph, spec});
        const auto node = graph::NodesOf(R, graph).back();
        for (const auto &update : updates) update(*this, node);
        return node;
    }
    // Prefer a named input over an output of the same name.
    uint16_t OpSocket(state::Entity node, std::string_view name) const {
        const auto sockets = graph::DefinitionOf(R.get<const graph::Op>(node).Node)->Sockets;
        return uint16_t(std::ranges::find(sockets, name, [](const graph::Socket &socket) { return std::string_view{socket.Name}; }) - sockets.begin());
    }
    // Append a node to the first one and display it.
    state::Entity AppendShown(state::Entity mesh_entity, AppendedKind kind, const std::vector<NodeUpdate> &updates = {}) {
        const auto node = Append(mesh_entity, kind, updates);
        Route(mesh_entity, {Node(mesh_entity, 0u), node});
        return node;
    }
    // Connect first outputs to first inputs and display the last node.
    void Route(state::Entity mesh_entity, std::initializer_list<state::Entity> nodes) {
        for (const auto *from = nodes.begin(); from + 1 != nodes.end(); ++from) Do(action::nodes::Link{mesh_entity, *from, Out(*from), *(from + 1), 0u});
        Do(action::nodes::SetDisplay{mesh_entity, *(nodes.end() - 1)});
    }
    // Index nodes in authoring order.
    state::Entity Node(state::Entity mesh_entity, uint32_t node) const { return R.get<const graph::CookPlan>(mesh_entity).Nodes[node].Entity; }
    uint16_t Out(state::Entity node) const { return graph::InputCountOf(R, node); }
    void Render() {
        SubmitViewports(R);
        WaitForRender(R);
    }
    const SceneViewUBO &View() const { return *reinterpret_cast<const SceneViewUBO *>(R.get<const Viewport>(FirstViewport(R)).SceneViewUBO.Contents().data()); }
    // Return viewport fractions from the top left using the last rendered projection.
    vec2 ScreenFraction(vec3 world) const {
        const auto clip = View().ViewProj * vec4{world.x, world.y, world.z, 1.f};
        return {.5f + .5f * clip.x / clip.w, .5f - .5f * clip.y / clip.w};
    }
    std::optional<ElementHit> Pick(vec3 position, Element domain) {
        Render();
        return RunEditElementPick(R, FirstViewport(R), domain, SelectionPixel(View().ViewportSize, ScreenFraction(position)));
    }
    // Click the nearest element and use toggle for additive selection.
    void Click(vec3 position, bool toggle) { Do(action::selection::ApplyEditElementClick{toggle, Pick(position, R.get<const EditMode>(state::Document).Value)}); }
    graph::SourceState SourceOf(state::Entity mesh_entity) const {
        for (const auto &node : R.get<const graph::CookPlan>(mesh_entity).Nodes) {
            if (node.Kind == graph::KindOf<graph::Source>) return R.get<const graph::SourceState>(node.Entity);
        }
        return {};
    }
    // Clone Source geometry including selection state.
    uint32_t CloneSource(const graph::SourceState &source) {
        auto &meshes = Store();
        MeshStore::StateReaders readers;
        const auto id = source.State == store::Hash128{} ? CloneRecord(R, source.StoreId) : meshes.CloneStored(source.State, source.StoreId, readers).value();
        meshes.RebuildSelectionIndex(std::array{id});
        mtl::ComputeChain chain{meshes.BufferContext()};
        meshes.EnsureSelectionState(R, chain, std::array{id});
        chain.Submit();
        return id;
    }
    // The next frame applies the result.
    void AwaitModalSolves() {
        while (HasPendingModalSolves(R)) {
            P->Frame();
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
    }
    void FinishModalSolves() {
        AwaitModalSolves();
        P->Frame();
        Step(true);
    }
    // Pass a temporary clone of the first Source to read and release it by direct commit.
    auto WithSource(state::Entity mesh_entity, auto &&read) {
        const auto id = CloneSource(SourceOf(mesh_entity));
        auto result = read(id);
        Store().Release(id);
        Commit("Release source");
        return result;
    }
    state::Entity Object(state::Entity mesh_entity) const {
        for (const auto [e, geometry] : R.view<const ObjectGeometry>().each())
            if (geometry.Entity == mesh_entity) return e;
        return state::Null;
    }
    std::optional<graph::NodeFault> Fault(state::Entity node) const {
        const auto *error = graph::CookedOf<graph::NodeError>(R, std::array{node});
        return error ? std::optional{error->Fault} : std::nullopt;
    }
    uint32_t Output(state::Entity mesh_entity) const { return *DrawnStoreId(R, mesh_entity); }
    Shape Shaped(state::Entity mesh_entity) { return Describe(Store(), Output(mesh_entity)); }
    void Run(uint32_t id, std::vector<MeshTopologyTask> tasks) {
        for (auto &task : tasks) task.SourceId = id;
        boost::ut::expect(std::ranges::all_of(ExecuteGeometryTopologyStages(R, tasks), &GeometryTopologyResult::Changed));
    }
    // Check every step of a gesture against a fresh cook and the elements it draws.
    void Stage(auto... actions) {
        Fixture::Stage(std::move(actions)...);
        CheckFreshCooks();
        Live::CheckRecords(*this, false);
    }
    void CheckStep();
    void CheckFreshCooks();
    void CheckCanvas();
    void CheckEnd() {
        CheckFreshCooks();
        CheckCanvas();
    }
};

inline state::Entity NewestMaterial(const Fixture &f) {
    return std::ranges::max(f.R.view<const Material>(), {}, [&](state::Entity e) { return f.R.get<const Material>(e).Index; });
}
inline void LinkInput(GraphFixture &f, state::Entity material, state::Entity from, PbrInput input) {
    f.Do(action::nodes::Link{material, from, f.Out(from), graph::SurfaceNodeOf(f.R, material), uint16_t(input)});
}
inline action::nodes::SetOpInput OpInputOf(state::Entity node, std::string_view input, action::nodes::OpInputValue value) {
    return {node, std::string{input}, std::make_unique<action::nodes::OpInputValue>(std::move(value))};
}
inline void ShowImage(GraphFixture &f, state::Entity material, state::Entity from, uint16_t output, PbrInput input = PbrInput::BaseColor) {
    const auto image = f.Append(material, "image");
    f.Do(OpInputOf(image, "default", action::nodes::OpLiteral{mx::Type::Color3, std::vector<uint32_t>(3u)}));
    f.Do(action::nodes::Link{material, from, output, image, f.OpSocket(image, "file")});
    LinkInput(f, material, image, input);
}
template<auto... Ms> NodeUpdate Set(action::detail::last_field<Ms...> value) {
    return [value](GraphFixture &f, state::Entity node) { f.Do(action::UpdateOf<Ms...>(node, value)); };
}
// Set the attribute name in a field of a node.
inline NodeUpdate Named(std::string name, uint8_t field = 0u) {
    return [name = std::move(name), field](GraphFixture &f, state::Entity node) { f.Do(action::nodes::SetTextParameter{node, field, name}); };
}
inline void SetLiteral(GraphFixture &f, state::Entity node, std::string_view input, const OpLiteral &value) {
    const auto word = [](float v) { return std::bit_cast<uint32_t>(v); };
    const auto [type, words] = std::visit(
        overloaded{
            [&](float v) { return std::pair{mx::Type::Float, std::vector{word(v)}}; },
            [](int32_t v) { return std::pair{mx::Type::Integer, std::vector{std::bit_cast<uint32_t>(v)}}; },
            [](bool v) { return std::pair{mx::Type::Boolean, std::vector{uint32_t(v)}}; },
            [&](vec2 v) { return std::pair{mx::Type::Vector2, std::vector{word(v.x), word(v.y)}}; },
            [&](vec3 v) { return std::pair{mx::Type::Vector3, std::vector{word(v.x), word(v.y), word(v.z)}}; },
            [&](vec4 v) { return std::pair{mx::Type::Vector4, std::vector{word(v.x), word(v.y), word(v.z), word(v.w)}}; },
            [&](const Matrix33 &m) { return std::pair{mx::Type::Matrix33, m | std::views::transform(word) | std::ranges::to<std::vector>()}; },
        },
        value
    );
    f.Do(OpInputOf(node, input, action::nodes::OpLiteral{type, words}));
}
// Link an output, counted from the first one, to an input.
inline NodeUpdate From(uint16_t input, state::Entity from, uint16_t output = 0u) {
    return [=](GraphFixture &f, state::Entity node) { f.Do(action::nodes::Link{graph::GraphOf(f.R, node), from, uint16_t(f.Out(from) + output), node, input}); };
}
inline NodeUpdate From(std::string_view input, state::Entity from, uint16_t output = 0u) {
    return [=](GraphFixture &f, state::Entity node) { From(f.OpSocket(node, input), from, output)(f, node); };
}
inline NodeUpdate From(std::string_view input, ImageRead image) {
    return [=](GraphFixture &f, state::Entity node) { f.Do(OpInputOf(node, input, image)); };
}
inline NodeUpdate Literal(std::string_view input, OpLiteral value) {
    return [input, value](GraphFixture &f, state::Entity node) { SetLiteral(f, node, input, value); };
}
inline NodeUpdate Text(std::string_view input, std::string text) {
    return [input, text = std::move(text)](GraphFixture &f, state::Entity node) { f.Do(OpInputOf(node, input, text)); };
}

// Number nodes in authoring order with Source at index zero.
struct GraphDescription {
    struct Node {
        AppendedKind Kind;
        std::vector<NodeUpdate> Updates{};
    };
    // Default to the first output and address the destination by socket index or op input name.
    struct Link {
        uint32_t From, To;
        uint16_t Socket;
        std::string_view Input{};
        std::optional<uint16_t> Output{};
    };
    std::variant<PrimitiveParameters, MeshSource> Shape;
    std::vector<Node> Nodes;
    std::vector<Link> Links;
    uint32_t Display;
    std::function<void(GraphFixture &, uint32_t)> Prepare{};
};
struct BuiltGraph {
    state::Entity Mesh;
    std::vector<state::Entity> Nodes;
};
inline BuiltGraph Build(GraphFixture &f, const GraphDescription &graph) {
    const auto *primitive = std::get_if<PrimitiveParameters>(&graph.Shape);
    const auto mesh = !primitive ? f.AddSourced(std::get<MeshSource>(graph.Shape)).first : graph.Prepare ? f.AddPrepared(*primitive, graph.Prepare) :
                                                                                                           f.AddMesh(*primitive);
    BuiltGraph built{mesh, {f.Node(mesh, 0u)}};
    for (const auto &[kind, updates] : graph.Nodes) built.Nodes.push_back(f.Append(mesh, kind, updates));
    for (const auto [from, to, socket, input, output] : graph.Links) f.Do(action::nodes::Link{mesh, built.Nodes[from], output.value_or(f.Out(built.Nodes[from])), built.Nodes[to], input.empty() ? socket : f.OpSocket(built.Nodes[to], input)});
    f.Do(action::nodes::SetDisplay{mesh, built.Nodes[graph.Display]});
    return built;
}

// Return the edited clone and kernel selection.
struct Kernel {
    Shape Output, Selected;
};
Kernel Reference(GraphFixture &f, uint32_t id, auto &&edit) {
    auto &meshes = f.Store();
    meshes.PlanClone(Mesh{meshes, id});
    meshes.CommitReserves();
    CloneCopies copies;
    const auto clone = meshes.CloneMeshes(copies, std::array{id}, true).front();
    mtl::ComputeChain chain{meshes.BufferContext()};
    copies.Encode(chain, GetMeshPipelines(f.R));
    chain.Submit();
    meshes.RebuildSelectionIndex(std::array{clone});
    f.Audit();
    const GeometrySelection selected = edit(clone);
    Kernel kernel{Describe(meshes, clone), Describe(meshes, clone, selected)};
    meshes.Release(clone);
    f.Commit("Release reference");
    return kernel;
}
Shape EditedSource(GraphFixture &f, state::Entity mesh, auto &&edit) {
    return f.WithSource(mesh, [&](uint32_t id) {
        edit(id);
        return Describe(f.Store(), id);
    });
}

inline bool Facing(const Mesh &mesh, he::FH face, vec3 eye) { return face && Dot(test::Normal(mesh, face), eye - test::Centroid(mesh, face)) > 0.f; }
inline std::vector<vec3> FacingFaceCenters(const Mesh &mesh, vec3 eye) {
    std::vector<vec3> centers;
    for (const auto face : mesh.faces())
        if (Facing(mesh, face, eye)) centers.push_back(test::Centroid(mesh, face));
    return centers;
}

// Return the displayed volume or -1 for an open surface.
inline double OutputVolume(GraphFixture &f, state::Entity mesh) { return test::EnclosedVolume(Mesh{f.Store(), f.Output(mesh)}).value_or(-1.0); }

inline GeometrySelection PublishedKernel(GraphFixture &f, uint32_t clone, MeshTopologyTask task) {
    task.SourceId = clone;
    PublishStoreSelection(task);
    f.Run(clone, {task});
    return EditorGeometrySelection(f.Store(), clone);
}

void TestOperators(GraphFixture &f, GraphFixture &other);
