#include "GraphFixture.h"
#include "TopologyCases.h"
#include "action/Audio.h"
#include "action/Scene.h"
#include "action/Timeline.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "animation/MorphWeights.h"
#include "armature/Armature.h"
#include "audio/AudioGraphRender.h"
#include "audio/AudioSystem.h"
#include "audio/ModalModes.h"
#include "audio/ScenePlayback.h"
#include "audio/WavWriter.h"
#include "editor/AudioIntegration.h"
#include "editor/AudioJobs.h"
#include "editor/PosedVertex.h"
#include "graph/AudioGraphs.h"
#include "graph/ModelResults.h"
#include "graph/OccurrenceImages.h"
#include "mesh/Unsubdivide.h"
#include "ml/Models.h"
#include "physics/PhysicsSystem.h"
#include "project/HistoryUi.h"
#include "render/MaterialComponents.h"
#include "usd/Scene.h"
#include "usd/SceneExport.h"
#include "viewport/FrameState.h"
#include "viewport/ViewCameraOps.h"
#include <imgui_internal.h>
#include <thread>

using boost::ut::expect, boost::ut::fatal;

namespace {
using namespace graph;
using action::UpdateOf;
using action::nodes::AddNode, action::nodes::DeleteNodes, action::nodes::DuplicateNodes, action::nodes::InsertNode, action::nodes::Link, action::nodes::SelectItems, action::nodes::SetTextParameter, action::nodes::SetDisplay, action::nodes::SetInlineSelection;
using ::test::Op, ::test::Patchwork, ::test::Region, ::test::SelectionWhere, ::test::TopologyCases;

std::vector<Corner> SourcePoints(GraphFixture &f, state::Entity mesh_entity, auto &&transform) {
    return f.WithSource(mesh_entity, [&](uint32_t id) {
        const Mesh mesh{f.Store(), id};
        std::vector<Corner> points;
        for (const auto v : mesh.vertices()) {
            const auto p = transform(*v, test::Position(mesh, v));
            points.push_back({p.x, p.y, p.z});
        }
        std::ranges::sort(points);
        return points;
    });
}
// Match each corner to one of the sorted corners `b`. Rounding can swap corners with nearly equal coordinates in the order.
bool Near(const std::vector<Corner> &a, const std::vector<Corner> &b, float tolerance = 1e-5f) {
    return a.size() == b.size() && std::ranges::all_of(a, [&](const Corner &p) {
               const auto first = std::ranges::lower_bound(b, p[0] - tolerance, {}, [](const Corner &q) { return q[0]; });
               const auto last = std::ranges::upper_bound(first, b.end(), p[0] + tolerance, {}, [](const Corner &q) { return q[0]; });
               return std::any_of(first, last, [&](const Corner &q) { return std::abs(p[1] - q[1]) < tolerance && std::abs(p[2] - q[2]) < tolerance; });
           });
}
std::vector<Corner> ShapePositions(const auto &shape) {
    std::vector<Corner> points;
    for (const auto p : primitive::CreateMesh(shape).Data.Positions) points.push_back({p.x, p.y, p.z});
    std::ranges::sort(points);
    return points;
}

// Exercise scalar parameters through the panel's update path within each field's bounds.
template<typename K> void SweepParameters(GraphFixture &f, state::Entity node) {
    const auto before = f.R.get<const K>(node);
    field::ForEach(before, [&]<size_t I>(const auto &member, std::integral_constant<size_t, I>) {
        using T = std::remove_cvref_t<decltype(member)>;
        const auto offset = uint16_t(reinterpret_cast<const std::byte *>(&member) - reinterpret_cast<const std::byte *>(&before));
        const auto update = [&](auto value) { f.Do(action::Update<decltype(value)>{node, state::Key<K>(), offset, value}); };
        if constexpr (std::same_as<T, bool>) {
            update(!member);
        } else if constexpr (std::is_enum_v<T>) {
            if constexpr (field::EnumCount<T> > 0u) {
                const auto &values = field::EnumValues<T>;
                const auto next = values[size_t(std::ranges::find(values, member) - values.begin() + 1u) % values.size()];
                update(std::underlying_type_t<T>(next));
            }
        } else if constexpr (std::is_arithmetic_v<T>) {
            const auto step = std::is_floating_point_v<T> ? T(Specs<K>.ByIndex[I].Speed * 25.f) : T(1);
            update(T(member + step));
            update(T(member - step));
        }
    });
}
void SweepParameters(GraphFixture &f, state::Entity node, uint16_t kind) {
    VisitKind(kind, [&]<typename K> {
        if constexpr (!std::is_empty_v<K>) SweepParameters<K>(f, node);
    });
}
GeometrySelection LiveHandles(const MeshStore &meshes, uint32_t id, const InlineSelection &selection) {
    GeometrySelection handles;
    for (const auto [element, selected, listed] : {std::tuple{Element::Vertex, &selection.Vertices, &handles.Vertices}, std::tuple{Element::Edge, &selection.Edges, &handles.Edges}, std::tuple{Element::Face, &selection.Faces, &handles.Faces}}) {
        ForEachSelectedBlock(*selected, [&](uint32_t local, const SelectionBlock &words) {
            for (uint32_t slot = 0u; slot < MeshElementBlockSize; ++slot) {
                const auto handle = local * MeshElementBlockSize + slot;
                if (words[slot / 32u] >> (slot % 32u) & 1u && meshes.IsLiveElement(id, element, ElementHandle{handle})) listed->push_back(handle);
            }
        });
    }
    return handles;
}
bool Enters(std::span<const vec2> path, const CanvasGeometry::Rect &rect) {
    constexpr float Inset{1e-3f};
    constexpr int Pieces{32};
    const auto im = [](vec2 p) { return ImVec2{p.x, p.y}; };
    for (size_t i = 1u; i < path.size(); i += 3u) {
        auto a = im(path[i - 1u]);
        for (int k = 1; k <= Pieces; ++k) {
            const auto b = ImBezierCubicCalc(im(path[i - 1u]), im(path[i]), im(path[i + 1u]), im(path[i + 2u]), float(k) / float(Pieces));
            float enter = 0.f, leave = 1.f;
            for (const auto [p, q] : {std::pair{a.x - b.x, a.x - rect.Min.x - Inset}, std::pair{b.x - a.x, rect.Max.x - Inset - a.x}, std::pair{a.y - b.y, a.y - rect.Min.y - Inset}, std::pair{b.y - a.y, rect.Max.y - Inset - a.y}}) {
                if (p == 0.f) leave = q < 0.f ? -1.f : leave;
                else if (p < 0.f) enter = std::max(enter, q / p);
                else leave = std::min(leave, q / p);
            }
            if (enter <= leave) return true;
            a = b;
        }
    }
    return false;
}
bool Overlap(const CanvasGeometry::Rect &a, const CanvasGeometry::Rect &b) { return a.Min.x < b.Max.x && b.Min.x < a.Max.x && a.Min.y < b.Max.y && b.Min.y < a.Max.y; }

void CheckSubgraphWires(const state::Registry &a, state::Entity page) {
    const auto view = ProjectGraph(a, page, {});
    for (uint32_t n = 0u; n < view.Nodes.size(); ++n) {
        const auto entity = view.Nodes[n].Item;
        for (uint16_t slot = 0u; slot < InputsOf(view, n); ++slot) {
            const auto wire = view.Wires[view.InputFirst[n] + slot];
            const auto authored = InputOf(a, entity, a.any_of<SubgraphNode, Subgraph>(entity) ? SocketId(view, n, slot) : slot);
            expect(authored == (wire.FromNode == NoNode ? SocketLink{} : SocketLink{view.Nodes[wire.FromNode].Item, SocketId(view, wire.FromNode, wire.FromSocket)}));
        }
    }
}
// Require identical successive read-only frames because scrollbars depend on prior content size and affect wrapping.
std::vector<std::byte> Settled(Fixture &f, PanelContext &panels) {
    auto drawn = DrawPanels(f, panels);
    for (int frame = 0; frame < 4; ++frame) {
        auto next = DrawPanels(f, panels);
        if (next == drawn) break;
        drawn = std::move(next);
    }
    return drawn;
}
std::vector<float> Texels(MTL::Texture *image) {
    const auto format = image->pixelFormat();
    const auto stride = format == MTL::PixelFormatR32Float ? 1u : format == MTL::PixelFormatRG32Float ? 2u :
                                                                                                        4u;
    const auto width = uint32_t(image->width()), height = uint32_t(image->height());
    std::vector<float> texels(size_t(width) * height * stride);
    image->getBytes(texels.data(), width * stride * sizeof(float), MTL::Region::Make2D(0, 0, width, height), 0);
    return texels;
}
} // namespace

// Compare single-source topology chains against kernel results on a clone, passing inputs through faulted nodes.
void GraphFixture::CheckStep() {
    auto &meshes = Store();
    bool cloned = false;
    for (const auto [mesh, plan] : R.view<const CookPlan>().each()) {
        if (plan.ResultNode == NoNode) continue;
        const auto upstream = Upstream(plan, plan.ResultNode, [](uint32_t) { return true; });
        std::optional<SourceState> source;
        std::vector<NodeRecord> path;
        bool runs = true;
        for (const auto n : plan.Order) {
            if (!upstream[n]) continue;
            // The kernel reference supports only geometry links and excludes constants.
            const auto inputs = std::span{plan.Inputs}.subspan(plan.InputFirst[n], plan.InputFirst[n + 1] - plan.InputFirst[n]);
            if (std::ranges::any_of(inputs, [](const auto &input) { return input.Constant.has_value(); }) || std::ranges::any_of(inputs.subspan(std::min<size_t>(1u, inputs.size())), [](const auto &input) { return input.FromNode != NoNode; })) runs = false;
            const auto &[node, kind, parent, in_builtin_subgraph] = plan.Nodes[n];
            // Read built-in parameters from the built-in subgraph registry.
            if (in_builtin_subgraph) {
                runs = false;
                break;
            }
            if (kind == KindOf<graph::Extrude> && R.get<const graph::Extrude>(node).OffsetScale != 0.f) runs = false;
            if (kind == KindOf<graph::Source> && !source) source = R.get<const SourceState>(node);
            else if (std::ranges::contains(TopologyCases, std::optional{kind}, &::test::TopologyCase::Kind)) path.push_back(plan.Nodes[n]);
            else runs = false;
        }
        // Missing Source meshes preclude kernel comparison.
        if (!runs || !source || path.empty() || (source->State == store::Hash128{} && !meshes.TryGet(source->StoreId))) continue;
        const auto id = CloneSource(*source);
        cloned = true;
        for (const auto &[node, kind, parent, in_builtin_subgraph] : path) {
            if (Fault(node)) continue;
            const auto *inline_selection = R.try_get<const InlineSelection>(node);
            const auto listed = inline_selection && !inline_selection->All ? std::optional{LiveHandles(meshes, id, *inline_selection)} : std::nullopt;
            const TopologyInput input{
                .In = listed ? std::optional<SelectionSource>{*listed} : std::nullopt,
                .Domain = inline_selection ? inline_selection->Domain : Element::Vertex,
            };
            // Reproduce GPU planning for hull and beautify on the CPU.
            const Mesh record{meshes, id};
            const auto selection = listed ? *listed : AllHandles(record);
            std::vector<MeshTopologyTask> tasks;
            VisitKind(kind, [&]<typename K> {
                if constexpr (std::same_as<K, action::mesh::ConvexHull>) {
                    tasks = ConvexHullTasks(R, record, selection);
                } else if constexpr (std::same_as<K, action::mesh::BeautifyFaces>) {
                    if (auto task = BeautifyFaceTask(R, record, selection)) tasks.push_back(std::move(*task));
                } else if constexpr (requires(const K &p) { PlanTopology(R, p, id, input); }) {
                    auto planned = PlanTopology(R, R.get<const K>(node), id, input);
                    if constexpr (std::same_as<decltype(planned), MeshTopologyTask>) tasks.push_back(std::move(planned));
                    else if (planned) tasks.push_back(std::move(*planned));
                }
            });
            if (!tasks.empty()) ExecuteGeometryTopologyStages(R, tasks);
        }
        expect(Describe(meshes, id) == Shaped(mesh));
        meshes.Release(id);
    }
    // Restore the pre-clone mesh storage from the current history node.
    if (cloned) P->History.Revert();
    if (EveryStep) CheckEnd();
}

// Compare retained and rebuilt pages and require identical interactive and read-only panels without document changes.
// Check automatic layout for overlaps, wires crossing unrelated nodes and discrepancies with authored subgraph links.
void GraphFixture::CheckCanvas() {
    auto &panels = *Panels;
    const auto document = P->History.MaterializeLive();
    const auto kept = Settled(*this, panels);
    panels.Nodes.Page.reset();
    expect(Settled(*this, panels) == kept) << "the kept page differs from a page built from nothing";
    // Use a separate panel to preserve the current page.
    NodesPanel pages_panel{{"Nodes"}};
    std::swap(panels.Nodes, pages_panel);
    std::vector<std::pair<state::Entity, std::vector<state::Entity>>> pages{{state::Document, {}}};
    for (const auto scene : SortedEntities(R.view<const Scene>())) pages.push_back({scene, {}});
    for (const auto graph : SortedEntities(R.view<const GraphNodes>())) {
        pages.push_back({graph, {}});
        for (const auto node : NodesOf(R, graph))
            if (R.all_of<SubgraphNode>(node)) pages.push_back({graph, {node}});
    }
    for (const auto &[graph, path] : pages) {
        EnterGraph(panels.Nodes, graph, state::Null, path);
        Settled(*this, panels);
        const auto drawn = DrawPanels(*this, panels, true);
        expect(DrawPanels(*this, panels) == drawn) << "interactive and read-only drawing differ";
        const auto page = path.empty() ? graph : path.back();
        const auto subgraph = R.all_of<SubgraphNode>(page) ? SubgraphOf(R, page) : SubgraphRef{&R, R.all_of<Subgraph>(page) ? page : state::Null};
        if (subgraph.Entity != state::Null) CheckSubgraphWires(*subgraph.Registry, subgraph.Entity);
        if (subgraph.Entity != state::Null ? subgraph.Registry->all_of<GraphLayout>(subgraph.Entity) : R.all_of<GraphLayout>(graph)) continue;
        const auto geometry = DrawnGeometry(R, panels.Nodes);
        auto cells = geometry.Nodes;
        cells.append_range(geometry.Lanes);
        for (size_t i = 0u; i < cells.size(); ++i) {
            for (size_t j = i + 1u; j < cells.size(); ++j) expect(!Overlap(cells[i], cells[j]));
        }
        for (const auto &wire : geometry.Wires) {
            for (uint32_t n = 0u; n < geometry.Nodes.size(); ++n) {
                if (n != wire.From && n != wire.To) expect(!Enters(wire.Path, geometry.Nodes[n]));
            }
        }
    }
    std::swap(panels.Nodes, pages_panel);
    expect(P->History.MaterializeLive() == document) << "drawing changed the document";
}

// Compare meshes, bakes and filtered images with fresh evaluations and restore cached images afterward.
void GraphFixture::CheckFreshCooks() {
    auto &images = CurrentImages(R);
    auto kept = std::exchange(images.Images, {});
    std::vector<state::Entity> drawn;
    for (const auto [mesh, plan] : R.view<const CookPlan>().each()) {
        // Include placement rows only when evaluation publishes placements.
        const auto *placements = R.try_get<const GraphPlacements>(mesh);
        if (plan.ResultNode != NoNode && DrawnStoreId(R, mesh) && (!placements || placements->Transforms.empty())) drawn.push_back(mesh);
    }
    std::ranges::sort(drawn);
    if (!drawn.empty()) {
        FrameReader{R, drawn}.Read(R.get<const TimelinePlayback>(state::Document).CurrentFrame, [&](std::span<const uint32_t> records) {
            for (size_t i = 0; i < drawn.size(); ++i) {
                const auto fresh = records[i] == InvalidOffset ? Shape{} : Describe(Store(), records[i]);
                expect(fresh == Shaped(drawn[i])) << "mesh" << state::Index(drawn[i]) << "draws a stale cook";
            }
        });
    }
    WaitForRender(R);
    for (const auto &[key, outputs] : kept) {
        const auto held = outputs.Images.empty() ? std::vector<OccurrenceImage>(1u) : outputs.Images;
        for (uint32_t output = 0u; output < held.size(); ++output) {
            const auto fresh = OccurrenceImageOf(R, key.first, key.second, output);
            expect(fresh.has_value() == (held[output].Views != nullptr)) << "graph" << state::Index(key.first) << "keeps a stale image";
            if (fresh && held[output].Views) expect(Texels(*held[output].Views->Texture) == Texels(fresh->Image)) << "graph" << state::Index(key.first) << "keeps a stale image";
        }
        expect(OccurrenceTextOf(R, key.first, key.second) == held.front().Text) << "graph" << state::Index(key.first) << "keeps a stale text";
    }
    images.Images = std::move(kept);
    // Refresh layout after restore unless rendering already did so for image comparison.
    if (!::Render) {
        P->Settle();
        LayOutMeshes(R);
    }
}

namespace {
// Compare operators and generators with their reference outputs and require evaluation of only the requested branch.
void OperatorKinds(GraphFixture &f, Fixture &other) {
    // Run shared scenarios once under the first matching row.
    for (const auto &c : TopologyCases) {
        const auto kind = c.Kind;
        if (!kind || &c != &*std::ranges::find(TopologyCases, kind, &::test::TopologyCase::Kind)) continue;
        Scenario(f, other, std::string{c.Name}, [kind](GraphFixture &f) {
            const auto &meshes = f.Store();
            const auto mesh = f.AddSourced({.Data = Patchwork()}).first;
            const auto source = f.SourceOf(mesh);
            const auto entity = f.Append(mesh, *kind);
            f.Do(SetInlineSelection{entity, std::make_unique<InlineSelection>(SelectionOf(Region(Mesh{meshes, f.Output(mesh)}), Element::Vertex))});
            f.Route(mesh, {f.Node(mesh, 0u), entity});
            SweepParameters(f, entity, *kind);
            expect(f.SourceOf(mesh) == source);
        });
    }
    // Generator kinds follow PrimitiveParameters' alternatives.
    for (const PrimitiveParameters shape : {PrimitiveParameters{primitive::Plane{}}, PrimitiveParameters{primitive::Circle{}}, PrimitiveParameters{primitive::Cube{}}, PrimitiveParameters{primitive::IcoSphere{}}, PrimitiveParameters{primitive::UVSphere{}}, PrimitiveParameters{primitive::QuadSphere{}}, PrimitiveParameters{primitive::Torus{}}, PrimitiveParameters{primitive::Cylinder{}}}) {
        Scenario(f, other, std::visit([]<typename K>(const K &) { return std::string{field::TypeLabel<K>.c_str()}; }, shape), [shape](GraphFixture &f) {
            auto &meshes = f.Store();
            const auto mesh = f.AddMesh(primitive::Plane{});
            const auto source = f.SourceOf(mesh);
            const auto generator = f.Append(mesh, uint16_t(KindOf<primitive::Plane> + shape.index()));
            const auto subdivide = f.Append(mesh, KindOf<action::mesh::Subdivide>);
            f.Route(mesh, {generator, subdivide});
            // Request UVs through a material that samples them.
            const auto texcoords = [&] { return meshes.FindTexcoords(f.Output(mesh), "st") != InvalidOffset; };
            expect(!texcoords());
            f.Do(action::object::AddMaterial{0u, mesh});
            const auto material = MaterialAt(f.R, meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(f.Output(mesh)).PrimitiveMaterials)[0]);
            constexpr auto strength = uint16_t(offsetof(PBRMaterial, Anisotropy) + offsetof(Anisotropy, Strength));
            f.Do(action::object::UpdateMaterial<float>{material, strength, .5f});
            expect(texcoords());
            const Mesh output{meshes, f.Output(mesh)};
            const auto corner_uvs = test::Texcoords(meshes, f.Output(mesh));
            for (const auto face : output.faces()) {
                const auto uvs = test::FaceHalfedges(output, face) | std::views::transform([&](Mesh::HH h) { return corner_uvs[*h]; }) | std::ranges::to<std::vector>();
                float twice_area = 0.f;
                for (size_t i = 0; i < uvs.size(); ++i) twice_area += uvs[i].x * uvs[(i + 1) % uvs.size()].y - uvs[(i + 1) % uvs.size()].x * uvs[i].y;
                expect(std::ranges::all_of(uvs, [](vec2 uv) { return uv.x >= 0.f && uv.x <= 1.f && uv.y >= 0.f && uv.y <= 1.f; }));
                expect(twice_area != 0.f);
            }
            f.Do(action::object::UpdateMaterial<float>{material, strength, 0.f});
            expect(!texcoords());
            const auto generated = CreateMesh(f.R, primitive::CreateMesh(shape)).StoreId;
            const auto reference = Reference(f, generated, [&](uint32_t clone) {
                                       f.Run(clone, {Op(MeshTopologyOp::Subdivide, 1.f, TopologyFlagSelectAll)});
                                       return GeometrySelection{};
                                   }).Output;
            meshes.Release(generated);
            f.Commit("Release generated");
            expect(f.Shaped(mesh) == reference);
            expect(f.SourceOf(mesh) == source);
        });
    }
    Scenario(f, other, "FanOut", [](GraphFixture &f) {
        const auto mesh = f.AddMesh(primitive::Plane{});
        const auto source = f.SourceOf(mesh);
        const auto first = f.Append(mesh, KindOf<graph::Extrude>, {From(0u, f.Node(mesh, 0u))});
        const auto second = f.Append(mesh, KindOf<graph::Extrude>, {From(0u, f.Node(mesh, 0u))});
        for (const auto read : {first, second}) {
            f.Do(SetDisplay{mesh, read});
            expect(!f.Fault(first) && !f.Fault(second));
            expect(f.SourceOf(mesh) == source);
        }
    });
}

struct GraphCase {
    state::Entity Mesh;
    std::function<void(GraphFixture &)> Oracle{};
    std::function<void(GraphFixture &, state::Entity)> Edit{};
};
struct GraphRow {
    std::string_view Name;
    GraphCase (*Build)(GraphFixture &);
};
// Replace per-element program calls with stored reads on the consumer's domain using the same default.
struct CalledInput {
    uint32_t Link;
    OpLiteral Default;
    AttributeDomain Domain{AttributeDomain::Vertex};
};
struct GraphData {
    std::string_view Name;
    GraphDescription Description;
    void (*Oracle)(GraphFixture &, const BuiltGraph &);
    void (*Edit)(GraphFixture &, state::Entity);
    std::optional<CalledInput> Called{};
    std::optional<uint32_t> Faces{}, EditedFaces{};
};

// Require equal initial output and independent edits after duplication.
void Survives(GraphFixture &f, Fixture &other, std::string_view name, auto &&build) {
    Scenario(f, other, std::string{name}, [&build](GraphFixture &f) {
        auto &r = f.R;
        const auto graph = build(f);
        const auto mesh = graph.Mesh;
        if (graph.Oracle) graph.Oracle(f);
        if (!graph.Edit) return;
        const auto output = f.Shaped(mesh);
        f.Do(action::selection::Select{f.Object(mesh)});
        f.Do(action::object::Duplicate{});
        const auto copy = r.get<const ObjectGeometry>(FindActiveEntity(r)).Entity;
        expect(copy != mesh && f.Output(copy) != f.Output(mesh) && f.Shaped(copy) == output);
        graph.Edit(f, copy);
        expect(f.Shaped(copy) != output && f.Shaped(mesh) == output);
    });
}

vec3 OffsetOf(uint32_t v) { return {float(v % 7u), 1.f, -float(v % 3u)}; }
bool RestMatches(GraphFixture &f, state::Entity mesh) {
    const auto &meshes = f.Store();
    const auto id = f.Output(mesh);
    const auto rest = meshes.FindAttribute(id, "rest");
    if (rest == InvalidOffset) return false;
    const auto view = meshes.AttributeView<vec3>(rest);
    const Mesh output{meshes, id};
    for (const auto v : output.vertices()) {
        const auto d = view[*v] - test::Position(output, v);
        if (std::abs(d.x) >= 1e-5f || std::abs(d.y) >= 1e-5f || std::abs(d.z) >= 1e-5f) return false;
    }
    return true;
}

// Keep columns through x = last and the cells between them on the centered 8 × 8 grid.
void ExpectColumnsThrough(GraphFixture &f, state::Entity mesh, int last) {
    const Mesh output{f.Store(), f.Output(mesh)};
    const auto columns = uint32_t(last + 5);
    expect(output.VertexCount() == 9u * columns && output.FaceCount() == 8u * (columns - 1u)) << "vertices" << output.VertexCount() << "faces" << output.FaceCount();
    for (const auto v : output.vertices()) expect(test::Position(output, v).x <= float(last)) << "vertex x" << test::Position(output, v).x;
}

std::vector<uint16_t> PortIds(const state::Registry &r, state::Entity use) {
    std::vector<uint16_t> ids;
    for (const auto &port : InterfaceOf(r, use)->Ports) ids.push_back(port.Id);
    return ids;
}
// Connect the cube and intersecting bar to the first two ports and display the third.
std::pair<state::Entity, std::vector<uint16_t>> CubeAndBarInto(GraphFixture &f, BuiltinSubgraphId builtin) {
    const auto mesh = f.AddMesh(primitive::Cube{});
    const auto source = f.Node(mesh, 0u);
    const auto box = f.Append(mesh, KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{2.f, .5f, .5f})});
    f.Do(AddNode{mesh, action::nodes::BuiltinSubgraphNode{builtin}});
    const auto node = ActiveNodeOf(f.R, mesh);
    expect(SubgraphNodeName(f.R, node) == BuiltinSubgraphs[size_t(builtin)].Name);
    const auto ports = PortIds(f.R, node);
    f.Do(Link{mesh, source, f.Out(source), node, ports[0]});
    f.Do(Link{mesh, box, f.Out(box), node, ports[1]});
    f.Do(SetDisplay{mesh, node, ports[2]});
    return {mesh, ports};
}

template<AttributeScalar T, AttributeDomain D = AttributeDomain::Vertex>
uint32_t AddValues(MeshStore &meshes, uint32_t id, std::string_view name, auto &&value, AttributeValue fallback = {}) {
    const auto attribute = meshes.AddAttribute(id, D, AttributeTypeOf<T>, name, fallback).value();
    const Mesh mesh{meshes, id};
    const auto set = [&](auto handle) {
        const T v = value(mesh, handle);
        meshes.SetAttribute<T>(attribute, *handle, std::span{&v, 1u});
    };
    if constexpr (D == AttributeDomain::Vertex) {
        for (const auto v : mesh.vertices()) set(v);
    } else {
        for (const auto face : mesh.faces()) set(face);
    }
    return attribute;
}

void AddOffsets(GraphFixture &f, uint32_t source) {
    AddValues<vec3>(f.Store(), source, "offset", [](const Mesh &, he::VH v) { return OffsetOf(*v); });
}
void AddWeights(GraphFixture &f, uint32_t source) {
    AddValues<float>(f.Store(), source, "weight", [](const Mesh &, he::VH) { return 5.f; }, AttributeValue{std::bit_cast<uint32_t>(-1.f), 0u, 0u, 0u});
}
void AddHeightHeat(GraphFixture &f, uint32_t source) {
    AddValues<float>(f.Store(), source, "heat", [](const Mesh &m, he::VH v) { return test::Position(m, v).z; });
}
void AddFaceHeat(GraphFixture &f, uint32_t source) {
    AddValues<float, AttributeDomain::Face>(f.Store(), source, "heat", [](const Mesh &, he::FH) { return 1.f; });
}

void MoveFirstVertex(GraphFixture &f, uint32_t source) {
    const PositionOperationTarget target{.StoreId = source, .Selection = GeometrySelection{.Vertices = {**Mesh{f.Store(), source}.vertices().begin()}}};
    ExecuteGeometryPositions(f.R, target, PositionEditOp::Transform, 1.f, 1u, {.Transform = PositionTransform{.Delta = {.P = {.3f, -.5f, .1f}}}});
}

void ExpectUpperExtruded(GraphFixture &f, const BuiltGraph &g) {
    const auto &meshes = f.Store();
    const auto extruded = EditedSource(f, g.Mesh, [&](uint32_t clone) {
        const Mesh cube{meshes, clone};
        const auto upper = SelectionWhere(cube, [&](he::VH v) { return test::Position(cube, v).z > 0.f; });
        expect(upper.Faces.size() == 1u);
        f.Run(clone, {{.Op = MeshTopologyOp::ExtrudeRegion, .Selection = upper}});
    });
    expect(f.Shaped(g.Mesh) == extruded);
}
std::pair<uint32_t, uint32_t> OuterInner(GraphFixture &f, state::Entity mesh) {
    uint32_t outer = 0u, inner = 0u;
    for (const auto p : f.Shaped(mesh).Vertices) {
        const auto radius = std::sqrt(p[0] * p[0] + p[2] * p[2]);
        if (radius > 1.001f) ++outer;
        if (radius < .999f) ++inner;
    }
    return {outer, inner};
}
void ExpectJoinedDefaults(GraphFixture &f, const BuiltGraph &g) {
    const auto &meshes = f.Store();
    const auto [vertices, faces] = f.WithSource(g.Mesh, [&](uint32_t source) {
        const Mesh single{meshes, source};
        return std::pair{single.VertexCount(), single.FaceCount()};
    });
    const auto id = f.Output(g.Mesh);
    const Mesh joined{meshes, id};
    expect(joined.VertexCount() == 2u * vertices && joined.FaceCount() == 2u * faces);
    const auto view = meshes.AttributeView<float>(meshes.FindAttribute(id, "weight"));
    std::array<uint32_t, 2> weights{};
    for (const auto v : joined.vertices()) {
        if (view[*v] == 5.f) ++weights[0];
        else if (view[*v] == -1.f) ++weights[1];
    }
    expect(weights[0] == vertices && weights[1] == vertices);
}
void ExpectSmoothedTowardSphere(GraphFixture &f, const BuiltGraph &g) {
    const auto coarse = f.WithSource(g.Mesh, [&](uint32_t id) { return test::EnclosedVolume(Mesh{f.Store(), id}).value_or(-1.0); });
    const Mesh output{f.Store(), f.Output(g.Mesh)};
    const auto volume = test::EnclosedVolume(output).value_or(-1.0), sphere = 4.0 / 3.0 * std::numbers::pi;
    expect(output.HasClosedSurface() && volume > coarse && std::abs(volume - sphere) < .5 * std::abs(coarse - sphere)) << "coarse" << coarse << "smoothed" << volume;
}
void ExpectSphere(GraphFixture &f, state::Entity mesh, double radius) {
    const Mesh output{f.Store(), f.Output(mesh)};
    const auto volume = test::EnclosedVolume(output).value_or(-1.0), expected = 4.0 / 3.0 * std::numbers::pi * radius * radius * radius;
    expect(output.HasClosedSurface() && std::abs(volume - expected) < .03 * expected) << "volume" << volume << "vs" << expected;
}
// One Catmull-Clark level yields 24 quads at corner coordinates ±5/9 with interpolated heat.
void ExpectCatmullClarkCube(GraphFixture &f, const BuiltGraph &g) {
    const Mesh output{f.Store(), f.Output(g.Mesh)};
    expect(output.VertexCount() == 26u && output.FaceCount() == 24u) << "vertices" << output.VertexCount() << "faces" << output.FaceCount();
    const auto heat = f.Store().FindAttribute(f.Output(g.Mesh), "heat");
    expect(heat != InvalidOffset);
    uint32_t corners = 0u, edge_points = 0u, face_points = 0u;
    for (const auto v : output.vertices()) {
        const auto p = test::Position(output, v);
        const auto magnitudes = std::array{std::abs(p.x), std::abs(p.y), std::abs(p.z)};
        const auto zeros = std::ranges::count_if(magnitudes, [](float m) { return m < 1e-6f; });
        if (zeros == 0u) corners += std::ranges::all_of(magnitudes, [](float m) { return std::abs(m - 5.f / 9.f) < 1e-5f; });
        if (zeros == 1u) edge_points += std::ranges::count_if(magnitudes, [](float m) { return std::abs(m - .75f) < 1e-5f; }) == 2;
        if (zeros == 2u) face_points += std::ranges::any_of(magnitudes, [](float m) { return std::abs(m - 1.f) < 1e-5f; });
        if (heat != InvalidOffset) expect(std::abs(f.Store().AttributeView<float>(heat)[*v] - p.z) < 1e-5f) << "heat at" << p.z;
    }
    expect(corners == 8u && edge_points == 12u && face_points == 6u) << corners << edge_points << face_points;
}
void ExpectOneFaceOfArea(GraphFixture &f, state::Entity mesh, double expected) {
    const Mesh output{f.Store(), f.Output(mesh)};
    double area = 0.0;
    for (const auto face : output.faces()) area += Length(test::AreaVector(output, face));
    expect(output.FaceCount() == 1u && std::abs(area - expected) < 1e-3 * expected) << "faces" << output.FaceCount() << "area" << area << "vs" << expected;
}
void ExpectSourceInstances(GraphFixture &f, const BuiltGraph &g) {
    const auto &r = f.R;
    const auto plane = ShapePositions(primitive::Plane{});
    const auto &placements = r.get<const GraphPlacements>(g.Mesh);
    expect(!f.Fault(g.Nodes[2]));
    expect(fatal(placements.Transforms.size() == plane.size()));
    const auto instanced = placements.MeshEntity;
    const auto placed = r.get<const MeshHandle>(instanced).StoreId;
    expect(instanced != g.Mesh && placed != f.Output(g.Mesh) && Near(Describe(f.Store(), placed).Vertices, plane));
    expect(Near(SourcePoints(f, g.Mesh, [](uint32_t, vec3 p) { return p; }), plane) && f.Shaped(g.Mesh).Vertices != plane);
}
void UnlinkInstance(GraphFixture &f, state::Entity mesh) {
    const auto instancer = f.Node(mesh, 2u);
    f.Do(action::nodes::Unlink{mesh, instancer, 1u});
    expect(f.Fault(instancer) == NodeFault::NoMesh);
    const Mesh points{f.Store(), f.Output(mesh)};
    const auto *placements = f.R.try_get<const GraphPlacements>(mesh);
    expect(points.VertexCount() == 4u && points.FaceCount() == 0u && (!placements || placements->Transforms.empty()));
}
// Exercise Delete across joined inputs sharing a single block.
void ExpectJoinedSelection(GraphFixture &f, const BuiltGraph &g) {
    const auto &meshes = f.Store();
    expect(!f.Fault(g.Nodes[5]) && !f.Fault(g.Nodes[6]));
    const auto id = f.Output(g.Mesh);
    expect(meshes.Get(id).Vertices.Blocks.Values.Count == 1u);
    const Mesh output{meshes, id};
    expect(output.VertexCount() == 12u);
    for (const auto v : output.vertices()) expect(test::Position(output, v).y < 1.5f);
}

// Move a vertex before recording the sphere's Source state to test a position-dependent inset.
GraphCase CapInset(GraphFixture &f) {
    const auto [mesh, nodes] = Build(f, {primitive::UVSphere{.Slices = 128u, .Stacks = 64u}, {{"position"}, {"extract", {Literal("index", 1)}}, {"ifgreater", {Literal("value2", .9f)}}, {KindOf<action::mesh::Inset>}}, {{1, 2, 0, "in"}, {2, 3, 0, "value1"}, {3, 4, 1}, {0, 4, 0}}, 4, MoveFirstVertex});
    const auto inset = nodes[4];
    const auto first = f.Shaped(mesh);
    const auto set = [&](float thickness) {
        f.Do(UpdateOf<&action::mesh::Inset::Thickness>(inset, thickness));
        return f.Shaped(mesh);
    };
    set(.05f);
    set(.2f);
    const auto thin = set(.01f);
    expect(set(action::mesh::Inset{}.Thickness) == first);
    f.Undo();
    expect(f.Shaped(mesh) == thin);
    set(.03f);
    set(.06f);
    return {
        mesh,
        [mesh](GraphFixture &f) {
            const auto inset = EditedSource(f, mesh, [&](uint32_t clone) {
                const Mesh sphere{f.Store(), clone};
                const auto cap = SelectionWhere(sphere, [&](he::VH v) { return test::Position(sphere, v).y > .9f; });
                f.Run(clone, {{.Op = MeshTopologyOp::InsetRegion, .Param0 = .06f, .Flags = TopologyFlagEvenOffset, .Selection = cap}});
            });
            expect(f.Shaped(mesh) == inset);
        },
        [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&action::mesh::Inset::Thickness>(f.Node(mesh, 4u), .2f)); },
    };
}

// Subdivision propagates the stored top-face selection to all four child faces.
GraphCase StoreSelectionDelete(GraphFixture &f) {
    const auto &meshes = f.Store();
    const auto mesh = f.AddMesh(primitive::Cube{});
    const auto store = f.Append(mesh, KindOf<StoreSelection>);
    const auto named = f.Append(mesh, "geompropvalue", {Literal("default", false)});
    const auto remove = f.Append(mesh, KindOf<action::mesh::Delete>, {From(1u, named)});
    const auto subdivide = f.Append(mesh, KindOf<action::mesh::Subdivide>);
    f.Do(SetTextParameter{store, 0u, std::string{"upper"}});
    Text("geomprop", "upper")(f, named);
    f.Do(UpdateOf<&action::mesh::Delete::Mode>(remove, action::mesh::DeleteMode::OnlyFaces));
    const Mesh cube{meshes, f.Output(mesh)};
    GeometrySelection upper;
    for (const auto face : cube.faces())
        if (test::Centroid(cube, face).y > .5f) upper.Faces.push_back(*face);
    f.Do(SetInlineSelection{store, std::make_unique<InlineSelection>(SelectionOf(upper, Element::Face))});
    f.Route(mesh, {f.Node(mesh, 0u), store, remove});
    expect(Mesh{meshes, f.Output(mesh)}.FaceCount() == 5u);
    f.Do(InsertNode{mesh, subdivide, remove, 0u, 0u});
    return {
        mesh,
        [mesh, named, remove](GraphFixture &f) {
            const auto &meshes = f.Store();
            expect(!f.Fault(named) && !f.Fault(remove));
            const auto deleted = EditedSource(f, mesh, [&](uint32_t clone) {
                f.Run(clone, {Op(MeshTopologyOp::Subdivide, 1.f, TopologyFlagSelectAll)});
                const Mesh subdivided{meshes, clone};
                GeometrySelection upper;
                for (const auto face : subdivided.faces())
                    if (test::Centroid(subdivided, face).y > .99f) upper.Faces.push_back(*face);
                expect(upper.Faces.size() == 4u);
                f.Run(clone, {{.Op = MeshTopologyOp(uint32_t(action::mesh::DeleteMode::OnlyFaces)), .Selection = upper}});
            });
            expect(f.Shaped(mesh) == deleted);
        },
        [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&action::mesh::Subdivide::Cuts>(f.Node(mesh, 4u), 2u)); },
    };
}

std::map<uint32_t, float> Heat(const MeshStore &meshes, uint32_t id) {
    std::map<uint32_t, float> heat;
    const auto view = meshes.AttributeView<float>(meshes.FindAttribute(id, "heat"));
    meshes.Arenas().Vertices.ForEach(meshes.Get(id).Vertices, [&](ElementHandle v, uint32_t) { heat.emplace(v.Value, view[v.Value]); });
    return heat;
}
// Retain vertex heat and average two corner values at edge midpoints and four at face centers.
GraphCase HeatSubdivide(GraphFixture &f) {
    auto &meshes = f.Store();
    const auto mesh = f.AddPrepared(primitive::Cube{}, [&](GraphFixture &, uint32_t id) {
        const auto heat = meshes.AddAttribute(id, AttributeDomain::Vertex, AttributeType::Float, "heat").value();
        const auto vertices = meshes.Arenas().Vertices.Dense(meshes.Get(id).Vertices);
        std::vector<float> values(vertices.Count);
        for (uint32_t i = 0u; i < vertices.Count; ++i) values[i] = float(i * i);
        meshes.SetAttribute<float>(heat, 0u, values);
    });
    f.Do(action::selection::Select{f.Object(mesh)});
    const auto original = Heat(meshes, f.Output(mesh));
    f.EditAll(Element::Vertex);
    f.Do(action::mesh::Subdivide{1u});
    return {mesh, [mesh, original](GraphFixture &f) {
                const auto split = Heat(f.Store(), f.Output(mesh));
                expect(split.size() > original.size());
                for (const auto [v, value] : original) expect(split.at(v) == value);
                std::vector<float> corners;
                corners.reserve(original.size());
                for (const auto [v, value] : original) corners.push_back(value);
                std::set<float> means;
                for (size_t a = 0u; a < corners.size(); ++a) {
                    for (size_t b = a + 1u; b < corners.size(); ++b) {
                        means.insert(.5f * (corners[a] + corners[b]));
                        for (size_t c = b + 1u; c < corners.size(); ++c)
                            for (size_t d = c + 1u; d < corners.size(); ++d) means.insert(.25f * (corners[a] + corners[b] + corners[c] + corners[d]));
                    }
                }
                for (const auto [v, value] : split)
                    if (!original.contains(v)) expect(means.contains(value)) << "vertex" << v << "heat" << value;
            }};
}

GraphCase CrossSectionOfCone(GraphFixture &f) {
    const auto mesh = f.AddMesh(primitive::Cylinder{.TopRadius = 0.f, .Slices = 32});
    const auto source = f.Node(mesh, 0u);
    f.Do(AddNode{mesh, action::nodes::BuiltinSubgraphNode{graph::BuiltinSubgraphId::CrossSection}});
    const auto section = graph::ActiveNodeOf(f.R, mesh);
    const auto ports = PortIds(f.R, section);
    expect(fatal(ports.size() == 4u));
    f.Do(Link{mesh, source, f.Out(source), section, ports[0]});
    f.Do(action::nodes::SetPortValue{section, ports[2], {0u, std::bit_cast<uint32_t>(1.f), 0u, 0u}});
    f.Do(SetDisplay{mesh, section, ports[3]});
    // A section of radius r has the area of a regular 32-gon, 16 r^2 sin(pi / 16).
    const auto disc = [](GraphFixture &f, state::Entity mesh, double radius) { ExpectOneFaceOfArea(f, mesh, 16.0 * radius * radius * std::sin(std::numbers::pi / 16.0)); };
    return {
        mesh,
        [mesh, disc](GraphFixture &f) { disc(f, mesh, .5f); },
        [disc, point = ports[1]](GraphFixture &f, state::Entity mesh) {
            f.Do(action::nodes::SetPortValue{f.R.get<const GeometryGraph>(mesh).DisplayNode, point, {0u, std::bit_cast<uint32_t>(-.5f), 0u, 0u}});
            disc(f, mesh, .75f);
        },
    };
}

// The two pieces of the split must conserve the original cube volume.
GraphCase SplitBySolid(GraphFixture &f) {
    const auto [mesh, ports] = CubeAndBarInto(f, BuiltinSubgraphId::SplitBySolid);
    expect(ports.size() == 4u);
    return {
        mesh,
        [mesh](GraphFixture &f) {
            const auto volume = OutputVolume(f, mesh);
            expect(std::abs(volume - 6.0) < 1e-4) << "outside volume" << volume;
        },
        [inside = ports[3]](GraphFixture &f, state::Entity mesh) {
            f.Do(SetDisplay{mesh, f.Node(mesh, 2u), inside});
            const auto volume = OutputVolume(f, mesh);
            expect(std::abs(volume - 2.0) < 1e-4) << "inside volume" << volume;
        },
    };
}
// Each end of the bar adds a frustum of volume 7/3.
GraphCase HullOfObjects(GraphFixture &f) {
    const auto [mesh, ports] = CubeAndBarInto(f, BuiltinSubgraphId::HullOfObjects);
    expect(ports.size() == 3u);
    return {
        mesh,
        [mesh](GraphFixture &f) {
            const Mesh hull{f.Store(), f.Output(mesh)};
            const auto volume = test::EnclosedVolume(hull).value_or(-1.0);
            expect(std::abs(volume - (8.0 + 14.0 / 3.0)) < 1e-3) << "hull volume" << volume;
            expect(hull.VertexCount() == 16u && hull.FaceCount() == 28u) << "hull elements" << hull.VertexCount() << hull.FaceCount();
            expect(hull.HasClosedSurface() && test::ClosedComponentsOutward(hull));
        },
        [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&primitive::Cube::HalfExtents>(f.Node(mesh, 1u), vec3{3.f, .5f, .5f})); },
    };
}

// Self-reference reports an error and preserves the source.
// Evaluate external graphs first so Join reflects upstream size changes.
GraphCase ObjectInfo(GraphFixture &f) {
    const auto mesh = f.AddMesh(primitive::Plane{});
    const auto plane = f.Shaped(mesh);
    const auto info = f.Append(mesh, KindOf<graph::ObjectInfo>, {Set<&graph::ObjectInfo::Object>(f.Object(mesh))});
    const auto join = f.Append(mesh, KindOf<Join>, {From(0u, f.Node(mesh, 0u)), From(0u, info)});
    f.Do(SetDisplay{mesh, join});
    expect(f.Fault(info) && !f.Fault(join));
    expect(f.Shaped(mesh) == plane);
    const auto cube = f.AddMesh(primitive::Cube{});
    const auto box = f.Append(cube, KindOf<primitive::Cube>);
    f.Do(SetDisplay{cube, box});
    f.Do(UpdateOf<&graph::ObjectInfo::Object>(info, f.Object(cube)));
    expect(!f.Fault(info));
    f.Do(UpdateOf<&primitive::Cube::HalfExtents>(box, vec3{.5f, .25f, .5f}));
    return {mesh, [mesh](GraphFixture &f) {
                auto points = ShapePositions(primitive::Plane{});
                points.append_range(ShapePositions(primitive::Cube{{.5f, .25f, .5f}}));
                std::ranges::sort(points);
                expect(Mesh{f.Store(), f.Output(mesh)}.FaceCount() == 7u && Near(f.Shaped(mesh).Vertices, points));
            }};
}

// Instance an edited volume that a later mesh cooks.
GraphCase InstancesOfVolume(GraphFixture &f) {
    const auto mesh = f.AddGenerated(primitive::Plane{}), volume = f.AddGenerated(primitive::Cube{});
    f.Do(SetDisplay{volume, f.Append(volume, KindOf<VolumeBox>, {Set<&VolumeBox::VoxelSize>(.25f)})});
    const auto to_points = f.Append(mesh, KindOf<MeshToPoints>), instancer = f.Append(mesh, KindOf<InstanceOnPoints>);
    const auto info = f.Append(mesh, KindOf<graph::ObjectInfo>, {Set<&graph::ObjectInfo::Object>(f.Object(volume))}), activate = f.Append(mesh, KindOf<ActivateVoxels>);
    f.Route(mesh, {f.Node(mesh, 0u), to_points, instancer});
    f.Do(Link{mesh, info, f.Out(info), activate, 0u});
    f.Do(Link{mesh, activate, f.Out(activate), instancer, 1u});
    return {mesh, [=](GraphFixture &f) {
                const auto placed = f.R.get<const GraphPlacements>(mesh).MeshEntity;
                f.Do(action::nodes::FreezeGraph{mesh});
                const auto &grids = RecordOf(f.R, placed).Grids;
                expect(grids.size() == 1u && grids.front().File.starts_with("asset:/"));
            }};
}

template<bool Borrowed, bool Realize> GraphCase Instances(GraphFixture &f) {
    const auto &r = f.R;
    const auto mesh = f.AddGenerated(primitive::Plane{});
    const auto object = FindActiveEntity(r);
    const auto cube_mesh = f.AddGenerated(primitive::Cube{});
    const auto instance = f.Append(mesh, Borrowed ? KindOf<graph::ObjectInfo> : KindOf<primitive::Cube>);
    if constexpr (Borrowed) f.Do(UpdateOf<&graph::ObjectInfo::Object>(instance, f.Object(cube_mesh)));
    const auto to_points = f.Append(mesh, KindOf<MeshToPoints>);
    const auto instancer = f.Append(mesh, KindOf<InstanceOnPoints>, {From(1u, instance)});
    f.Route(mesh, {f.Node(mesh, 0u), to_points, instancer});
    if constexpr (Realize) {
        const auto store = f.Append(mesh, KindOf<StoreNamedAttribute>, {Named("center"), From(1u, f.Append(mesh, "position"))});
        f.Route(mesh, {to_points, store, instancer});
        const auto realizer = f.Append(mesh, KindOf<RealizeInstances>);
        f.Route(mesh, {instancer, realizer});
    }
    f.Do(UpdateOf<&InstanceOnPoints::Scale>(instancer, vec3{.5f, .5f, .5f}));
    f.Do(UpdateOf<&primitive::Plane::HalfExtents>(f.Node(mesh, 0u), vec2{2.f, 3.f}));
    if constexpr (Borrowed) f.Do(UpdateOf<&primitive::Cube::HalfExtents>(f.Node(cube_mesh, 0u), vec3{.5f, .25f, .5f}));
    else f.Do(UpdateOf<&primitive::Cube::HalfExtents>(instance, vec3{.5f, .25f, .5f}));
    GraphCase graph{mesh, [=](GraphFixture &f) {
                        const auto &r = f.R;
                        const auto plane = ShapePositions(primitive::Plane{{2.f, 3.f}}), cube = ShapePositions(primitive::Cube{{.5f, .25f, .5f}});
                        if constexpr (Realize) {
                            std::vector<Corner> realized;
                            for (const auto &p : plane)
                                for (const auto &c : cube) realized.push_back({p[0] + .5f * c[0], p[1] + .5f * c[1], p[2] + .5f * c[2]});
                            std::ranges::sort(realized);
                            expect(Near(f.Shaped(mesh).Vertices, realized));
                            const Mesh output{f.Store(), f.Output(mesh)};
                            const auto centers = f.Store().AttributeView<vec3>(f.Store().FindAttribute(f.Output(mesh), "center"));
                            for (auto v : output.vertices()) expect(Length(centers[*v] - test::Position(output, v)) == .375f);
                        } else {
                            const auto &placements = r.get<const GraphPlacements>(mesh);
                            const auto &block = r.BlockAt(r.get<const PlacedEntities>(object).First);
                            expect(placements.Transforms.size() == 4u && block.Size() == 4u && r.all_of<RenderInstance>(r.BlockEntity(block, 0u, 0u)));
                            std::vector<Corner> points;
                            for (const auto &t : placements.Transforms) {
                                expect(t.S == vec3{.5f, .5f, .5f});
                                points.push_back({t.P.x, t.P.y, t.P.z});
                            }
                            expect(Near(f.Shaped(placements.MeshEntity).Vertices, cube));
                            std::ranges::sort(points);
                            expect(Near(points, plane));
                        }
                    }};
    if constexpr (Realize) graph.Edit = [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&InstanceOnPoints::Scale>(f.Node(mesh, 3u), vec3{.25f, .25f, .25f})); };
    return graph;
}

// Reducing the point count clears out-of-range placements and Select All applies only to objects.
GraphCase InstancesOfSubgraph(GraphFixture &f) {
    auto &r = f.R;
    const std::array cubes{f.Object(f.AddGenerated(primitive::Cube{})), f.Object(f.AddGenerated(primitive::Cube{}))};
    f.Do(action::object::SetParent{cubes[1], cubes[0]});
    f.Do(action::nodes::Collapse{FrameScene(r), {cubes.begin(), cubes.end()}});
    const auto subgraph = FindActiveNode(r);
    const auto mesh = f.AddGenerated(primitive::Plane{.Subdivisions = {2u, 1u}});
    const auto object = FindActiveEntity(r);
    const auto to_points = f.Append(mesh, KindOf<MeshToPoints>);
    const auto instancer = f.Append(mesh, KindOf<InstanceOnPoints>);
    f.Route(mesh, {f.Node(mesh, 0u), to_points, instancer});
    f.Do(UpdateOf<&InstanceOnPoints::Subgraph>(instancer, subgraph));
    f.Do(UpdateOf<&Transform::P>(cubes[1], vec3{0.f, 2.f, 0.f}));
    f.Do(action::selection::Pick{false, PlacementHit{{object}, 5u}});
    f.Do(action::selection::Pick{true, PlacementHit{{object}, 1u}});
    f.Do(UpdateOf<&primitive::Plane::Subdivisions>(f.Node(mesh, 0u), uvec2{1u, 1u}));
    expect(r.get<const PlacementSelection>(object).Placements == std::set{1u} && !r.all_of<Selected>(object));
    f.Do(action::selection::SelectAll{});
    expect(!r.all_of<PlacementSelection>(object) && r.all_of<Selected>(object));
    const auto light = f.Add(action::object::AddLight{std::make_unique<ObjectCreateInfo>()});
    f.Do(action::nodes::MoveItems{FrameScene(r), subgraph, {light}});
    return {mesh, [=](GraphFixture &f) {
                const auto &r = f.R;
                const auto &placements = r.get<const GraphPlacements>(mesh);
                expect(fatal(placements.Transforms.size() == 4u && placements.Subgraph == subgraph && r.all_of<PlacedEntities>(object)));
                std::vector<Corner> points;
                for (const auto &t : placements.Transforms) points.push_back({t.P.x, t.P.y, t.P.z});
                std::ranges::sort(points);
                expect(Near(points, ShapePositions(primitive::Plane{})));
            }};
}

GraphCase NodeEditing(GraphFixture &f) {
    const auto &r = f.R;
    const auto mesh = f.AddMesh(primitive::Cube{});
    const auto source = f.Shaped(mesh);
    const auto subdivide = f.Append(mesh, KindOf<action::mesh::Subdivide>);
    const auto triangulate = f.Append(mesh, KindOf<action::mesh::SplitFaces>);
    const auto position = f.Append(mesh, "position");
    f.Do(UpdateOf<&action::mesh::Subdivide::Cuts>(subdivide, 3u));
    const auto shown = r.get<const GeometryGraph>(mesh).DisplayNode;
    f.Do(SelectItems{mesh, subdivide, {subdivide, triangulate}});
    f.Do(action::nodes::MoveNodes{mesh, {{subdivide, {12u, 4u}}, {triangulate, {20u, 4u}}}});
    expect(r.get<const GeometryGraph>(mesh).DisplayNode == shown && f.Shaped(mesh) == source);
    f.Do(DuplicateNodes{mesh, {subdivide, triangulate}});
    const auto &graph = r.get<const CookPlan>(mesh);
    expect(graph.Nodes.size() == 6u && r.get<const action::mesh::Subdivide>(graph.Nodes[4].Entity).Cuts == 3u);
    expect(!GraphPosition(r, mesh, graph.Nodes[4].Entity));
    expect(f.Shaped(mesh) == source);
    f.Route(mesh, {f.Node(mesh, 0u), triangulate});
    f.Fails(InsertNode{mesh, position, triangulate, 0u, 0u});
    f.Fails(action::nodes::Unlink{mesh, mesh, 0u});
    // A node with geometry sockets never goes into a link into an op input.
    const auto sum = f.Append(mesh, "add", {From("in1", position)});
    f.Fails(InsertNode{mesh, subdivide, sum, f.OpSocket(sum, "in1"), 0u});
    f.Do(SelectItems{mesh, subdivide, {subdivide}});
    f.Gesture(InsertNode{mesh, subdivide, triangulate, 0u, 40u});
    expect(GraphPosition(r, mesh, subdivide) == uvec2{12u, 4u} && GraphPosition(r, mesh, triangulate) == uvec2{60u, 4u});
    const auto refined = f.Shaped(mesh);
    f.Do(action::nodes::SetBypass{subdivide, true});
    expect(f.Shaped(mesh) != refined);
    expect(InputOf(r, triangulate, 0u).FromNode == subdivide);
    f.Do(action::nodes::SetBypass{subdivide, false});
    expect(f.Shaped(mesh) == refined);
    f.Do(DeleteNodes{mesh, {subdivide}});
    expect(!GraphPosition(r, mesh, subdivide) && GraphPosition(r, mesh, triangulate));
    f.Undo();
    f.Do(DeleteNodes{mesh, {subdivide, triangulate}});
    expect(f.Shaped(mesh) == source && r.get<const CookPlan>(mesh).DisplayNode == 0u);
    f.Undo();
    f.Do(action::nodes::UnplaceNode{mesh, subdivide});
    expect(!GraphPosition(r, mesh, subdivide) && GraphPosition(r, mesh, triangulate));
    f.Do(action::nodes::AutoLayout{mesh});
    expect(!r.all_of<GraphLayout>(mesh));
    return {mesh};
}

float WidthAt(const Mesh &mesh, he::VH v) {
    const auto p = test::Position(mesh, v);
    return .05f * (p.x + p.y + p.z) + .2f;
}

// Apply the topology operation to every element using the clone's attribute for the first parameter.
Shape TopologyReference(GraphFixture &f, state::Entity mesh, MeshTopologyOp op, auto &&parameter) {
    return EditedSource(f, mesh, [&](uint32_t clone) {
        auto task = Op(op, 0.f, TopologyFlagSelectAll);
        task.Param0Attribute = parameter(clone);
        f.Run(clone, {task});
    });
}

// Keep Display and viewport selection independent and commit or cancel the entire selection edit.
void ViewportSelection(GraphFixture &f) {
    auto &r = f.R;
    // Exposing a selection port transfers selection to the subgraph node.
    // The second mesh defers its cluster LOD build until the gesture ends.
    for (const auto [kind, vertices, port, crowded] : {std::tuple{KindOf<graph::Extrude>, false, false, false}, {KindOf<action::mesh::Bevel>, false, false, false}, {KindOf<action::mesh::Bevel>, false, false, true}, {KindOf<action::mesh::Bevel>, true, false, false}, {KindOf<TransformElements>, false, false, false}, {KindOf<TransformElements>, false, true, false}}) {
        const auto mesh = kind == KindOf<action::mesh::Bevel> ? f.AddMesh(primitive::Cube{}) : f.AddGenerated(primitive::Cube{});
        const auto node = f.Append(mesh, kind);
        if (vertices) f.Do(UpdateOf<&action::mesh::Bevel::Vertices>(node, true));
        f.Route(mesh, {f.Node(mesh, 0u), node});
        if (kind == KindOf<TransformElements>) f.Do(action::nodes::Collapse{mesh, {node}});
        const auto use = ActiveNodeOf(r, mesh);
        std::optional<uint16_t> selection_port;
        if (port) {
            const auto subgraph = UserSubgraph(r.get<const SubgraphNode>(use).SubgraphId);
            f.Do(action::nodes::ExposeSocket{subgraph, node, uint16_t(std::ranges::find(KindSockets(kind), true, &Socket::Selection) - KindSockets(kind).begin()), {}});
            selection_port = r.get<const SubgraphInterface>(subgraph).Ports.back().Id;
        }
        const auto selection = [&]() -> const InlineSelection & { return port ? *NodePortOf(r, use, *selection_port)->Selection : r.get<const InlineSelection>(node); };
        const auto display = r.get<const GeometryGraph>(mesh).DisplayNode;
        for (const auto mode : {InteractionMode::Object, InteractionMode::Edit}) {
            f.Do(action::view::SetInteractionMode{mode});
            if (mode == InteractionMode::Edit) {
                f.Do(action::view::SetEditMode{Element::Vertex});
                f.Do(action::selection::ApplyEditElementClick{false, ElementHit{mesh, *GetMesh(r, mesh).VertexAt(0u)}});
            }
            for (const bool cancel : {true, false}) {
                // A single-step commit must preserve the full mesh storage including the deferred LOD.
                if (crowded && !cancel && mode == InteractionMode::Edit) {
                    f.AddGenerated(primitive::UVSphere{.Radius = .25f, .Slices = 64u, .Stacks = 32u});
                    f.Do(action::selection::ExtendActive{f.Object(mesh)});
                    f.Emit(action::nodes::EditSelection{node, f.Object(mesh), r.get<const GeometryGraph>(mesh).DisplayPath});
                    action::Emit(action::selection::DeselectAll{});
                    for (const auto pin : {f.Object(mesh), state::Null}) {
                        action::Post(action::view::PinObject{pin});
                        f.P->Frame();
                        expect(f.P->HasStaged() && r.get<const WorkspaceFocus>(state::Document).PinnedObject == pin);
                    }
                    f.Do(action::nodes::FinishSelection{});
                }
                const auto before = f.Shaped(mesh);
                const auto prior_elements = EditorGeometrySelection(f.Store(), f.Output(mesh));
                const auto present = f.P->History.Present;
                const auto selected = SelectedIn(r);
                const auto element = r.get<const EditMode>(state::Document).Value;
                const auto edit = [&](auto a) {
                    f.Emit(std::move(a));
                    f.Audit();
                    expect(f.P->HasStaged() && f.P->History.Present == present);
                    expect(r.get<const GeometryGraph>(mesh).DisplayNode == display);
                };
                edit(port ? action::nodes::EditSelection{use, f.Object(mesh), {}, selection_port} : action::nodes::EditSelection{node, f.Object(mesh), r.get<const GeometryGraph>(mesh).DisplayPath});
                const auto input = r.get<const SelectionEditing>(state::Document).Mesh;
                expect(GetMesh(r, input).FaceCount() == 6u);
                edit(action::view::SetEditMode{Element::Face});
                edit(action::selection::DeselectAll{});
                expect(SelectedCount(selection().Faces) == 0u);
                f.Render();
                const Mesh cage = GetMesh(r, input);
                const auto hit = f.Pick(FacingFaceCenters(cage, f.View().CameraPosition).front(), Element::Face);
                expect(fatal(hit.has_value()));
                expect(hit->MeshEntity == input);
                edit(action::selection::ApplyEditElementClick{false, hit});
                expect(SelectedCount(selection().Faces) == 1u);
                const auto output = GetMesh(r, mesh);
                expect(output.HasClosedSurface());
                if (kind == KindOf<action::mesh::Bevel>) {
                    const auto shaped = f.Shaped(mesh);
                    const auto selected = f.Store().GetSelectedElements(f.Output(input), Element::Vertex);
                    for (const auto v : cage.vertices()) {
                        if (selected.Contains(*v)) continue;
                        const auto p = test::Position(cage, v);
                        expect(std::ranges::contains(shaped.Vertices, Corner{p.x, p.y, p.z}));
                    }
                }
                const auto clicked = f.Shaped(mesh);
                edit(action::selection::ApplyBoxSelect{{vec2{0}, vec2{1}}, false});
                expect(SelectedCount(selection().Faces) == FacingFaceCenters(cage, f.View().CameraPosition).size());
                if (kind == KindOf<action::mesh::Bevel>) expect(f.Shaped(mesh) != clicked);
                edit(action::selection::SelectAll{});
                expect(SelectedCount(selection().Faces) == 6u);
                if (cancel) {
                    action::Cancel();
                    f.P->Frame();
                    expect(f.P->History.Present == present && f.Shaped(mesh) == before);
                } else {
                    f.Do(action::nodes::FinishSelection{});
                    expect(f.P->History.Nodes[*f.P->History.Present].Parent == present);
                }
                expect(!f.P->HasStaged() && !r.all_of<SelectionEditing>(state::Document));
                expect(SelectedIn(r) == selected && r.get<const Interaction>(state::Document).Mode == mode && r.get<const EditMode>(state::Document).Value == element);
                expect(r.get<const GeometryGraph>(mesh).DisplayNode == display);
                const auto restored = EditorGeometrySelection(f.Store(), f.Output(mesh));
                expect(restored.Vertices == prior_elements.Vertices && restored.Edges == prior_elements.Edges && restored.Faces == prior_elements.Faces);
            }
        }
    }
}

// The second Unsubdivide pass must consume the kernel selection from the first, as in the viewport.
GraphCase UnsubdivideSelection(GraphFixture &f) {
    const auto &meshes = f.Store();
    const auto mesh = f.AddMesh(primitive::Plane{});
    f.EditAll(Element::Vertex);
    f.Do(action::mesh::Subdivide{.Cuts = 3u});
    const auto drawn = f.Output(mesh);
    const auto selected = EditorGeometrySelection(meshes, drawn);
    const auto pass = [&](uint32_t clone, const GeometrySelection &input) {
        auto task = UnsubdivideTask(f.R, Mesh{meshes, clone}, input);
        expect(fatal(task.has_value()));
        return PublishedKernel(f, clone, std::move(*task));
    };
    GeometrySelection first, second;
    const auto once = Reference(f, drawn, [&](uint32_t clone) { return first = pass(clone, selected); });
    const auto twice = Reference(f, drawn, [&](uint32_t clone) { return second = pass(clone, pass(clone, selected)); });
    f.Do(action::mesh::Unsubdivide{1u});
    const auto published = EditorGeometrySelection(meshes, f.Output(mesh));
    expect(published.Vertices == first.Vertices && published.Edges == first.Edges && published.Faces == first.Faces);
    expect(f.Shaped(mesh) == once.Output);
    f.Undo();
    f.Do(action::mesh::Unsubdivide{2u});
    return {
        mesh,
        [mesh, twice, second](GraphFixture &f) { expect(f.Shaped(mesh) == twice.Output && EditorGeometrySelection(f.Store(), f.Output(mesh)).Vertices == second.Vertices); },
        [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&action::mesh::Unsubdivide::Iterations>(f.Node(mesh, 2u), 1u)); },
    };
}

// Starting history on a live document must preserve states referenced by Source nodes and graph results.
void BeginKeepsStates(GraphFixture &f, const std::filesystem::path &next) {
    const auto chained = Build(f, {primitive::Cube{}, {{KindOf<action::mesh::Subdivide>}}, {{0, 1, 0}}, 1});
    // Each Join evaluation rereads the cube's Source state.
    const auto joined = Build(f, {primitive::Cube{}, {{KindOf<primitive::Cube>}, {KindOf<Join>}}, {{0, 2, 0}, {1, 2, 0}}, 2});
    const auto output = f.Shaped(joined.Mesh);
    for (int i = 0; i < 9; ++i) f.AddMesh(primitive::Cube{});
    expect(f.P->Begin(next));
    f.Do(UpdateOf<&action::mesh::Subdivide::Cuts>(chained.Nodes[1], 2u));
    expect(!f.Fault(chained.Nodes[0]) && Mesh{f.Store(), f.Output(chained.Mesh)}.FaceCount() == 54u);
    f.Do(UpdateOf<&primitive::Cube::HalfExtents>(joined.Nodes[1], vec3{2.f, 1.f, 1.f}));
    f.Do(UpdateOf<&primitive::Cube::HalfExtents>(joined.Nodes[1], vec3{1.f, 1.f, 1.f}));
    expect(!f.Fault(joined.Nodes[0]) && f.Shaped(joined.Mesh) == output);
}

// Undo in a reopened project can restore a copied graph after the volume store lost a grid that its next edit reads.
void CopiedGraphLacksVoxels(GraphFixture &f, GraphFixture &other, const std::filesystem::path &next) {
    const auto clipped = [](GraphFixture &f, float max) {
        return Build(f, {primitive::Cube{}, {{KindOf<VolumeBox>, {Set<&VolumeBox::VoxelSize>(.2f)}}, {KindOf<ClipVolume>, {Set<&ClipVolume::Max>(vec3{max})}}}, {{1, 2, 0}}, 2});
    };
    const auto graph = clipped(f, .4f);
    f.Do(UpdateOf<&ClipVolume::Max>(graph.Nodes[2], vec3{.5f}));
    const auto box = f.R.get<const NodeResult>(graph.Nodes[1]).Voxels;
    // The second copy takes the record that its results name, which the deleted original had.
    auto object = f.Object(graph.Mesh);
    for (int i = 0; i < 2; ++i) {
        f.Do(action::selection::Select{object});
        const auto copy = f.Add(action::object::Duplicate{});
        f.Do(action::nodes::DeleteItems{{std::exchange(object, copy)}});
    }
    const auto copied = f.P->History.Present.value();
    const auto mesh = f.R.get<const ObjectGeometry>(object).Entity;
    const auto nodes = NodesOf(f.R, mesh);
    // The clipped grid stays the same, so the undo does not cook the box again.
    f.Do(UpdateOf<&VolumeBox::Max>(nodes[1], vec3{1.6f}));
    const auto dir = f.P->History.Dir;
    expect(fatal(f.P->New(next) && other.P->Open(dir)));
    other.Navigate(copied);
    expect(box.size() == 1u && !FindGrid(other.R.Resources.get<const VolumeStore>(), box.front()));
    other.Do(UpdateOf<&ClipVolume::Max>(nodes[2], vec3{.7f}));
    const auto grid = [&](state::Entity mesh) { return other.Store().Get(other.Output(mesh)).Grids.at(0u).Content; };
    expect(grid(mesh) == grid(clipped(other, .7f).Mesh));
}

// Defer coarse cluster repairs until gesture commit.
void GestureLodRepair(GraphFixture &f) {
    using namespace action::mesh;
    const auto mesh = f.AddGenerated(primitive::UVSphere{.Slices = 96, .Stacks = 48});
    const auto smooth = f.AppendShown(mesh, KindOf<SmoothVertices>);
    const auto &meshes = f.Store();
    const auto dirty = [&] { return meshes.HasDirtyGroups(meshes.Get(f.Output(mesh))); };
    const auto groups = [&] { return meshes.Get(f.Output(mesh)).GroupData.Count; };
    const auto built = groups();
    expect(built > 0u && !dirty());
    for (const float factor : {.2f, .35f, .5f}) {
        f.Stage(UpdateOf<&SmoothVertices::Factor>(smooth, factor));
        expect(dirty());
    }
    f.CommitGesture();
    expect(!dirty() && groups() == built);
}

// A copied graph starts with a fresh root record and must reproduce the committed result on replay.
void GestureOnNewRecord(GraphFixture &f) {
    using namespace action::mesh;
    const auto stage = [&](state::Entity object, auto &&updates) {
        f.Do(action::selection::Select{object});
        const auto copy = f.Add(action::object::Duplicate{});
        const auto node = NodesOf(f.R, f.R.get<const ObjectGeometry>(copy).Entity)[1];
        updates(node);
        f.CommitGesture();
    };
    const auto attribute = f.AddGenerated(primitive::Cube{});
    f.AppendShown(attribute, KindOf<graph::StoreNamedAttribute>);
    stage(f.Object(attribute), [&](state::Entity node) {
        for (const auto domain : {AttributeDomain::Vertex, AttributeDomain::Face}) f.Stage(UpdateOf<&graph::StoreNamedAttribute::Domain>(node, domain));
    });
    const auto smoothed = f.AddGenerated(primitive::UVSphere{});
    f.AppendShown(smoothed, KindOf<SmoothVertices>);
    stage(f.Object(smoothed), [&](state::Entity node) {
        for (const float factor : {.2f, .35f}) f.Stage(UpdateOf<&SmoothVertices::Factor>(node, factor));
    });
}

// Drag nodes on each side of a Join.
// A shared graph starts both branches from one result.
struct JoinDrag {
    std::string_view Name;
    bool Shared;
    std::optional<uint16_t> After{}; // Edits the joined mesh
};
constexpr std::array JoinDragRows{
    JoinDrag{"JoinDrags", false},
    JoinDrag{"JoinDragsShared", true},
    JoinDrag{"JoinDragsBeforeMove", false, KindOf<action::mesh::SmoothVertices>},
    JoinDrag{"JoinDragsBeforeTopology", false, KindOf<action::mesh::Poke>},
    JoinDrag{"JoinDragsSharedBeforeTopology", true, KindOf<action::mesh::Poke>},
};
void JoinDrags(GraphFixture &f, const JoinDrag &row) {
    using namespace action::mesh;
    enum : uint32_t { Generated = 1u,
                      First,
                      Second,
                      Cut,
                      Moved,
                      Joined,
                      After };
    GraphDescription graph{
        primitive::UVSphere{.Slices = 40, .Stacks = 20},
        {{KindOf<primitive::UVSphere>, {Set<&primitive::UVSphere::Radius>(2.f)}}, {KindOf<SmoothVertices>}, {KindOf<SmoothVertices>}, {KindOf<Subdivide>}, {KindOf<ShrinkFatten>}, {KindOf<Join>}},
        {{0u, First, 0u}, {row.Shared ? 0u : uint32_t(Generated), Second, 0u}, {Second, Cut, 0u}, {Cut, Moved, 0u}, {First, Joined, 0u}, {Moved, Joined, 0u}},
        Joined,
    };
    if (row.After) {
        graph.Nodes.push_back({*row.After});
        graph.Links.push_back({Joined, After, 0u});
        graph.Display = After;
    }
    const auto built = Build(f, graph);
    const auto drag = [&](auto &&update, auto... values) { (f.Stage(update(values)), ...); };
    const auto commit_drag = [&](auto &&update, auto... values) { f.Gesture(update(values)...); };
    const auto smooth = [&](uint32_t node) { return [e = built.Nodes[node]](float v) { return UpdateOf<&SmoothVertices::Factor>(e, v); }; };
    const auto fatten = [e = built.Nodes[Moved]](float v) { return UpdateOf<&ShrinkFatten::Distance>(e, v); };
    const auto cut = [e = built.Nodes[Cut]](uint32_t v) { return UpdateOf<&Subdivide::Cuts>(e, v); };
    commit_drag(smooth(First), .2f, .35f, .5f);
    commit_drag(smooth(Second), .2f, .35f, .5f);
    commit_drag(fatten, .1f, .2f, .15f);
    commit_drag(cut, 2u, 1u, 3u, 1u);
    if (!row.Shared) {
        commit_drag([e = built.Nodes[Generated]](float v) { return UpdateOf<&primitive::UVSphere::Radius>(e, v); }, 1.5f, 1.75f);
    }
    if (row.After == KindOf<SmoothVertices>) {
        commit_drag(smooth(After), .2f, .3f);
    }
    // Alternate the changed branch, and move elements before and after appending them again.
    drag(fatten, .05f, .1f);
    drag(smooth(First), .1f, .2f);
    drag(fatten, .15f, .2f);
    drag(cut, 2u);
    drag(fatten, .25f, .3f);
    // Undo discards the results that a drag holds.
    f.Undo();
    f.CheckFreshCooks();
    commit_drag(fatten, .3f, .35f);
    f.Undo();
    f.Redo();
    commit_drag(fatten, .4f, .3f);
    expect(!f.Fault(built.Nodes[Joined]));
}

void HistoryPanelEdit(GraphFixture &f) {
    const auto object = f.AddEmpty("Object choice");
    f.AddEmpty("Other");
    const auto picked = f.Do(action::selection::Pick{false, ObjectHit{{object}}});
    const auto hit = [&]() -> std::optional<SelectionHit> & {
        return std::get<action::selection::Pick>(std::get<action::selection::Action>(project::DraftOf(*f.P, picked).RecordedActions.front())).Hit;
    };
    HistoryPanel history{{"History"}};
    ImGui::SetCurrentContext(f.Panels->Context);
    const auto history_frame = [&](ImGuiID activate = 0) {
        if (activate) ImGui::ActivateItemByID(activate);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({900, 900});
        project::DrawHistoryPanel(*f.P, history, true);
        ImGui::Render();
        f.P->Frame();
        f.Audit();
    };
    history_frame();
    const int index = 0;
    const auto action_id = ImHashData(&index, sizeof(index), ImHashData(&picked, sizeof(picked), ImGui::FindWindowByName("History")->ID));
    const auto present_id = ImHashStr("##present", 0, ImHashStr("Hit", 0, action_id));
    history_frame(present_id);
    expect(!hit());
    history_frame(present_id);
    expect(hit().has_value());
    expect(HitEntity(*hit()) == state::Null);
    expect(!f.R.all_of<Selected>(state::Document));
    f.Step(true);
}

state::Entity AnimatedAssembly(GraphFixture &f) {
    const auto root = f.AddEmpty("Assembly");
    const auto mesh = f.AddGenerated(primitive::Cube{});
    const auto operand = f.Object(mesh);
    const auto result = f.AddGenerated(primitive::Plane{});
    const auto info = f.Append(result, KindOf<graph::ObjectInfo>, {Set<&graph::ObjectInfo::Object>(operand)});
    f.Do(SetDisplay{result, info});
    const auto light = f.Add(action::object::AddLight{std::make_unique<ObjectCreateInfo>()});
    for (const auto child : {operand, f.Object(result), light}) f.Do(action::object::SetParent{child, root});
    f.R.patch<Animations>(state::Document, [](auto &a) { a.Names = {"Animation"}; a.Active = 0; });
    f.R.emplace<AnimationClips>(root, std::vector<AnimationClip>{{0, {{.Target = animation::Target<&Transform::P>(), .Times = {0, 1}, .Keys = std::vector<float>{0, 0, 0, 2, 0, 0}, .Rest = {0, 0, 0}}}}});
    f.R.emplace<AnimationClips>(light, std::vector<AnimationClip>{{0, {{.Target = animation::Target<&SceneLight::Intensity>(), .Times = {0, 1}, .Keys = std::vector<float>{2, 8}, .Rest = {2}}}}});
    f.Commit("Animate assembly");
    return root;
}
state::Entity Mechanism(GraphFixture &f) {
    const auto root = f.AddEmpty("Mechanism"), a = f.AddCube(), b = f.AddCube();
    for (const auto child : {a, b}) {
        f.Do(action::object::SetParent{child, root});
        f.Do(action::physics::SetMotionType{action::physics::SetMotionType::Type::Kinematic, child});
    }
    f.Do(UpdateOf<&Transform::P>(b, vec3{3, 0, 0}));
    const auto description = f.R.create();
    f.R.emplace<JointDescription>(description);
    f.R.emplace<PhysicsJoint>(a, b, description);
    f.R.emplace<TriggerNodes>(root, std::vector{a, b});
    f.R.emplace<CollisionExclusions>(a, std::vector{b});
    ModalModes modes;
    modes.Freqs = {440};
    modes.T60s = {1};
    modes.Shapes = {{{1, 0, 0}}};
    modes.Positions = {{-1, -1, -1}};
    modes.Vertices = {0};
    for (const auto object : {a, b}) {
        f.R.emplace<ModalModes>(object, modes);
        f.R.emplace<ModalGain>(object);
    }
    f.Commit("Bind mechanism domains");
    f.Do(action::view::SetInteractionMode{InteractionMode::Excite});
    return root;
}
state::Entity ImportedRig(GraphFixture &f) {
    f.Do(action::io::LoadGltf{RiggedSimple});
    auto root = *f.R.view<const ArmatureObject>().begin();
    while (ParentOrNull(f.R, root) != state::Null) root = ParentOrNull(f.R, root);
    return root;
}

// Compare geometry and animation after deleting referenced subgraphs, making nested instances unique and expanding one or all levels.
void SubgraphInstances(GraphFixture &f, Fixture &other) {
    for (const auto [name, build] : std::array<std::pair<const char *, state::Entity (*)(GraphFixture &)>, 3>{{{"Assembly", AnimatedAssembly}, {"Mechanism", Mechanism}, {"Rig", ImportedRig}}}) {
        Scenario(f, other, std::string{"Instance"} + name, [&](GraphFixture &f) {
            auto &r = f.R;
            const auto source = build(f);
            const auto inner = f.Instantiate(source);
            const auto first = f.Instantiate(inner);
            const auto inner_subgraph = r.get<const Instance>(inner).Primary().Subgraph, outer_subgraph = r.get<const Instance>(first).Primary().Subgraph;
            const std::array roots{first, f.Add(action::object::Instantiate{outer_subgraph}), f.Add(action::object::Instantiate{outer_subgraph})};
            for (size_t i = 0; i < roots.size(); ++i) f.Do(UpdateOf<&Transform::P>(roots[i], vec3{2.f * float(i + 1u), 0, 0}));
            std::array<std::vector<std::pair<state::Entity, state::Entity>>, 3> shown;
            auto original = state::Null;
            for (size_t i = 0; i < roots.size(); ++i) {
                shown[i] = PlacedPairs(r, roots[i]);
                for (const auto &[source, e] : shown[i]) {
                    if (const auto *object = r.try_get<const ObjectGeometry>(e); object && DrawnStoreId(r, object->Entity)) original = PlacedSource(r, e);
                }
            }
            // Retain deleted subgraph items while instances reference them.
            f.Do(action::nodes::DeleteItems{{inner_subgraph, outer_subgraph}});
            expect(r.valid(original) && !RootMembership(r, original));
            for (size_t i = 0; i < roots.size(); ++i) expect(PlacedPairs(r, roots[i]) == shown[i]);
            // Activate an independent Empty to exclude selection highlighting from comparisons.
            f.AddEmpty("Active");
            f.Do(action::selection::DeselectAll{});
            // Include instances created at the current animation frame in pose comparisons.
            const auto expect_shown = [&] {
                for (const auto e : AllPlaced(r)) {
                    const auto *posed = r.try_get<const PosedLocal>(PlacedSource(r, e));
                    if (posed) expect(ComposedLocal(r, e) && *ComposedLocal(r, e) == posed->Value);
                }
            };
            // Restore must preserve Object mode even for objects with sound vertices.
            const auto mode = r.get<const Interaction>(state::Document).Mode;
            std::array<std::vector<std::byte>, 2> images;
            for (int frame = 0; frame < 2; ++frame) {
                f.Do(action::timeline::SetFrame{1. + frame * 30});
                expect_shown();
                if (frame == 1 && mode != InteractionMode::Object) f.Do(action::view::SetInteractionMode{InteractionMode::Object});
                if (Render) images[frame] = f.Image();
            }
            // Apply pose edits to the source and verify propagation of animated and unanimated components.
            const auto placed = AllPlaced(r);
            if (const auto posed = std::ranges::find_if(placed, [&](state::Entity e) { return r.all_of<AnimationClips, Transform>(PlacedSource(r, e)); }); posed != placed.end()) {
                f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::P>(PlacedSource(r, *posed), vec3{0, 1, 0}));
                expect(r.all_of<UnkeyedPose>(PlacedSource(r, *posed)));
                expect_shown();
                f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::S>(PlacedSource(r, *posed), vec3{1.5f}));
                expect_shown();
                f.Undo();
                f.Undo();
                expect_shown();
            }
            const auto subgraphs = r.view<const graph::SubgraphItems>().size();
            const auto active = FindActiveEntity(r);
            const auto instance_below = [&](state::Entity root) {
                const auto closure = ObjectClosure(r, root);
                const auto found = std::ranges::find_if(closure, [&](state::Entity e) { return e != root && r.all_of<Instance>(e); });
                return found == closure.end() ? state::Null : *found;
            };
            // Make Unique copies one level and preserves shared geometry for nested instances.
            f.Do(action::nodes::MakeUnique{roots[0]});
            const auto nested = instance_below(roots[0]);
            expect(fatal(nested != state::Null));
            expect(!r.all_of<Instance>(roots[0]) && r.valid(original) && r.get<const Instance>(nested).Primary().Subgraph == inner_subgraph);
            for (const auto &[source, e] : PlacedPairs(r, nested)) {
                if (const auto *object = r.try_get<const ObjectGeometry>(source); object && r.all_of<graph::GeometryGraph>(object->Entity)) expect(r.get<const ObjectGeometry>(e).Entity == object->Entity);
            }
            f.Do(action::nodes::MakeUnique{nested});
            // Expand converts one level to objects unless all levels are requested.
            f.Do(action::nodes::Expand{roots[1]});
            expect(fatal(instance_below(roots[1]) != state::Null));
            f.Do(action::nodes::Expand{instance_below(roots[1])});
            f.Do(action::nodes::Expand{roots[2], true});
            // Restore the prior active object for image comparisons after Expand changes selection.
            f.Do(action::selection::Select{active});
            f.Do(action::selection::DeselectAll{});
            for (int frame = 1; frame >= 0; --frame) {
                f.Do(action::timeline::SetFrame{1. + frame * 30});
                // Check new sound vertices in Excite mode.
                if (const auto shown = frame == 1 ? InteractionMode::Object : mode; r.get<const Interaction>(state::Document).Mode != shown) f.Do(action::view::SetInteractionMode{shown});
                if (Render) expect(f.Image() == images[frame]);
            }
            // Expect independent geometry and only the two subgraphs created by Make Unique.
            std::vector<state::Entity> geometries;
            for (const auto root : roots) {
                for (const auto e : ObjectClosure(r, root)) {
                    expect(!r.any_of<Instance, PlacedEntities>(e));
                    if (const auto *object = r.try_get<const ObjectGeometry>(e); object && DrawnStoreId(r, object->Entity) && r.all_of<graph::GeometryGraph>(object->Entity)) geometries.push_back(object->Entity);
                }
            }
            std::ranges::sort(geometries);
            expect(std::ranges::adjacent_find(geometries) == geometries.end());
            expect(!r.valid(original) && !r.valid(inner) && r.view<const graph::SubgraphItems>().size() == subgraphs);
        });
    }
    Scenario(f, other, "InstancePorts", [](GraphFixture &f) {
        auto &r = f.R;
        const auto a = f.AddCube(), b = f.AddCube();
        f.Do(UpdateOf<&Transform::P>(b, vec3{3, 0, 0}));
        const auto camera = f.Add(action::object::AddCamera{std::make_unique<ObjectCreateInfo>()});
        const auto objects = r.view<const ObjectKind>().size();
        f.Do(action::nodes::Collapse{FrameScene(r), {a, b, camera}});
        const auto subgraph = FindActiveNode(r);
        expect(r.view<const ObjectKind>().size() == objects && r.Blocks.empty());
        const std::array instances{f.Add(action::object::Instantiate{subgraph}), f.Add(action::object::Instantiate{subgraph})};
        for (size_t i = 0; i < 2u; ++i) f.Do(UpdateOf<&Transform::P>(instances[i], vec3{0, 5.f * float(i + 1u), 0}));
        const auto placed = [&](size_t i, state::Entity item) { return PlacedFor(r, instances[i], item); };
        const auto held = [&](state::Entity e) { return r.get<const Transform>(e).P; };
        for (size_t i = 0; i < 2u; ++i) expect(fatal(placed(i, a) != a && placed(i, b) != b && placed(i, camera) != camera));
        f.Do(UpdateOf<&Transform::P>(a, vec3{2, 0, 0}));
        f.Do(action::object::SetProjection{true, camera});
        expect(r.get<const CameraOptics>(placed(0u, camera)).Parallel && r.get<const CameraOptics>(placed(1u, camera)).Parallel);
        // Picking a placed entity selects its owning Instance.
        for (size_t i = 0; i < 2u; ++i) {
            const auto hits = ResolveHits(r, std::array{placed(i, a), placed(i, camera)}, false);
            expect(hits.size() == 1u && HitEntity(hits.front()) == instances[i]);
        }
        // Instance port overrides survive subgraph edits.
        f.Do(action::nodes::ExposePort{subgraph, graph::PromotedField{b, state::Key<Transform>(), uint16_t(offsetof(Transform, P))}, std::make_unique<std::string>("Position")});
        const auto port = r.get<const graph::SubgraphInterface>(subgraph).Ports.front().Id;
        std::array<uint32_t, 4> words{};
        const vec3 own{7, 0, 0};
        std::memcpy(words.data(), &own, sizeof(own));
        // Unanimated pose components retain instance port values.
        f.Do(action::animation::AddAnimation{"Rotation"});
        f.Do(action::animation::InsertKey{{b, animation::Target<&Transform::R>()}});
        f.Do(action::nodes::SetPortValue{instances[0], port, words});
        expect(ComposedLocal(r, placed(0u, b))->P == own && ComposedLocal(r, placed(1u, b))->P == vec3{3, 0, 0});
        f.Do(action::view::EditOp{b, 0, action::view::EditOp::Pivot});
        expect(LocalAffine(r, placed(0u, b))->P == own && LocalAffine(r, placed(1u, b))->P == vec3{3, 0, 0});
        f.Undo();
        f.Undo();
        expect(ComposedLocal(r, placed(0u, b))->P == vec3{3, 0, 0});
        f.Undo();
        f.Undo();
        f.Do(action::nodes::SetPortValue{instances[0], port, words});
        expect(held(placed(0u, b)) == own && held(placed(1u, b)) == vec3{3, 0, 0} && held(b) == vec3{3, 0, 0});
        // Two choices can place the same subgraph with independent port values.
        f.DefineVariant(instances[0], "position", "custom", subgraph);
        f.DefineVariant(instances[0], "position", "default", subgraph);
        f.SelectVariant(instances[0], "position", "default");
        expect(held(placed(0u, b)) == held(b));
        f.SelectVariant(instances[0], "position", "custom");
        expect(held(placed(0u, b)) == own);
        f.Do(action::selection::Select{instances[0]});
        DrawPanels(f, *f.Panels);
        // Duplicate only selected descendants and preserve parentage, local transforms, subgraph membership and instance port values.
        const auto above = f.AddEmpty("Above");
        f.Do(action::object::SetParent{instances[0], above});
        for (const bool linked : {false, true}) {
            const auto duplicated = [&] { return linked ? f.Add(action::object::DuplicateLinked{}) : f.Add(action::object::Duplicate{}); };
            f.Do(action::selection::Select{above});
            const auto alone = duplicated();
            expect(std::ranges::empty(Children{&r, alone}));
            f.Do(action::object::Delete{});
            f.Do(action::selection::Select{instances[0]});
            const auto sibling = duplicated();
            expect(ParentOrNull(r, sibling) == above && r.get<const Transform>(sibling) == r.get<const Transform>(instances[0]));
            f.Do(action::object::Delete{});
            f.Do(action::selection::Select{b});
            const auto twin = duplicated();
            expect(SubgraphHolding(r, twin) == subgraph && placed(0u, twin) != twin && placed(1u, twin) != twin);
            f.Do(action::object::Delete{});
            f.Do(action::selection::Select{instances[0]});
            f.Do(action::selection::ExtendActive{above});
            const auto duplicate = duplicated();
            const auto below = *Children{&r, duplicate}.begin();
            expect(fatal(r.all_of<Instance>(below)));
            expect(r.get<const Instance>(below).Primary().Subgraph == subgraph && held(PlacedFor(r, below, b)) == own);
            f.Do(action::selection::Select{below});
            f.Do(action::object::Delete{});
        }
        f.Do(UpdateOf<&Transform::P>(b, vec3{4, 0, 0}));
        expect(held(placed(0u, b)) == own);
        f.Do(action::nodes::ClearPortValue{instances[0], port});
        expect(held(placed(0u, b)) == held(b));
        // Use the Instance as parent for items whose original parent lies outside the subgraph.
        const auto outside = f.AddEmpty("Outside");
        f.Do(action::object::SetParent{a, outside});
        f.Do(action::object::SetParent{b, a});
        for (size_t i = 0; i < 2u; ++i) expect(ParentOrNull(r, placed(i, a)) == instances[i] && ParentOrNull(r, placed(i, b)) == placed(i, a));
        // Release the deleted subgraph with its final instance.
        const auto pairs = PlacedPairs(r, instances[1]);
        f.Do(action::nodes::DeleteItems{{subgraph}});
        expect(r.valid(a) && !RootMembership(r, a) && graph::GraphRoot(r, subgraph) == state::Document && PlacedPairs(r, instances[1]) == pairs);
        for (const auto instance : instances) {
            f.Do(action::selection::Select{instance});
            f.Do(action::object::Delete{});
        }
        expect(!r.valid(a) && !r.valid(b) && !r.valid(subgraph));
    });
}

// Compare nested instances and point placements with explicit expansion after each edit.
void InstancedPlacements(GraphFixture &f) {
    auto &r = f.R;
    const auto cube = f.AddCube();
    f.Do(action::nodes::Collapse{FrameScene(r), {cube}});
    const auto cube_subgraph = FindActiveNode(r);
    const auto place = [&](state::Entity subgraph, primitive::Plane shape) {
        const auto mesh = f.AddGenerated(shape);
        const auto points = f.Append(mesh, KindOf<MeshToPoints>), instancer = f.Append(mesh, KindOf<InstanceOnPoints>);
        f.Route(mesh, {f.Node(mesh, 0u), points, instancer});
        f.Do(UpdateOf<&InstanceOnPoints::Subgraph>(instancer, subgraph));
        return mesh;
    };
    const auto plane = place(cube_subgraph, {.Subdivisions = {2u, 1u}});
    const auto instancer = f.Object(plane);
    f.Do(action::nodes::Collapse{FrameScene(r), {instancer}});
    const auto holding = FindActiveNode(r);
    const auto instance = f.Add(action::object::Instantiate{holding});
    const auto outer_plane = place(holding, {});
    const auto outer = f.Object(outer_plane);
    // A point instancer inside a native instance is one addressable proxy, including all its placements.
    const auto scene = FrameScene(r);
    f.Do(action::scene::CollectionText{{}, "Nested", action::scene::CollectionText::New});
    f.Do(action::scene::AssignCollection{r.get<const CollectionView>(scene).Focus, state::Null, {instance, instancer}});
    using Eye = action::scene::SetViewportVisibility;
    f.Do(Eye{Eye::Hide, r.get<const CollectionView>(scene).Focus});
    const auto sites = CollectionQuery{.Root = CollectionQuery::Subtree}.Members(r, scene);
    expect(std::ranges::all_of(sites, [&](auto e) { return !action::scene::CollectionRoute(r, e).empty(); }));
    const auto recount = [&] {
        for (const auto subdivisions : {uvec2{1u, 1u}, uvec2{3u, 2u}}) f.Do(UpdateOf<&primitive::Plane::Subdivisions>(f.Node(plane, 0u), subdivisions));
        f.Do(UpdateOf<&primitive::Plane::HalfExtents>(f.Node(plane, 0u), vec2{2.f, .5f}));
    };
    const auto toggle = [&](state::Entity e) {
        for (const bool visible : {false, true}) f.Do(action::object::SetVisible{visible, e});
    };
    recount();
    for (auto owner : {instance, outer})
        expect(std::ranges::all_of(PlacedPairs(r, owner), [&](auto pair) { return HiddenIn(r, pair.second, scene) == (owner == instance); }));
    f.Do(Eye{Eye::ClearFilters});
    toggle(outer);
    toggle(cube);
    // Include a light to force entity placement at every point.
    const auto light = f.Add(action::object::AddLight{std::make_unique<ObjectCreateInfo>()});
    f.Do(action::nodes::MoveItems{FrameScene(r), cube_subgraph, {light}});
    recount();
    toggle(outer);
    toggle(instancer);
    // Placements added while hidden must appear with the original placements when visibility returns.
    for (const auto [object, mesh] : {std::pair{outer, outer_plane}, {instancer, plane}}) {
        f.Do(action::object::SetVisible{false, object});
        f.Do(UpdateOf<&primitive::Plane::Subdivisions>(f.Node(mesh, 0u), uvec2{4u, 2u}));
        f.Do(action::object::SetVisible{true, object});
    }
    const std::array tree{f.AddCube(), f.AddCube(), f.Add(action::object::AddLight{std::make_unique<ObjectCreateInfo>()})};
    for (const auto child : {tree[1], tree[2]}) f.Do(action::object::SetParent{child, tree[0]});
    f.Do(action::nodes::Collapse{FrameScene(r), {tree.begin(), tree.end()}});
    f.Add(action::object::Instantiate{FindActiveNode(r)});
    // Hiding a parent leaves its placed children visible, matching source scene visibility.
    toggle(tree[0]);
    // Nested instances must reflect changes in the external subgraph's membership.
    f.Do(action::nodes::Collapse{FrameScene(r), {f.AddCube()}});
    const auto outside = FindActiveNode(r);
    f.Do(action::nodes::Collapse{FrameScene(r), {f.Add(action::object::Instantiate{outside})}});
    f.Add(action::object::Instantiate{FindActiveNode(r)});
    const auto gained = f.AddCube();
    f.Do(action::nodes::MoveItems{FrameScene(r), outside, {gained}});
    f.Do(action::nodes::DeleteItems{{gained}});
    // Propagate the Instance material override through point placements.
    const auto material = f.Created<Material>(action::object::AddMaterial{});
    f.Do(action::scene::BindVariantMaterial{.Owner = instance, .Object = cube, .Slot = 0u, .Purpose = BindingPurpose::All, .Material = material});
    // Picking a placed light targets the owning Instance for deletion.
    const auto placed = AllPlaced(r);
    const auto placed_light = std::ranges::find_if(placed, [&](state::Entity e) { return PlacedSource(r, e) == light && SelectionOwner(r, e).first == instance; });
    f.Do(action::selection::Pick{false, ResolveHits(r, std::array{*placed_light}, false).front()});
    f.Do(action::object::Delete{});
    expect(!r.valid(instance));
    toggle(f.Instantiate(ImportedRig(f)));
    // Hiding the nested Instance must preserve its sibling at each point.
    const auto nested = f.Add(action::object::Instantiate{outside});
    f.Do(action::nodes::Collapse{FrameScene(r), {nested, f.AddCube()}});
    place(FindActiveNode(r), {.Subdivisions = {2u, 1u}});
    toggle(nested);
}

// Compare linked copies and two levels of nested instances against explicit expansion.
void NestedPlacements(GraphFixture &f) {
    auto &r = f.R;
    f.Do(action::io::Load{Fixtures / "usd/instancing.usda"});
    // Offset the first cube's vertices from its origin to check box fitting.
    const auto offset_mesh = f.AddGenerated(primitive::Cube{});
    f.AppendShown(offset_mesh, KindOf<TransformElements>, {Set<&TransformElements::Delta, &Transform::P>(vec3{1, 0, 0})});
    const std::array cubes{f.Object(offset_mesh), f.Object(f.AddGenerated(primitive::Cube{}))};
    f.Do(action::physics::SetMotionType{action::physics::SetMotionType::Type::Static, cubes[0]});
    f.Do(action::physics::SetColliderShape{physics::Box{}, true, cubes[0]});
    expect(r.get<const ColliderShape>(cubes[0]).LocalOffset == vec3{1, 0, 0});
    f.Do(action::nodes::Collapse{FrameScene(r), {cubes.begin(), cubes.end()}});
    const auto subgraph = FindActiveNode(r);
    const auto mesh = f.AddGenerated(primitive::Plane{});
    const auto plane = f.Object(mesh);
    const auto to_points = f.Append(mesh, KindOf<MeshToPoints>), instancer = f.Append(mesh, KindOf<InstanceOnPoints>);
    f.Route(mesh, {f.Node(mesh, 0u), to_points, instancer});
    f.Do(UpdateOf<&InstanceOnPoints::Subgraph>(instancer, subgraph));
    // Linked duplicates must place independently without reevaluating the shared graph.
    f.Do(action::selection::Select{plane});
    const auto cooks = Cooks(r);
    const auto linked = f.Add(action::object::DuplicateLinked{});
    expect(Cooks(r) == cooks && linked != plane);
    expect(GeometryUsers(r, plane).size() == 2u && GeometryUsers(r, linked).size() == 2u);
    f.Do(action::nodes::RenameItem{GetMeshEntity(r, linked), "Shared plane"});
    expect(GetName(r, GetMeshEntity(r, plane)) == "Shared plane");
    f.Do(action::nodes::AssignReference{{plane, ReferenceKind::Geometry, 0u}, state::Null});
    expect(GeometryUsers(r, plane).size() == 1u && GeometryUsers(r, linked).size() == 1u);
    f.Undo();
    // Changing geometry drops the duplicate's placements until the original geometry returns.
    const auto cube = f.AddCube();
    for (const auto drawn : {cube, plane}) f.Do(action::nodes::AssignReference{{linked, ReferenceKind::Geometry, 0u}, drawn});
    // Reparenting must preserve a single placement set.
    f.Do(action::object::SetParent{linked, cube});
    f.Do(action::object::ClearParent{linked});
    const auto plane_subgraph = f.CollapseHierarchy(plane);
    const auto inner = f.Add(action::object::Instantiate{plane_subgraph});
    f.Do(UpdateOf<&Transform::P>(inner, vec3{0, 4, 0}));
    const auto outer = f.Add(action::object::Instantiate{f.CollapseHierarchy(inner)});
    f.Do(UpdateOf<&Transform::P>(outer, vec3{6, 0, 0}));
    // Propagate source edits and placement motion through every level.
    f.Do(UpdateOf<&Transform::P>(cubes[1], vec3{0, 2, 0}));
    f.Do(UpdateOf<&Transform::P>(inner, vec3{0, 5, 0}));
    f.Do(UpdateOf<&InstanceOnPoints::Scale>(instancer, vec3{.5f, .5f, .5f}));
    f.Do(action::selection::Select{outer});
    f.Do(action::nodes::AssignReference{{f.Add(action::object::Duplicate{}), ReferenceKind::InstanceSubgraph, 0u}, plane_subgraph});
    // Making the inner instance unique creates a separate placement graph for its plane.
    f.Do(action::nodes::MakeUnique{inner});
    const auto closure = ObjectClosure(r, inner);
    const auto own_plane = *std::ranges::find_if(closure, [&](state::Entity e) { return PlacementsOf(r, e) != nullptr; });
    expect(r.get<const ObjectGeometry>(own_plane).Entity != mesh && PlacementsOf(r, own_plane)->Subgraph == subgraph);
}

state::Entity AddTextToTexture(GraphFixture &f, state::Entity mesh) {
    f.Do(AddNode{mesh, action::nodes::BuiltinSubgraphNode{BuiltinSubgraphId::TextToTexture}});
    const auto node = ActiveNodeOf(f.R, mesh), source = f.Node(mesh, 0u);
    const auto ports = PortIds(f.R, node);
    f.Do(Link{mesh, source, f.Out(source), node, ports.front()});
    f.Do(SetDisplay{mesh, node, ports.back()});
    return node;
}

// The same keys drive the prompt through the port, on the expanded node and after changing its op.
void PortText(GraphFixture &f) {
    auto &r = f.R;
    const auto mesh = f.AddMesh(primitive::Cube{});
    const auto use = AddTextToTexture(f, mesh);
    const auto port = PortIds(r, use)[1];
    const std::array keys{std::pair{1., "moss"}, std::pair{25., "brick"}};
    for (const auto &[frame, text] : keys) {
        f.Do(action::timeline::SetFrame{frame});
        f.Do(action::nodes::SetPortText{use, port, text});
        f.Do(action::animation::InsertKey{{use, PortTarget(port, DataType::String)}});
    }
    // No model is installed: the node has the fault of a node inside it, and holds the results of each.
    const auto *fault = FaultAt(r, std::array{use});
    expect(!f.Fault(use) && fault && *fault == NodeFault::Model);
    const auto &plan = r.get<const CookPlan>(mesh);
    for (uint32_t n = 0u; n < plan.Nodes.size(); ++n) expect(DocumentPath(r, PathOf(plan, n)).back() == (plan.Nodes[n].InBuiltinSubgraph ? use : plan.Nodes[n].Entity)) << n;
    const auto check = [&](auto &&prompt) {
        for (const auto &[frame, text] : keys) {
            f.Do(action::timeline::SetFrame{frame});
            expect(prompt() == text) << frame << text;
        }
    };
    check([&] {
        for (const auto &link : r.get<const CookPlan>(mesh).Inputs)
            if (link.Text) return *link.Text;
        return std::string{};
    });
    f.Do(action::nodes::Expand{use});
    const auto expanded = NodesOf(r, mesh);
    const auto prompted = std::ranges::find_if(expanded, [&](state::Entity node) { return r.all_of<graph::Op>(node) && r.get<const graph::Op>(node).Node == "text2image"; });
    expect(fatal(prompted != expanded.end()));
    const auto prompt = [&] { return r.get<const graph::Op>(*prompted).Texts.at("prompt"); };
    check(prompt);
    f.Do(action::nodes::ChangeOp{*prompted, "edit"});
    check(prompt);
}

// Instances use source geometry and original references.
// Make Unique and hierarchy duplication must remap graph and subgraph operands to the new objects without changing the result.
void ContextualSubgraph(GraphFixture &f) {
    auto &r = f.R;
    const auto nodes_of = [&](state::Entity mesh) {
        auto nodes = NodesOf(r, mesh);
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (const auto *use = r.try_get<const SubgraphNode>(nodes[i]); use && UserSubgraph(use->SubgraphId) != state::Null) nodes.append_range(NodesOf(r, UserSubgraph(use->SubgraphId)));
        }
        return nodes;
    };
    for (const bool collapsed : {false, true}) {
        for (const bool instanced : {false, true}) {
            const auto root = f.AddEmpty("Assembly");
            const auto mesh = f.AddGenerated(primitive::Cube{});
            const auto object = f.Object(mesh), operand = f.Object(f.AddGenerated(primitive::Cube{}));
            f.Do(UpdateOf<&Transform::P>(operand, vec3{.5f, .25f, 0.f}));
            const auto info = f.Append(mesh, KindOf<graph::ObjectInfo>, {Set<&graph::ObjectInfo::Object>(operand)});
            const auto boolean = f.AppendShown(mesh, KindOf<graph::Boolean>, {Set<&graph::Boolean::Operation>(BooleanOperation::Union), Set<&graph::Boolean::Space>(object), From(1u, info)});
            if (collapsed) f.Do(action::nodes::Collapse{mesh, {boolean, info}});
            for (const auto child : {operand, object}) f.Do(action::object::SetParent{child, root});
            const auto shape = f.Shaped(mesh);
            auto own_object = state::Null, own_operand = state::Null;
            const auto find_own = [&](state::Entity own_root) {
                for (const auto child : Children{&r, own_root}) (NodesOf(r, r.get<const ObjectGeometry>(child).Entity).size() > 1u ? own_object : own_operand) = child;
            };
            if (instanced) {
                const auto instance = f.Instantiate(root);
                // The object's own placements do not count as other owners of its geometry.
                f.Do(action::nodes::AssignReference{{object, ReferenceKind::Geometry, 0u}, state::Null});
                expect(r.get<const ObjectGeometry>(object).Entity == mesh);
                f.Do(UpdateOf<&Transform::P>(instance, vec3{2.f, 0.f, 0.f}));
                f.Do(action::nodes::MakeUnique{instance});
                find_own(*Children{&r, instance}.begin());
            } else {
                f.Do(action::selection::Select{object});
                for (const auto e : {operand, root}) f.Do(action::selection::ExtendActive{e});
                const auto copy = f.Add(action::object::Duplicate{});
                f.Do(UpdateOf<&Transform::P>(copy, vec3{2.f, 0.f, 0.f}));
                find_own(copy);
            }
            const auto own = r.get<const ObjectGeometry>(own_object).Entity;
            expect(own != mesh && f.Shaped(own) == shape);
            const auto authored = nodes_of(mesh);
            for (const auto node : nodes_of(own)) {
                expect(!std::ranges::contains(authored, node));
                if (const auto *read = r.try_get<const graph::ObjectInfo>(node)) expect(read->Object == own_operand);
                if (const auto *combined = r.try_get<const graph::Boolean>(node)) expect(combined->Space == own_object);
            }
        }
    }
}

// A selected joint alone cannot duplicate its bone.
void DuplicateSkipsParts(GraphFixture &f) {
    ImportedRig(f);
    const auto part = *f.R.view<const BoneSubPartOf>().begin();
    f.Do(action::selection::Select{part});
    for (const bool linked : {false, true}) {
        const auto living = f.R.Living.size();
        if (linked) f.Do(action::object::DuplicateLinked{});
        else f.Do(action::object::Duplicate{});
        expect(f.R.Living.size() == living && FindActiveEntity(f.R) == part);
    }
}
void LinkedSkinPoses(GraphFixture &f) {
    f.Do(action::io::LoadGltf{RiggedSimple});
    auto &r = f.R;
    const auto skinned = *r.view<const ArmatureModifier>().begin();
    const auto modifier = r.get<const ArmatureModifier>(skinned);
    const auto first = modifier.ArmatureObjectEntity;
    f.Do(action::selection::Select{first});
    const auto second = f.Add(action::object::DuplicateLinked{});
    f.Do(action::selection::Select{skinned});
    const auto mesh_copy = f.Add(action::object::DuplicateLinked{});
    r.patch<ArmatureModifier>(mesh_copy, [&](auto &binding) { binding.ArmatureObjectEntity = second; });
    f.Commit("Bind the copied skin to its armature occurrence");
    const auto target = f.Add(action::object::AddEmpty{std::make_unique<ObjectCreateInfo>(ObjectCreateInfo{.Transform = {.P = {3.f, 0.f, 0.f}}})});
    const auto second_bone = r.get<const ArmatureObject>(second).BoneEntities.front();
    f.Do(action::bone::AddConstraint{action::bone::BoneConstraintKind::CopyTransforms, second_bone});
    f.Do(action::bone::SetConstraintTarget{0u, target, second_bone});
    const auto check = [&] {
        const auto &a = r.get<const ArmaturePoseState>(first), &b = r.get<const ArmaturePoseState>(second);
        const auto mesh = GetMesh(r, r.get<const ObjectGeometry>(skinned).Entity);
        expect(std::ranges::any_of(HandleList(mesh.vertices()), [&](auto v) { return PosedVertex(r, skinned, v) != PosedVertex(r, mesh_copy, v); }));
        const auto &layout = r.get<const PosedLayout>(r.get<const ObjectGeometry>(skinned).Entity);
        expect(std::ranges::contains(layout.Armatures, first) && std::ranges::contains(layout.Armatures, second));
        const auto &ranges = a.Palettes[modifier.DualQuaternion], &other = b.Palettes[modifier.DualQuaternion];
        expect(!ranges.empty() && ranges.size() == other.size()) << fatal;
        const auto &buffers = r.Resources.get<const GpuBuffers>();
        for (uint32_t skin = 0; skin < ranges.size(); ++skin) {
            expect(ranges[skin].Offset != other[skin].Offset);
            const auto one = buffers.ArmatureDeformBuffer.Get(ranges[skin]);
            const auto two = buffers.ArmatureDeformBuffer.Get(other[skin]);
            std::vector<mat4> expected(two.size());
            ComputeDeformMatrices(r.get<const Armature>(modifier.ArmatureEntity), skin, b.BonePoseWorld, expected, modifier.DualQuaternion);
            expect(std::ranges::equal(two, expected));
            expect(!std::ranges::equal(one, two));
        }
    };
    check();
    f.Undo();
    f.Redo();
    check();
}

// Supply the optional parameter attribute on every source vertex.
Shape PositionEdited(GraphFixture &f, state::Entity mesh, PositionEditOp op, float factor, uint32_t repeat, PositionOperationOptions options, float (*value)(const Mesh &, he::VH) = nullptr) {
    auto &meshes = f.Store();
    return EditedSource(f, mesh, [&](uint32_t clone) {
        if (value) options.Input = meshes.AttributeRef(AddValues<float>(meshes, clone, "parameter", value));
        ExecuteGeometryPositions(f.R, {.StoreId = clone, .Selection = AllHandles(Mesh{meshes, clone})}, op, factor, repeat, options);
    });
}
// Use per-vertex widths even when the constant Shrink/Fatten factor is zero.
void ExpectWidthsShrunk(GraphFixture &f, const BuiltGraph &g) { expect(f.Shaped(g.Mesh) == PositionEdited(f, g.Mesh, PositionEditOp::ShrinkFatten, 1.f, 1u, {}, WidthAt)); }
// Repeated smoothing must sample the height-dependent factor once from the input.
void ExpectSmoothFactors(GraphFixture &f, const BuiltGraph &g) {
    const auto smooth = f.R.get<const action::mesh::SmoothVertices>(g.Nodes[5]);
    expect(Near(f.Shaped(g.Mesh).Vertices, PositionEdited(f, g.Mesh, PositionEditOp::Smooth, smooth.Factor, smooth.Repeat, {}, [](const Mesh &mesh, he::VH v) { return .25f * test::Position(mesh, v).z + .5f; }).Vertices));
}
void ExpectRandomAmounts(GraphFixture &f, const BuiltGraph &g) {
    const auto randomize = f.R.get<const action::mesh::Randomize>(g.Nodes[4]);
    expect(Near(f.Shaped(g.Mesh).Vertices, PositionEdited(f, g.Mesh, PositionEditOp::Randomize, randomize.Amount, 1u, {.Randomize = PositionRandomize{randomize.Uniform, randomize.Normal, randomize.Seed}}, [](const Mesh &mesh, he::VH v) { return .1f * Length(test::Position(mesh, v)); }).Vertices));
}
void ExpectSmoothedOffsets(GraphFixture &f, const BuiltGraph &g) {
    const auto offset = PositionEdited(f, g.Mesh, PositionEditOp::Smooth, .5f, 1u, {}).Vertices | std::views::transform([](const Corner &p) { return Corner{2.f * p[0], 2.f * p[1], 2.f * p[2] + 1.f}; }) | std::ranges::to<std::vector>();
    expect(Near(f.Shaped(g.Mesh).Vertices, offset));
}
void ExpectPokes(GraphFixture &f, state::Entity mesh, float (*offset)(const Mesh &, he::FH)) {
    expect(f.Shaped(mesh) == TopologyReference(f, mesh, MeshTopologyOp::Poke, [&](uint32_t clone) { return f.Store().AttributeRef(AddValues<float, AttributeDomain::Face>(f.Store(), clone, "parameter", offset)); }));
}
// Face offsets use width at the mean vertex position.
void ExpectCenterPokes(GraphFixture &f, const BuiltGraph &g) {
    expect(!f.Fault(g.Nodes[1]));
    ExpectPokes(f, g.Mesh, [](const Mesh &m, he::FH face) {
        vec3 sum{};
        float count = 0.f;
        for (const auto v : test::FaceVertices(m, face)) {
            sum += test::Position(m, v);
            count += 1.f;
        }
        const auto center = sum * (1.f / count);
        return .05f * (center.x + center.y + center.z) + .2f;
    });
}
void ExpectCuts(GraphFixture &f, state::Entity mesh, float cuts) {
    expect(f.Shaped(mesh) == EditedSource(f, mesh, [&](uint32_t clone) { f.Run(clone, {Op(MeshTopologyOp::Subdivide, cuts, TopologyFlagSelectAll)}); }));
}

// Compare sorted positions bit for bit.
bool SameBits(const Shape &a, const Shape &b) {
    const auto bits = [](const Shape &shape) { return shape.Vertices | std::views::join | std::views::transform([](float c) { return std::bit_cast<uint32_t>(c); }) | std::ranges::to<std::vector>(); };
    return a == b && bits(a) == bits(b);
}
using action::mesh::DeleteMode;
constexpr auto Cuts = ParameterSocket<&action::mesh::Subdivide::Cuts>;
NodeUpdate OutputType(mx::Type type) {
    return [type](GraphFixture &f, state::Entity node) { f.Do(action::nodes::SetOpOutputType{node, type}); };
}
// An unlinked selection includes every element of the target domain.
NodeUpdate SelectsOn(Element domain) {
    return [domain](GraphFixture &f, state::Entity node) { f.Do(action::nodes::SetInlineSelection{node, std::make_unique<InlineSelection>(InlineSelection{.Domain = domain, .All = true})}); };
}
const std::vector<NodeUpdate> FrontOfDiagonal{Literal("point", vec3{-.5f, 0.f, -.5f}), Literal("normal", vec3{1.f, 0.f, 1.f}), Literal("side", 0)};
NodeUpdate Converts(std::string_view source, std::string_view target, std::string_view mode) {
    return [source, target, mode](GraphFixture &f, state::Entity node) {
        for (const auto [input, value] : {std::pair{"source", source}, std::pair{"target", target}, std::pair{"mode", mode}}) f.Do(OpInputOf(node, input, std::string{value}));
    };
}
const GraphDescription DoubledPositions{primitive::Cube{}, {{"position"}, {"multiply", {Literal("in2", 2.f)}}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}}, {{1, 2, 0, "in1"}, {2, 3, 1}, {0, 3, 0}}, 3};
const GraphDescription ConvertedOffsets{primitive::Cube{}, {{"position"}, {"multiply", {Literal("in2", 2.f)}}, {"convertdomain", {Converts("vertex", "face", "mean")}}, {"add", {Literal("in2", vec3{0.f, 0.f, 1.f})}}, {"convertdomain", {Converts("face", "vertex", "max")}}, {"multiply", {Literal("in2", .25f)}}, {KindOf<SetPosition>}}, {{1, 2, 0, "in1"}, {2, 3, 0, "in"}, {3, 4, 0, "in1"}, {4, 5, 0, "in"}, {5, 6, 0, "in1"}, {6, 7, 1}, {0, 7, 0}}, 7};
// Use explicit Store nodes on the converted domains as the reference.
const GraphDescription StoredOffsets{primitive::Cube{}, {{"position"}, {"multiply", {Literal("in2", 2.f)}}, {"convertdomain", {Converts("vertex", "face", "mean")}}, {KindOf<StoreNamedAttribute>, {Named("a"), Set<&StoreNamedAttribute::Domain>(AttributeDomain::Face)}}, {"geompropvalue", {Text("geomprop", "a"), Literal("default", vec3{})}}, {"add", {Literal("in2", vec3{0.f, 0.f, 1.f})}}, {"convertdomain", {Converts("face", "vertex", "max")}}, {KindOf<StoreNamedAttribute>, {Named("b")}}, {"geompropvalue", {Text("geomprop", "b"), Literal("default", vec3{})}}, {"multiply", {Literal("in2", .25f)}}, {KindOf<SetPosition>}}, {{1, 2, 0, "in1"}, {2, 3, 0, "in"}, {3, 4, 1}, {0, 4, 0}, {5, 6, 0, "in1"}, {6, 7, 0, "in"}, {7, 8, 1}, {4, 8, 0}, {9, 10, 0, "in1"}, {10, 11, 1}, {8, 11, 0}}, 11};
// Separate rotated coordinates enough to keep GPU rounding from changing sort order.
const Transform ConstantDelta{{1.f, 2.f, 3.f}, numeric::AngleAxis(.5f, Normalize(vec3{1.f, 2.f, 3.f})), {2.f, 1.f, .5f}};
// A missing name or type reports an absent attribute and Set Position uses the default.
void ExpectProbeDefault(GraphFixture &f, const BuiltGraph &g) {
    expect(f.Fault(g.Nodes[1]) == NodeFault::NotFound && !f.Fault(g.Nodes[2]));
    expect(Near(f.Shaped(g.Mesh).Vertices, SourcePoints(f, g.Mesh, [](uint32_t, vec3 p) { return p + vec3{0.f, 0.f, 1.f}; })));
}
// Match viewport corner normals using the face normal on flat faces, sector normals at sharp edges and vertex normals elsewhere.
void ExpectCornerNormals(GraphFixture &f, const BuiltGraph &g) {
    expect(!f.Fault(g.Nodes[10]));
    const auto &meshes = f.Store();
    const auto id = f.Output(g.Mesh);
    expect(meshes.Get(id).Classification == uint32_t(CornerClassMode::Mixed));
    const auto shading = meshes.GetCornerNormalView(id);
    const auto stored = meshes.FindAttribute(id, "shading");
    expect(fatal(stored != InvalidOffset));
    const Mesh output{meshes, id};
    std::set<std::array<float, 3>> normals;
    for (const auto face : output.faces()) {
        for (const auto corner : test::FaceHalfedges(output, face)) {
            const auto expected = Normalize(shading[*corner]);
            const auto words = test::AttributeWords(meshes, stored, *corner);
            expect(Length(vec3{std::bit_cast<float>(words[0]), std::bit_cast<float>(words[1]), std::bit_cast<float>(words[2])} - expected) < 1e-5f);
            normals.insert({std::round(expected.x * 1e3f), std::round(expected.y * 1e3f), std::round(expected.z * 1e3f)});
        }
    }
    // Expect more distinct shading normals than faces.
    expect(normals.size() > 6u);
}
// Point-only meshes store colors on vertices.
MeshSource ColoredPoints() {
    MeshSource points;
    std::vector<vec4> colors;
    for (uint32_t i = 0u; i < 4u; ++i) {
        points.Data.Positions.emplace_back(float(i), 0.f, 0.f);
        colors.emplace_back(float(i) / 4.f, .25f, .5f, 1.f);
    }
    points.Data.Edges = {{0u, 1u}, {1u, 2u}, {2u, 3u}};
    test::AddColors(points.Attrs, colors, false);
    return points;
}
void ExpectVertexColors(GraphFixture &f, const BuiltGraph &g) {
    const auto &meshes = f.Store();
    const auto id = f.Output(g.Mesh);
    const auto stored = meshes.FindAttribute(id, "color");
    expect(fatal(stored != InvalidOffset));
    for (const auto v : Mesh{meshes, id}.vertices()) {
        const auto words = test::AttributeWords(meshes, stored, *v);
        const auto expected = test::ColorAt(meshes, id, *v);
        for (uint32_t c = 0u; c < 4u; ++c) expect(std::bit_cast<float>(words[c]) == expected[c]);
    }
}
// Compare Bevel's implicit edge selection with explicit edge and vertex domains.
void ExpectNaturalEdges(GraphFixture &f, const BuiltGraph &g) {
    const auto natural = f.Shaped(g.Mesh);
    const auto shaped = [&](Element domain) {
        SelectsOn(domain)(f, g.Nodes[2]);
        return f.Shaped(g.Mesh);
    };
    expect(natural == shaped(Element::Edge) && natural != shaped(Element::Vertex));
}
bool HoldsSourcePositions(GraphFixture &f, state::Entity mesh, std::string_view name) {
    const auto &meshes = f.Store();
    const auto attribute = meshes.FindAttribute(f.Output(mesh), name);
    if (attribute == InvalidOffset) return false;
    const auto view = meshes.AttributeView<vec3>(attribute);
    return f.WithSource(mesh, [&](uint32_t source) {
        const Mesh points{meshes, source};
        bool held = true;
        for (const auto v : points.vertices()) held = held && view[*v] == test::Position(points, v);
        return held;
    });
}
bool HoldsNoOutputs(GraphFixture &f, state::Entity mesh) {
    bool none = true;
    f.Store().ForEachNamedAttribute(f.Output(mesh), [&](uint32_t, const auto &a) { none = none && !a.NameView().starts_with(".out."); });
    return none;
}
// Capture preserves original positions as rest across Set Position.
const GraphDescription CapturedRest{primitive::Cube{}, {{"position"}, {KindOf<Capture>}, {"position"}, {"multiply", {Literal("in2", 2.f)}}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}, {KindOf<StoreNamedAttribute>, {Named("rest")}}}, {{1, 2, 1}, {0, 2, 0}, {3, 4, 0, "in1"}, {2, 5, 0}, {4, 5, 1}, {5, 6, 0}, {2, 6, 1, {}, 3}}, 6};
// Compare Capture with a named attribute stored before Set Position.
const GraphDescription StoredRest{primitive::Cube{}, {{"position"}, {KindOf<StoreNamedAttribute>, {Named("held")}}, {"position"}, {"multiply", {Literal("in2", 2.f)}}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}, {"geompropvalue", {Text("geomprop", "held"), Literal("default", vec3{})}}, {KindOf<StoreNamedAttribute>, {Named("rest")}}}, {{1, 2, 1}, {0, 2, 0}, {3, 4, 0, "in1"}, {2, 5, 0}, {4, 5, 1}, {5, 7, 0}, {6, 7, 1}}, 7};
void ExpectCapturedRest(GraphFixture &f, const BuiltGraph &g) {
    expect(HoldsSourcePositions(f, g.Mesh, "rest") && HoldsNoOutputs(f, g.Mesh));
    const auto stored = Build(f, StoredRest);
    const auto &meshes = f.Store();
    const auto captured = meshes.AttributeView<vec3>(meshes.FindAttribute(f.Output(g.Mesh), "rest"));
    const auto read = meshes.AttributeView<vec3>(meshes.FindAttribute(f.Output(stored.Mesh), "rest"));
    expect(SameBits(f.Shaped(stored.Mesh), f.Shaped(g.Mesh)));
    for (const auto v : Mesh{meshes, f.Output(g.Mesh)}.vertices()) expect(captured[*v] == read[*v]);
}
uint32_t Marked(GraphFixture &f, state::Entity mesh, std::string_view name) {
    const auto &meshes = f.Store();
    const auto id = f.Output(mesh);
    const auto attribute = meshes.FindAttribute(id, name);
    if (attribute == InvalidOffset || meshes.GetAttribute(attribute).Type != AttributeType::Bool) return UINT32_MAX;
    const auto view = meshes.AttributeView<bool>(attribute);
    return uint32_t(std::ranges::count_if(AllHandles(Mesh{meshes, id}).Get(ElementOf(meshes.GetAttribute(attribute).Domain)), [&](uint32_t handle) { return view[handle]; }));
}
// Check marked element counts in consecutive named outputs and exclude hidden attributes.
void ExpectMarked(GraphFixture &f, state::Entity mesh, std::initializer_list<uint32_t> counts) {
    for (char name = 'a'; const auto count : counts) {
        const auto marked = Marked(f, mesh, std::string(1u, name++));
        expect(marked == count) << std::string(1u, char(name - 1)) << marked;
    }
    expect(HoldsNoOutputs(f, mesh));
}
// Append stores named a, b and so on for successive outputs on their specified domains and display the final store.
GraphDescription StoringOutputs(GraphDescription graph, uint32_t node, std::initializer_list<AttributeDomain> domains) {
    auto output = FieldOutput(std::get<uint16_t>(graph.Nodes[node - 1u].Kind));
    for (char name = 'a'; const auto domain : domains) {
        const auto store = uint32_t(graph.Nodes.size() + 1u);
        graph.Nodes.push_back({KindOf<StoreNamedAttribute>, {Named(std::string(1u, name++)), Set<&StoreNamedAttribute::Domain>(domain)}});
        graph.Links.push_back({graph.Display, store, 0u});
        graph.Links.push_back({node, store, 1u, {}, output++});
        graph.Display = store;
    }
    return graph;
}
const GraphDescription ExtrudedPlane{primitive::Plane{.Subdivisions = {2u, 2u}}, {{KindOf<graph::Extrude>, {Set<&graph::Extrude::OffsetScale>(.5f)}}, {KindOf<action::mesh::Subdivide>}}, {{0, 1, 0}, {1, 2, 0}}, 2};
// Each of four top faces and eight sides splits into four quads and then nine.
void ExpectTopSide(GraphFixture &f, const BuiltGraph &g) {
    ExpectMarked(f, g.Mesh, {16u, 32u});
    // Editing cuts must reuse the extrusion and preserve its outputs for subsequent stores.
    f.Do(UpdateOf<&action::mesh::Subdivide::Cuts>(g.Nodes[2], 2u));
    ExpectMarked(f, g.Mesh, {36u, 72u});
    const auto nodes = f.R.Resources.get<const CookCount>().Nodes;
    f.Do(UpdateOf<&action::mesh::Subdivide::Cuts>(g.Nodes[2], 1u));
    expect(f.R.Resources.get<const CookCount>().Nodes - nodes == 3u) << "cooked" << f.R.Resources.get<const CookCount>().Nodes - nodes;
    ExpectMarked(f, g.Mesh, {16u, 32u});
}
GraphDescription PlaneUnder(uint16_t kind, std::vector<NodeUpdate> updates) { return {primitive::Plane{.Subdivisions = {2u, 2u}}, {{kind, std::move(updates)}}, {{0, 1, 0}}, 1}; }
template<uint32_t... Counts> constexpr auto Marks = [](GraphFixture &f, const BuiltGraph &g) { ExpectMarked(f, g.Mesh, {Counts...}); };
GraphDescription Generated(std::vector<NodeUpdate> updates) {
    updates.push_back(Set<&primitive::Cylinder::Slices>(8u));
    return {primitive::Cube{}, {{KindOf<primitive::Cylinder>, std::move(updates)}}, {}, 1};
}
// Intersection side faces come from the bar and caps from the cube.
// Intersection edges separate faces from different sources.
void ExpectBooleanOutputs(GraphFixture &f, const BuiltGraph &g) {
    const auto &meshes = f.Store();
    const auto id = f.Output(g.Mesh);
    const auto edges = meshes.AttributeView<bool>(meshes.FindAttribute(id, "a"));
    const auto faces = meshes.AttributeView<bool>(meshes.FindAttribute(id, "b"));
    const Mesh output{meshes, id};
    uint32_t bar = 0u, intersection = 0u;
    for (const auto face : output.faces()) {
        bar += faces[*face];
        expect(faces[*face] == (std::abs(test::Normal(output, face).x) < .5f));
    }
    for (const auto e : output.edges()) {
        const auto h = test::Halfedge(output, e);
        intersection += edges[*e];
        expect(edges[*e] == (faces[*test::Face(output, h)] != faces[*test::Face(output, test::Opposite(output, h))]));
    }
    expect(bar > 0u && intersection >= 8u && HoldsNoOutputs(f, g.Mesh)) << "bar" << bar << "intersection" << intersection;
}
const primitive::Circle EdgeLoop{.Segments = 8u, .Fill = primitive::FillType::None};
void ExpectHull(GraphFixture &f, const BuiltGraph &g) {
    const auto faces = Mesh{f.Store(), f.Output(g.Mesh)}.FaceCount();
    expect(faces > 0u);
    ExpectMarked(f, g.Mesh, {faces});
}
void ExpectDrawsSurface(GraphFixture &f, const BuiltGraph &g) {
    const auto drawn = f.Shaped(g.Mesh);
    expect(Mesh{f.Store(), f.Output(g.Mesh)}.HasClosedSurface());
    f.Do(SetDisplay{g.Mesh, g.Nodes[3]});
    expect(f.Shaped(g.Mesh).Faces == drawn.Faces);
    f.Do(SetDisplay{g.Mesh, g.Nodes[2]});
}
void ExpectHeat(GraphFixture &f, state::Entity mesh, auto &&value) {
    const auto id = f.Output(mesh), heat = f.Store().FindAttribute(id, "heat");
    expect(fatal(heat != InvalidOffset));
    const auto view = f.Store().AttributeView<float>(heat);
    const Mesh output{f.Store(), id};
    for (const auto v : output.vertices()) expect(std::abs(view[*v] - value(test::Position(output, v))) < 1e-3f) << view[*v];
}
void ExpectNoFaults(GraphFixture &f, const BuiltGraph &g) {
    for (uint32_t n = 0u; n < g.Nodes.size(); ++n) expect(!f.Fault(g.Nodes[n])) << "node" << n << int(f.Fault(g.Nodes[n]).value_or(NodeFault{}));
}
const primitive::Plane SampledPlane{.HalfExtents = vec2{.5f}, .Subdivisions = {4u, 4u}};
const GraphDescription::Node Box{KindOf<VolumeBox>, {Set<&VolumeBox::VoxelSize>(.25f), Set<&VolumeBox::Min>(vec3{-2.f}), Set<&VolumeBox::Max>(vec3{2.f})}};
const GraphDescription::Node SampleHeat{KindOf<SampleVolume>, {Named("density"), Named("heat", 1u)}};
const auto OnVoxels = Set<&StoreNamedAttribute::Domain>(AttributeDomain::Voxel);
const std::array<GraphData, 92> DataGraphs{{
    // The deleted column leaves gaps before the points.
    {"DeletedPoints", {primitive::Plane{.Subdivisions = {4u, 4u}}, {{"position"}, {"extract", {Literal("index", 0)}}, {"ifgreater", {Literal("value1", -.75f)}}, {KindOf<action::mesh::Delete>}, {KindOf<MeshToPoints>}, {"geompropvalue", {Text("geomprop", "heat"), Literal("default", 0.f)}}, {"ifgreater", {Literal("value2", .75f)}}, {KindOf<action::mesh::Delete>}}, {{1, 2, 0, "in"}, {2, 3, 0, "value2"}, {0, 4, 0}, {3, 4, 1}, {4, 5, 0}, {6, 7, 0, "value1"}, {5, 8, 0}, {7, 8, 1}}, 8, AddHeightHeat}, [](GraphFixture &f, const BuiltGraph &g) {
         const auto points = f.Shaped(g.Mesh).Vertices;
         expect(points.size() == 16u && std::ranges::all_of(points, [](const Corner &p) { return p[0] > -.75f && p[2] < .75f; })); }, [](GraphFixture &f, state::Entity mesh) {
         // Turn selected vertices into points.
         f.EnterEdit(Element::Vertex);
         f.Do(SetDisplay{mesh, f.Node(mesh, 4u)});
         f.Do(action::selection::SelectAll{});
         f.Do(SetDisplay{mesh, f.Node(mesh, 5u)}); }},
    // The extruded and joined wires reuse the handles of the deleted ones, and one step of the drag deletes every wire.
    {"ReusedWires", {EdgeLoop, {{"position"}, {"extract", {Literal("index", 0)}}, {"ifgreater", {Literal("value2", .1f)}}, {KindOf<action::mesh::Delete>}, {KindOf<graph::Extrude>, {Set<&graph::Extrude::Mode>(action::mesh::ExtrudeMode::Vertices), Set<&graph::Extrude::OffsetScale>(.5f)}}, {KindOf<Join>}}, {{1, 2, 0, "in"}, {2, 3, 0, "value1"}, {0, 4, 0}, {3, 4, 1}, {4, 5, 0}, {5, 6, 0}, {0, 6, 0}}, 6}, nullptr, nullptr},
    {"ExtrudeSubdivide", {primitive::Plane{}, {{KindOf<graph::Extrude>}, {KindOf<action::mesh::Subdivide>, {Set<&action::mesh::Subdivide::Cuts>(2u)}}}, {{0, 1, 0}, {1, 2, 0}}, 2}, nullptr, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&action::mesh::Subdivide::Cuts>(f.Node(mesh, 2u), 3u)); }},
    {"ScalePositions", DoubledPositions, [](GraphFixture &f, const BuiltGraph &g) { expect(Near(f.Shaped(g.Mesh).Vertices, SourcePoints(f, g.Mesh, [](uint32_t, vec3 p) { return 2.f * p; }))); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 2u), "in2", 3.f); }, CalledInput{1u, vec3{}}},
    // Override Extrude's face domain to read positions directly on vertices.
    {"CompareSelectsExtrusion", {primitive::Cube{}, {{"position"}, {"extract", {Literal("index", 2)}}, {"ifgreater", {Literal("value2", 0.f)}}, {KindOf<graph::Extrude>, {SelectsOn(Element::Vertex)}}}, {{1, 2, 0, "in"}, {2, 3, 0, "value1"}, {3, 4, 1}, {0, 4, 0}}, 4}, ExpectUpperExtruded, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 2u), "index", 0); }, CalledInput{2u, false}},
    {"NamedAttributeReads", {primitive::Plane{}, {{"geompropvalue", {Text("geomprop", "offset"), Literal("default", vec3{})}}, {KindOf<SetPosition>}}, {{1, 2, 1}, {0, 2, 0}}, 2, AddOffsets}, [](GraphFixture &f, const BuiltGraph &g) { expect(Near(f.Shaped(g.Mesh).Vertices, SourcePoints(f, g.Mesh, [](uint32_t v, vec3 p) { return p + OffsetOf(v); }))); }, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&SetPosition::Offset>(f.Node(mesh, 2u), false)); }, CalledInput{0u, vec3{}}},
    // The rings at the major radius have zero curvature and stay with either comparison.
    {"CurvatureSelectsOuterTorus", {primitive::Torus{}, {{"curvature", {Text("kind", "gaussian")}}, {"ifgreater", {Literal("value2", .1f)}}, {KindOf<action::mesh::Delete>}}, {{1, 2, 0, "value1"}, {2, 3, 1}, {0, 3, 0}}, 3}, [](GraphFixture &f, const BuiltGraph &g) {
         const auto [outer, inner] = OuterInner(f, g.Mesh);
         expect(outer == 0u && inner > 0u) << "outer" << outer << "inner" << inner; }, [](GraphFixture &f, state::Entity mesh) {
         // Reversing operands in one gesture selects curvatures below the threshold.
         const auto curvature = f.Node(mesh, 1u), compare = f.Node(mesh, 2u);
         const auto first = f.OpSocket(compare, "value1");
         f.Stage(action::nodes::Unlink{mesh, compare, first}, OpInputOf(compare, "value1", action::nodes::OpLiteral{mx::Type::Float, {std::bit_cast<uint32_t>(.1f)}}), Link{mesh, curvature, f.Out(curvature), compare, f.OpSocket(compare, "value2")});
         f.CommitGesture();
         const auto [outer, inner] = OuterInner(f, mesh);
         expect(inner == 0u && outer > 0u) << "outer" << outer << "inner" << inner; }, CalledInput{1u, false}},
    {"StorePromotes", {primitive::Plane{}, {{"position"}, {KindOf<StoreNamedAttribute>, {Named("rest")}}, {KindOf<action::mesh::Subdivide>, {Set<&action::mesh::Subdivide::Cuts>(2u)}}}, {{1, 2, 1}, {0, 2, 0}, {2, 3, 0}}, 3}, [](GraphFixture &f, const BuiltGraph &g) { expect(RestMatches(f, g.Mesh)); }, [](GraphFixture &f, state::Entity mesh) {
         f.Do(UpdateOf<&action::mesh::Subdivide::Cuts>(f.Node(mesh, 3u), 3u));
         expect(RestMatches(f, mesh)); }},
    // Vertex conversion accepts any incident selected face, giving 16 boundary vertices and four surviving interior faces.
    // Face conversion requires all vertices, excluding every face here.
    {"DomainMismatch", {primitive::Plane{.Subdivisions = {4u, 4u}}, {{"boundary", {Text("domain", "vertex")}}, {"boundary", {Text("domain", "face")}}, {"and"}, {KindOf<action::mesh::Delete>}}, {{1, 3, 0, "in1"}, {2, 3, 0, "in2"}, {3, 4, 1}, {0, 4, 0}}, 4}, [](GraphFixture &f, const BuiltGraph &g) { expect(!f.Fault(g.Nodes[3])); }, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&action::mesh::Delete::Mode>(f.Node(mesh, 4u), DeleteMode::Faces)); }, {}, 4u, 16u},
    {"JoinGenerated", {primitive::Cube{}, {{KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{2.f, .5f, 1.f})}}, {KindOf<Join>}}, {{0, 2, 0}, {1, 2, 0}}, 2, AddWeights}, ExpectJoinedDefaults, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&primitive::Cube::HalfExtents>(f.Node(mesh, 1u), vec3{.5f, .5f, .5f})); }},
    {"BooleanIntersection", {primitive::Cube{}, {{KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{2.f, .25f, .75f})}}, {KindOf<graph::Boolean>, {Set<&graph::Boolean::Operation>(BooleanOperation::Intersection)}}}, {{0, 2, 0}, {1, 2, 1}}, 2}, [](GraphFixture &f, const BuiltGraph &g) { expect(std::abs(OutputVolume(f, g.Mesh) - 1.5) < 1e-4); }, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&graph::Boolean::Operation>(f.Node(mesh, 2u), BooleanOperation::Union)); }},
    // Deleting the top vertices removes the sides and exposes a loop already bounded by the remaining face.
    {"BoundaryFillsHole", {primitive::Cube{}, {{"position"}, {"extract", {Literal("index", 2)}}, {"ifgreater", {Literal("value2", .9f)}}, {KindOf<action::mesh::Delete>, {Set<&action::mesh::Delete::Mode>(DeleteMode::Faces)}}, {"boundary"}, {KindOf<action::mesh::Fill>}}, {{1, 2, 0, "in"}, {2, 3, 0, "value1"}, {3, 4, 1}, {5, 6, 1}, {0, 4, 0}, {4, 6, 0}}, 6}, [](GraphFixture &f, const BuiltGraph &g) {
         const Mesh output{f.Store(), f.Output(g.Mesh)};
         expect(output.FaceCount() == 6u && output.HasClosedSurface()) << "faces" << output.FaceCount();
         expect(std::abs(test::EnclosedVolume(output).value_or(-1.0) - 8.0) < 1e-4); }, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&action::mesh::Delete::Mode>(f.Node(mesh, 4u), DeleteMode::Vertices)); }, CalledInput{2u, false}, {}, 1u},
    {"LinkedDeletesComponent", {primitive::Cube{}, {{KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{.5f, .5f, .5f})}}, {KindOf<Join>}, {"position"}, {"extract", {Literal("index", 2)}}, {"ifgreater", {Literal("value2", .9f)}}, {"linked"}, {KindOf<action::mesh::Delete>}}, {{0, 2, 0}, {1, 2, 0}, {2, 7, 0}, {3, 4, 0, "in"}, {4, 5, 0, "value1"}, {5, 6, 0}, {6, 7, 1}}, 7}, [](GraphFixture &f, const BuiltGraph &g) {
         const Mesh output{f.Store(), f.Output(g.Mesh)};
         expect(output.VertexCount() == 8u && output.FaceCount() == 6u) << "vertices" << output.VertexCount() << "faces" << output.FaceCount();
         expect(std::abs(test::EnclosedVolume(output).value_or(-1.0) - 1.0) < 1e-4); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 5u), "value2", 10.f); }, {}, {}, 12u},
    // Growing the three columns beyond x = 1.5 by one step includes the adjacent column.
    {"AdjacentDeletesRing", {primitive::Plane{.HalfExtents = {4.f, 4.f}, .Subdivisions = {8u, 8u}}, {{"position"}, {"extract", {Literal("index", 0)}}, {"ifgreater", {Literal("value2", 1.5f)}}, {"adjacent"}, {KindOf<action::mesh::Delete>}}, {{0, 5, 0}, {1, 2, 0, "in"}, {2, 3, 0, "value1"}, {3, 4, 0}, {4, 5, 1}}, 5}, [](GraphFixture &f, const BuiltGraph &g) { ExpectColumnsThrough(f, g.Mesh, 0); },
     // Shrinking once leaves two columns beyond x = 2.5.
     [](GraphFixture &f, state::Entity mesh) {
         Text("mode", "less")(f, f.Node(mesh, 4u));
         ExpectColumnsThrough(f, mesh, 2);
     }},
    // The +x boundary edge at maximum z defines a five-edge ring along z.
    // Growing adds 13 adjacent edges and removes two rows of four faces on deletion.
    // Shrinking removes every ring edge because each touches an unselected edge.
    {"EdgeRingAdjacentDeletes", {primitive::Plane{.HalfExtents = {2.f, 2.f}, .Subdivisions = {4u, 4u}}, {{"planeside", {Literal("point", vec3{2.625f, 0.f, 0.f}), Literal("normal", vec3{2.f, 0.f, 1.f}), Literal("side", 0)}}, {"edgering"}, {"adjacent", {Text("domain", "edge")}}, {KindOf<action::mesh::Delete>, {Set<&action::mesh::Delete::Mode>(DeleteMode::Edges)}}}, {{1, 2, 0}, {2, 3, 0}, {3, 4, 1}, {0, 4, 0}}, 4}, nullptr, [](GraphFixture &f, state::Entity mesh) { Text("mode", "less")(f, f.Node(mesh, 3u)); }, {}, 8u, 16u},
    // The rim identifies the entire open box by connectivity and excludes the enclosed cube.
    // No face has only rim edges, so conversion to faces preserves both components.
    {"BoundaryLinkedDeletes", {primitive::Cube{}, {{"position"}, {"extract", {Literal("index", 2)}}, {"ifgreater", {Literal("value2", .9f)}}, {KindOf<action::mesh::Delete>, {Set<&action::mesh::Delete::Mode>(DeleteMode::Faces)}}, {KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{.5f, .5f, .5f})}}, {KindOf<Join>}, {"boundary"}, {"linked"}, {KindOf<action::mesh::Delete>}}, {{1, 2, 0, "in"}, {2, 3, 0, "value1"}, {3, 4, 1}, {0, 4, 0}, {4, 6, 0}, {5, 6, 0}, {7, 8, 0}, {8, 9, 1}, {6, 9, 0}}, 9}, nullptr, [](GraphFixture &f, state::Entity mesh) { Text("domain", "face")(f, f.Node(mesh, 8u)); }, {}, 6u, 11u},
    {"Unwrap", {primitive::UVSphere{}, {{KindOf<Unwrap>, {Set<&Unwrap::Angle>(0.f), Set<&Unwrap::Padding>(64u)}}}, {{0, 1, 0}}, 1}, [](GraphFixture &f, const BuiltGraph &g) { expect(!f.Fault(g.Nodes[1]) && f.Store().FindTexcoords(f.Output(g.Mesh), "st") != InvalidOffset); }, nullptr},
    // Supply smooth normals to prevent flat shading from introducing creases.
    {"SmoothSurfaceIcoSphere", {primitive::IcoSphere{.Subdivisions = 1}, {{KindOf<Shade>}, {KindOf<SmoothSurface>}}, {{0, 1, 0}, {1, 2, 0}}, 2}, ExpectSmoothedTowardSphere, [](GraphFixture &f, state::Entity mesh) {
         const auto vertices = Mesh{f.Store(), f.Output(mesh)}.VertexCount();
         f.Do(UpdateOf<&SmoothSurface::Cuts>(f.Node(mesh, 2u), 4u));
         expect(Mesh{f.Store(), f.Output(mesh)}.VertexCount() > vertices);
     }},
    // Triangulation gives 12 cap triangles and eight side quads, each subdivided into (cuts + 1)^2 faces.
    {"SmoothSurfacePolygons", {primitive::Cylinder{.Slices = 8u}, {{KindOf<SmoothSurface>}}, {{0, 1, 0}}, 1}, [](GraphFixture &f, const BuiltGraph &g) { expect(Mesh{f.Store(), f.Output(g.Mesh)}.HasClosedSurface()); }, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&SmoothSurface::Cuts>(f.Node(mesh, 1u), 1u)); }, {}, 180u, 80u},
    // Flipping one side leaves unpaired corners at the boundary and fails the closed-surface check.
    // Flipping all faces restores opposite pairs.
    {"SmoothSurfaceFlippedSide", {primitive::Cylinder{.Slices = 8u}, {{"planeside", {Literal("normal", vec3{1.f, 0.f, 1.f}), Literal("side", 0)}}, {KindOf<action::mesh::FlipNormals>}, {KindOf<SmoothSurface>}}, {{1, 2, 1}, {0, 2, 0}, {2, 3, 0}}, 3}, [](GraphFixture &f, const BuiltGraph &g) { expect(f.Fault(g.Nodes[3]) == NodeFault::NotClosed); }, [](GraphFixture &f, state::Entity mesh) {
         SetLiteral(f, f.Node(mesh, 1u), "point", vec3{-5.f, 0.f, -5.f});
         expect(!f.Fault(f.Node(mesh, 3u))); }, {}, {}, 180u},
    // Boolean requires paired corners throughout the cylinder.
    // With consistent winding the intersection equals the cylinder inside the cube.
    {"BooleanFlippedSide", {primitive::Cylinder{.Slices = 8u}, {{"planeside", {Literal("normal", vec3{1.f, 0.f, 1.f}), Literal("side", 0)}}, {KindOf<action::mesh::FlipNormals>}, {KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{2.f})}}, {KindOf<graph::Boolean>, {Set<&graph::Boolean::Operation>(BooleanOperation::Intersection)}}}, {{1, 2, 1}, {0, 2, 0}, {2, 4, 0}, {3, 4, 1}}, 4}, [](GraphFixture &f, const BuiltGraph &g) { expect(f.Fault(g.Nodes[4]) == NodeFault::NotClosed); }, [](GraphFixture &f, state::Entity mesh) {
         SetLiteral(f, f.Node(mesh, 1u), "point", vec3{5.f, 0.f, 5.f});
         expect(!f.Fault(f.Node(mesh, 4u)));
         expect(std::abs(OutputVolume(f, mesh) - 4.0 * std::numbers::sqrt2) < 1e-4); }},
    // The field 1 - distance from origin gives smaller spheres at higher levels.
    {"LevelSetSphere", {primitive::Cube{}, {{"position"}, {"magnitude"}, {"multiply", {Literal("in2", -1.f)}}, {"add", {Literal("in2", .6f)}}, {KindOf<LevelSet>}}, {{1, 2, 0, "in"}, {2, 3, 0, "in1"}, {3, 4, 0, "in1"}, {4, 5, 0}}, 5}, [](GraphFixture &f, const BuiltGraph &g) { ExpectSphere(f, g.Mesh, .6); }, [](GraphFixture &f, state::Entity mesh) {
         f.Do(UpdateOf<&LevelSet::Level>(f.Node(mesh, 5u), .2f));
         ExpectSphere(f, mesh, .4);
         // The whole box is inside at a low level.
         f.Stage(UpdateOf<&LevelSet::VoxelSize>(f.Node(mesh, 5u), .3f));
         f.Do(UpdateOf<&LevelSet::Level>(f.Node(mesh, 5u), -2.f));
         expect(std::abs(OutputVolume(f, mesh) - 8.0) < 1e-4) << OutputVolume(f, mesh); }},
    {"SubdivisionSurfaceCube", {primitive::Cube{}, {{KindOf<SubdivisionSurface>, {Set<&SubdivisionSurface::Limit>(false)}}}, {{0, 1, 0}}, 1, AddHeightHeat}, ExpectCatmullClarkCube, [](GraphFixture &f, state::Entity mesh) {
         f.Do(UpdateOf<&SubdivisionSurface::Levels>(f.Node(mesh, 1u), 2u));
         expect(Mesh{f.Store(), f.Output(mesh)}.VertexCount() == 98u);
     }},
    // Disabling boundary interpolation preserves only children of the four interior faces, while creased boundaries retain every face.
    {"SubdivisionSurfaceHoles", {primitive::Plane{.Subdivisions = {4u, 4u}}, {{KindOf<SubdivisionSurface>, {Set<&SubdivisionSurface::Boundary>(BoundaryInterpolation::None)}}}, {{0, 1, 0}}, 1}, nullptr, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&SubdivisionSurface::Boundary>(f.Node(mesh, 1u), BoundaryInterpolation::EdgeOnly)); }, {}, 16u, 64u},
    // A cylinder seen along its axis projects to its cap polygon, and seen across it to a rectangle.
    {"ProjectCylinder", {primitive::Cylinder{.Slices = 32}, {{KindOf<Project>, {Set<&Project::Normal>(vec3{0.f, 1.f, 0.f})}}}, {{0, 1, 0}}, 1}, [](GraphFixture &f, const BuiltGraph &g) { ExpectOneFaceOfArea(f, g.Mesh, 16.0 * std::sin(std::numbers::pi / 16.0)); }, [](GraphFixture &f, state::Entity mesh) {
         f.Do(UpdateOf<&Project::Normal>(f.Node(mesh, 1u), vec3{0.f, 0.f, 1.f}));
         ExpectOneFaceOfArea(f, mesh, 4.0); }},
    {"MinkowskiBoxes", {primitive::Cube{}, {{KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{.5f, .25f, .125f})}}, {KindOf<Minkowski>}}, {{1, 2, 1}, {0, 2, 0}}, 2}, [](GraphFixture &f, const BuiltGraph &g) { expect(std::abs(OutputVolume(f, g.Mesh) - 3.0 * 2.5 * 2.25) < 1e-3) << "sum volume" << OutputVolume(f, g.Mesh); }, [](GraphFixture &f, state::Entity mesh) {
         f.Do(UpdateOf<&Minkowski::Operation>(f.Node(mesh, 2u), MinkowskiOperation::Difference));
         expect(std::abs(OutputVolume(f, mesh) - 1.0 * 1.5 * 1.75) < 1e-3); }},
    {"SourceInstances", {primitive::Plane{}, {{KindOf<MeshToPoints>}, {KindOf<InstanceOnPoints>}}, {{0, 1, 0}, {1, 2, 0}, {0, 2, 1}}, 2}, ExpectSourceInstances, UnlinkInstance},
    // Preserve input order when unlinking by index from Join.
    {"JoinLinks", {primitive::Cube{}, {{KindOf<primitive::Cube>}, {KindOf<primitive::Cube>}, {KindOf<Join>}}, {{0, 3, 0}, {1, 3, 0}, {2, 3, 0}}, 3}, nullptr, [](GraphFixture &f, state::Entity mesh) {
         const auto join = f.Node(mesh, 3u);
         const auto links = f.R.get<const NodeInputs>(join).Links;
         f.Do(action::nodes::Unlink{mesh, join, 0u, 1u});
         expect(f.R.get<const NodeInputs>(join).Links == std::vector{links[0], links[2]}); }, {}, 18u, 12u},
    // Two crossing unit bars remove volume 2 + 2 - 1 from a cube of volume 8.
    {"BooleanCutters", {primitive::Cube{}, {{KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{.5f, .5f, 2.f})}}, {KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{2.f, .5f, .5f})}}, {KindOf<graph::Boolean>}}, {{0, 3, 0}, {1, 3, 1}, {2, 3, 1}}, 3}, [](GraphFixture &f, const BuiltGraph &g) { expect(std::abs(OutputVolume(f, g.Mesh) - 5.0) < 1e-3) << OutputVolume(f, g.Mesh); }, [](GraphFixture &f, state::Entity mesh) {
         f.Do(action::nodes::Unlink{mesh, f.Node(mesh, 3u), 1u, 0u});
         expect(std::abs(OutputVolume(f, mesh) - 6.0) < 1e-3) << OutputVolume(f, mesh); }},
    // Join appends the source cube after the taller box.
    // Delete selects only the box's upper vertices, and the edit adds the cube's.
    {"JoinedSelection", {primitive::Cube{}, {{KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{1.f, 2.f, 1.f})}}, {KindOf<Join>}, {"position"}, {"extract", {Literal("index", 1)}}, {"ifgreater", {Literal("value2", 1.5f)}}, {KindOf<action::mesh::Delete>}}, {{1, 2, 0}, {0, 2, 0}, {3, 4, 0, "in"}, {4, 5, 0, "value1"}, {5, 6, 1}, {2, 6, 0}}, 6}, ExpectJoinedSelection, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 5u), "value2", .5f); }, CalledInput{4u, false}},
    // Both endpoints must lie in front of the plane.
    // The equatorial edge selects a 32-edge loop bordering 64 faces.
    // Tilting the plane selects a 16-edge tube loop bordering 32 faces.
    {"EdgeLoopDeletesRing", {primitive::Torus{}, {{"planeside", {Literal("point", vec3{0.f, 0.f, 1.48f}), Literal("normal", vec3{.0985f, 0.f, 1.f}), Literal("side", 0)}}, {"convertdomain", {Converts("vertex", "edge", "all")}}, {"edgeloop"}, {KindOf<action::mesh::Delete>, {Set<&action::mesh::Delete::Mode>(DeleteMode::Edges)}}}, {{1, 2, 0, "in"}, {2, 3, 0}, {3, 4, 1}, {0, 4, 0}}, 4}, nullptr, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 1u), "normal", vec3{0.f, .1989f, 1.f}); }, {}, 32u * 16u - 64u, 32u * 16u - 32u},
    // Override Mark Sharp's edge domain to smooth faces with every vertex in front of the plane (top and +x).
    {"FaceFieldMarksSharp", {primitive::Cube{}, {{"planeside", FrontOfDiagonal}, {"convertdomain", {Converts("vertex", "face", "all")}}, {KindOf<MarkSharp>, {Set<&MarkSharp::Sharp>(false), SelectsOn(Element::Face)}}}, {{1, 2, 0, "in"}, {2, 3, 1}, {0, 3, 0}}, 3}, [](GraphFixture &f, const BuiltGraph &g) {
         const auto &meshes = f.Store();
         const Mesh marked{meshes, f.Output(g.Mesh)};
         std::vector<vec3> smooth;
         for (const auto face : marked.faces()) {
             if (!meshes.SharpFaces(marked.GetStoreId()).GetOr(*face)) smooth.push_back(test::Normal(marked, face));
         }
         std::ranges::sort(smooth, {}, [](vec3 n) { return std::array{n.x, n.y, n.z}; });
         expect(smooth == std::vector<vec3>{{0.f, 0.f, 1.f}, {1.f, 0.f, 0.f}}); }, nullptr},
    {"FaceFieldFills", {primitive::Cube{}, {{"planeside", FrontOfDiagonal}, {"convertdomain", {Converts("vertex", "face", "all")}}, {KindOf<action::mesh::Fill>, {SelectsOn(Element::Face)}}}, {{1, 2, 0, "in"}, {2, 3, 1}, {0, 3, 0}}, 3}, nullptr, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 1u), "side", 1); }, {}, 5u},
    {"WidthsShrinkFatten", {primitive::Cube{}, {{"position"}, {"dotproduct", {Literal("in2", vec3{.05f, .05f, .05f})}}, {"add", {Literal("in2", .2f)}}, {KindOf<action::mesh::ShrinkFatten>}}, {{1, 2, 0, "in1"}, {2, 3, 0, "in1"}, {3, 4, ParameterSocket<&action::mesh::ShrinkFatten::Distance>}, {0, 4, 0}}, 4}, ExpectWidthsShrunk, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 3u), "in2", .3f); }, CalledInput{2u, 0.f}},
    {"BoundaryMoves", {primitive::Plane{.Subdivisions = {4u, 4u}}, {{"boundary", {Text("domain", "vertex")}}, {"position"}, {"multiply", {Literal("in2", .5f)}}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}}, {{1, 4, 2}, {2, 3, 0, "in1"}, {3, 4, 1}, {0, 4, 0}}, 4}, [](GraphFixture &f, const BuiltGraph &g) { expect(f.Shaped(g.Mesh) != f.WithSource(g.Mesh, [&](uint32_t id) { return Describe(f.Store(), id); })); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 3u), "in2", .25f); }, CalledInput{0u, false}},
    // Compare a stored constant through Dot with a single-point sum of two literals.
    {"ConstantCuts", {primitive::Plane{}, {{"constant", {Literal("value", 2)}}, {"dot"}, {KindOf<action::mesh::Subdivide>}}, {{1, 2, 0, "in"}, {2, 3, Cuts}, {0, 3, 0}}, 3}, [](GraphFixture &f, const BuiltGraph &g) { ExpectCuts(f, g.Mesh, 2.f); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 1u), "value", 3); }},
    {"SumCuts", {primitive::Plane{}, {{"add", {Literal("in1", 1), Literal("in2", 1)}}, {KindOf<action::mesh::Subdivide>}}, {{1, 2, Cuts}, {0, 2, 0}}, 2}, [](GraphFixture &f, const BuiltGraph &g) { ExpectCuts(f, g.Mesh, 2.f); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 1u), "in2", 2); }},
    // Each outer quad has three sides with two cuts and one with three.
    // Partitioning planar quads preserves volume.
    {"SubdivideToLength", {primitive::Torus{.MajorSegments = 12, .MinorSegments = 6}, {{KindOf<action::mesh::Subdivide>, {Set<&action::mesh::Subdivide::MaxLength>(.24f)}}}, {{0, 1, 0}}, 1}, [](GraphFixture &f, const BuiltGraph &g) {
         const auto [faces, source] = f.WithSource(g.Mesh, [&](uint32_t id) { const Mesh mesh{f.Store(), id}; return std::pair{mesh.FaceCount(), test::EnclosedVolume(mesh).value_or(-1.0)}; });
         const Mesh output{f.Store(), f.Output(g.Mesh)};
         const auto volume = test::EnclosedVolume(output).value_or(-1.0);
         expect(output.HasClosedSurface() && output.FaceCount() > faces && std::abs(volume - source) < 1e-5 * source) << "faces" << output.FaceCount() << "volume" << volume << "vs" << source; }, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&action::mesh::Subdivide::MaxLength>(f.Node(mesh, 1u), .3f)); }},
    {"StoreFaceValue", {primitive::Cube{}, {{"constant", {Literal("value", 2.5f)}}, {KindOf<StoreNamedAttribute>, {Set<&StoreNamedAttribute::Domain>(AttributeDomain::Face), Named("heat")}}}, {{1, 2, 1}, {0, 2, 0}}, 2}, [](GraphFixture &f, const BuiltGraph &g) {
         const auto &meshes = f.Store();
         const auto heat = meshes.FindAttribute(f.Output(g.Mesh), "heat");
         expect(fatal(heat != InvalidOffset));
         expect(meshes.GetAttribute(heat).Domain == AttributeDomain::Face && meshes.GetAttribute(heat).Type == AttributeType::Float);
         const auto values = meshes.AttributeView<float>(heat);
         for (const auto face : Mesh{meshes, f.Output(g.Mesh)}.faces()) expect(values[*face] == 2.5f); }, nullptr},
    // Set Position must read smoothed positions before submission.
    {"OffsetPositions", {primitive::Cube{}, {{KindOf<action::mesh::SmoothVertices>}, {"position"}, {"multiply", {Literal("in2", 2.f)}}, {"add", {Literal("in2", vec3{0.f, 0.f, 1.f})}}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}}, {{0, 1, 0}, {1, 5, 0}, {2, 3, 0, "in1"}, {3, 4, 0, "in1"}, {4, 5, 1}}, 5}, ExpectSmoothedOffsets, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 4u), "in2", vec3{0.f, 0.f, 2.f}); }, CalledInput{4u, vec3{}}},
    // Shrink/Fatten must read normals after shear with all three edits still pending.
    {"ShrunkOffsetPositions", {primitive::Cube{}, {{KindOf<graph::Shear>}, {"position"}, {"dotproduct", {Literal("in2", vec3{.05f, .05f, .05f})}}, {"add", {Literal("in2", .2f)}}, {KindOf<action::mesh::ShrinkFatten>}, {"position"}, {"multiply", {Literal("in2", 2.f)}}, {"add", {Literal("in2", vec3{0.f, 0.f, 1.f})}}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}}, {{0, 1, 0}, {1, 5, 0}, {2, 3, 0, "in1"}, {3, 4, 0, "in1"}, {4, 5, ParameterSocket<&action::mesh::ShrinkFatten::Distance>}, {5, 9, 0}, {6, 7, 0, "in1"}, {7, 8, 0, "in1"}, {8, 9, 1}}, 9}, nullptr, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 4u), "in2", .3f); }, CalledInput{4u, 0.f}},
    // Check Subdivide after two pending edits that shear positions and offset them along the resulting normals.
    {"NormalOffsetsSubdivide", {primitive::Cube{}, {{KindOf<graph::Shear>}, {"normal"}, {"multiply", {Literal("in2", .25f)}}, {KindOf<SetPosition>}, {KindOf<action::mesh::Subdivide>}}, {{0, 1, 0}, {1, 4, 0}, {2, 3, 0, "in1"}, {3, 4, 1}, {4, 5, 0}}, 5}, nullptr, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 3u), "in2", .5f); }, CalledInput{3u, vec3{}}},
    // On the source cube, live vertex ordinals equal handles.
    {"IndexOffsets", {primitive::Cube{}, {{"elementindex"}, {"convert", {OutputType(mx::Type::Float)}}, {"multiply", {Literal("in1", vec3{0.f, 0.f, .1f})}}, {KindOf<SetPosition>}}, {{1, 2, 0, "in"}, {2, 3, 0, "in2"}, {3, 4, 1}, {0, 4, 0}}, 4}, [](GraphFixture &f, const BuiltGraph &g) { expect(Near(f.Shaped(g.Mesh).Vertices, SourcePoints(f, g.Mesh, [](uint32_t v, vec3 p) { return p + vec3{0.f, 0.f, .1f * float(v)}; }))); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 3u), "in1", vec3{.1f, 0.f, 0.f}); }, CalledInput{2u, vec3{}}},
    {"SmoothFactors", {primitive::Cube{}, {{"position"}, {"extract", {Literal("index", 2)}}, {"multiply", {Literal("in2", .25f)}}, {"add", {Literal("in2", .5f)}}, {KindOf<action::mesh::SmoothVertices>}}, {{1, 2, 0, "in"}, {2, 3, 0, "in1"}, {3, 4, 0, "in1"}, {4, 5, ParameterSocket<&action::mesh::SmoothVertices::Factor>}, {0, 5, 0}}, 5}, ExpectSmoothFactors, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 4u), "in2", .25f); }, CalledInput{3u, 0.f}},
    // Repeated smoothing samples factors once, as a stored attribute would.
    {"RepeatedSmoothFactors", {primitive::Cube{}, {{"position"}, {"extract", {Literal("index", 2)}}, {"multiply", {Literal("in2", .25f)}}, {"add", {Literal("in2", .5f)}}, {KindOf<action::mesh::SmoothVertices>, {Set<&action::mesh::SmoothVertices::Repeat>(3u)}}}, {{1, 2, 0, "in"}, {2, 3, 0, "in1"}, {3, 4, 0, "in1"}, {4, 5, ParameterSocket<&action::mesh::SmoothVertices::Factor>}, {0, 5, 0}}, 5}, ExpectSmoothFactors, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 4u), "in2", .25f); }},
    // Use sphere vertices off the noise lattice to check the default position input.
    {"NoiseOffsets", {primitive::UVSphere{}, {{"noise3d", {OutputType(mx::Type::Vector3)}}, {KindOf<SetPosition>}}, {{1, 2, 1}, {0, 2, 0}}, 2}, [](GraphFixture &f, const BuiltGraph &g) { expect(f.Shaped(g.Mesh) != f.WithSource(g.Mesh, [&](uint32_t id) { return Describe(f.Store(), id); })); }, nullptr},
    {"RandomAmounts", {primitive::Cube{}, {{"position"}, {"magnitude"}, {"multiply", {Literal("in2", .1f)}}, {KindOf<action::mesh::Randomize>}}, {{1, 2, 0, "in"}, {2, 3, 0, "in1"}, {3, 4, ParameterSocket<&action::mesh::Randomize::Amount>}, {0, 4, 0}}, 4}, ExpectRandomAmounts, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 3u), "in2", .2f); }, CalledInput{2u, 0.f}},
    // Evaluate the selection directly on faces to exercise face masks.
    {"FaceIndexDeletes", {primitive::Cube{}, {{"elementindex"}, {KindOf<StoreNamedAttribute>, {Set<&StoreNamedAttribute::Domain>(AttributeDomain::Face), Named("index")}}, {"geompropvalue", {Text("geomprop", "index"), Literal("default", 0)}}, {"ifgreater", {Literal("value2", 2)}}, {KindOf<action::mesh::Delete>, {Set<&action::mesh::Delete::Mode>(DeleteMode::Faces)}}}, {{1, 2, 1}, {0, 2, 0}, {3, 4, 0, "value1"}, {4, 5, 1}, {2, 5, 0}}, 5}, nullptr, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 4u), "value2", 0); }, CalledInput{3u, false, AttributeDomain::Face}, 3u},
    // Require bitwise equality with explicit Store and readback.
    {"ConvertedOffsets", ConvertedOffsets, [](GraphFixture &f, const BuiltGraph &g) {
         const auto stored = Build(f, StoredOffsets);
         const auto shape = f.Shaped(g.Mesh);
         expect(shape != f.WithSource(g.Mesh, [&](uint32_t id) { return Describe(f.Store(), id); }));
         expect(SameBits(f.Shaped(stored.Mesh), shape)); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 2u), "in2", 3.f); }},
    {"NegativeCuts", {primitive::Plane{}, {{"add", {Literal("in1", -3), Literal("in2", 1)}}, {KindOf<action::mesh::Subdivide>}}, {{1, 2, Cuts}, {0, 2, 0}}, 2}, [](GraphFixture &f, const BuiltGraph &g) { ExpectCuts(f, g.Mesh, 1.f); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 1u), "in2", 5); }},
    {"WidthsBevelVertices", {primitive::Cube{}, {{"position"}, {"dotproduct", {Literal("in2", vec3{.05f, .05f, .05f})}}, {"add", {Literal("in2", .2f)}}, {KindOf<action::mesh::Bevel>, {Set<&action::mesh::Bevel::Vertices>(true)}}}, {{1, 2, 0, "in1"}, {2, 3, 0, "in1"}, {3, 4, ParameterSocket<&action::mesh::Bevel::Width>}, {0, 4, 0}}, 4}, [](GraphFixture &f, const BuiltGraph &g) { expect(f.Shaped(g.Mesh) == TopologyReference(f, g.Mesh, MeshTopologyOp::BevelVertices, [&](uint32_t clone) { return f.Store().AttributeRef(AddValues<float>(f.Store(), clone, "parameter", WidthAt)); })); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 3u), "in2", .3f); }},
    // Poke averages vertex widths on each face.
    {"CenterPokes", {primitive::Cube{}, {{"position"}, {"dotproduct", {Literal("in2", vec3{.05f, .05f, .05f})}}, {"add", {Literal("in2", .2f)}}, {KindOf<action::mesh::Poke>}}, {{1, 2, 0, "in1"}, {2, 3, 0, "in1"}, {3, 4, ParameterSocket<&action::mesh::Poke::Offset>}, {0, 4, 0}}, 4}, ExpectCenterPokes, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 3u), "in2", .3f); }},
    {"NormalPokes", {primitive::Cube{}, {{"normal"}, {"dotproduct", {Literal("in2", vec3{0.f, 0.f, .3f})}}, {KindOf<action::mesh::Poke>}}, {{1, 2, 0, "in1"}, {2, 3, ParameterSocket<&action::mesh::Poke::Offset>}, {0, 3, 0}}, 3}, [](GraphFixture &f, const BuiltGraph &g) { ExpectPokes(f, g.Mesh, [](const Mesh &m, he::FH face) { return .3f * test::Normal(m, face).z; }); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 2u), "in2", vec3{0.f, 0.f, .5f}); }},
    // Source face ordinals equal handles, and growth moves the offsets beside another face attribute.
    {"OrdinalPokes", {primitive::Plane{.Subdivisions = {10u, 10u}}, {{"elementindex"}, {"convert", {OutputType(mx::Type::Float)}}, {"multiply", {Literal("in1", .1f)}}, {KindOf<action::mesh::Poke>}}, {{1, 2, 0, "in"}, {2, 3, 0, "in2"}, {3, 4, ParameterSocket<&action::mesh::Poke::Offset>}, {0, 4, 0}}, 4, AddFaceHeat}, [](GraphFixture &f, const BuiltGraph &g) { ExpectPokes(f, g.Mesh, [](const Mesh &, he::FH face) { return .1f * float(*face); }); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 3u), "in1", .2f); }},
    {"ConstantTransform", {primitive::Cube{}, {{"constant", {Literal("value", ConstantDelta.P)}}, {"constant", {Literal("value", std::bit_cast<vec4>(ConstantDelta.R))}}, {KindOf<TransformElements>, {Set<&TransformElements::Delta, &Transform::S>(ConstantDelta.S)}}}, {{1, 3, ParameterSocket<&TransformElements::Delta, &Transform::P>}, {2, 3, ParameterSocket<&TransformElements::Delta, &Transform::R>}, {0, 3, 0}}, 3}, [](GraphFixture &f, const BuiltGraph &g) { expect(Near(f.Shaped(g.Mesh).Vertices, SourcePoints(f, g.Mesh, [](uint32_t, vec3 p) { return ConstantDelta.R * (ConstantDelta.S * p) + ConstantDelta.P; }))); }, [](GraphFixture &f, state::Entity mesh) { SetLiteral(f, f.Node(mesh, 1u), "value", vec3{-1.f, 0.f, 0.f}); }},
    {"ProbeDefault", {primitive::Cube{}, {{"geompropvalue", {Text("geomprop", "probe"), Literal("default", vec3{0.f, 0.f, 1.f})}}, {KindOf<SetPosition>}}, {{1, 2, 1}, {0, 2, 0}}, 2}, ExpectProbeDefault, nullptr},
    // Only the top face normal exceeds 0.7 and all vertex normals remain below it.
    {"ConsumerDomains", {primitive::Cube{}, {{"normal"}, {"extract", {Literal("index", 2)}}, {"ifgreater", {Literal("value2", .7f)}}, {KindOf<action::mesh::Delete>, {Set<&action::mesh::Delete::Mode>(DeleteMode::Faces), SelectsOn(Element::Face)}}}, {{1, 2, 0, "in"}, {2, 3, 0, "value1"}, {3, 4, 1}, {0, 4, 0}}, 4}, nullptr, [](GraphFixture &f, state::Entity mesh) { SelectsOn(Element::Vertex)(f, f.Node(mesh, 4u)); }, {}, 5u, 6u},
    {"CornerNormals", {primitive::Cube{}, {{KindOf<Shade>}, {"position"}, {"extract", {Literal("index", 2)}}, {"ifgreater", {Literal("value2", .5f)}}, {KindOf<MarkSharp>}, {"position"}, {"extract", {Literal("index", 0)}}, {"ifgreater", {Literal("value2", .5f)}}, {KindOf<MarkSharp>, {SelectsOn(Element::Face)}}, {"normal"}, {KindOf<StoreNamedAttribute>, {Named("shading"), Set<&StoreNamedAttribute::Domain>(AttributeDomain::Corner)}}}, {{0, 1, 0}, {1, 5, 0}, {2, 3, 0, "in"}, {3, 4, 0, "value1"}, {4, 5, 1}, {5, 9, 0}, {6, 7, 0, "in"}, {7, 8, 0, "value1"}, {8, 9, 1}, {9, 11, 0}, {10, 11, 1}}, 11}, ExpectCornerNormals, nullptr},
    {"PointColors", {ColoredPoints(), {{"geomcolor", {OutputType(mx::Type::Color4)}}, {KindOf<StoreNamedAttribute>, {Named("color")}}}, {{1, 2, 1}, {0, 2, 0}}, 2}, ExpectVertexColors, nullptr},
    {"NaturalEdges", {primitive::Cube{}, {{"planeside", {Literal("normal", vec3{1.f, 0.f, 1.f}), Literal("side", 0)}}, {KindOf<action::mesh::Bevel>}}, {{1, 2, 1}, {0, 2, 0}}, 2}, ExpectNaturalEdges, nullptr},
    // Changing the multiplier must preserve the previously captured positions.
    {"CaptureBeforeSetPosition", CapturedRest, ExpectCapturedRest, [](GraphFixture &f, state::Entity mesh) {
         SetLiteral(f, f.Node(mesh, 4u), "in2", 3.f);
         expect(HoldsSourcePositions(f, mesh, "rest")); }},
    {"ExtrudeTopSide", StoringOutputs(ExtrudedPlane, 1u, {AttributeDomain::Face, AttributeDomain::Face}), ExpectTopSide, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&graph::Extrude::OffsetScale>(f.Node(mesh, 1u), 1.f)); }},
    {"ExtrudeTopDeletes", {primitive::Plane{.Subdivisions = {2u, 2u}}, {{KindOf<graph::Extrude>, {Set<&graph::Extrude::OffsetScale>(.5f)}}, {KindOf<action::mesh::Delete>, {Set<&action::mesh::Delete::Mode>(DeleteMode::Faces)}}}, {{0, 1, 0}, {1, 2, 0}, {1, 2, 1, {}, FieldOutput(KindOf<graph::Extrude>)}}, 2}, [](GraphFixture &f, const BuiltGraph &g) { expect(HoldsNoOutputs(f, g.Mesh)); }, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&graph::Extrude::OffsetScale>(f.Node(mesh, 1u), 1.f)); }, {}, 12u},
    {"ExtrudeEdgesTopSide", StoringOutputs(PlaneUnder(KindOf<graph::Extrude>, {Set<&graph::Extrude::Mode>(action::mesh::ExtrudeMode::Edges), Set<&graph::Extrude::OffsetScale>(.5f)}), 1u, {AttributeDomain::Edge, AttributeDomain::Face}), Marks<12u, 12u>, nullptr},
    {"ExtrudeVerticesTopSide", StoringOutputs(PlaneUnder(KindOf<graph::Extrude>, {Set<&graph::Extrude::Mode>(action::mesh::ExtrudeMode::Vertices), Set<&graph::Extrude::OffsetScale>(.5f)}), 1u, {AttributeDomain::Vertex, AttributeDomain::Edge}), Marks<9u, 9u>, nullptr},
    {"InsetInnerRim", StoringOutputs(PlaneUnder(KindOf<action::mesh::Inset>, {}), 1u, {AttributeDomain::Face, AttributeDomain::Face}), Marks<4u, 8u>, nullptr},
    {"InsetIndividualInnerRim", StoringOutputs(PlaneUnder(KindOf<action::mesh::Inset>, {Set<&action::mesh::Inset::Individual>(true)}), 1u, {AttributeDomain::Face, AttributeDomain::Face}), Marks<4u, 16u>, nullptr},
    // Each cap contributes one polygon, eight triangles or eight open vertices, except for the cone tip.
    // Eight side faces connect the ends.
    {"CylinderParts", StoringOutputs(Generated({}), 1u, {AttributeDomain::Face, AttributeDomain::Face, AttributeDomain::Face}), Marks<1u, 1u, 8u>, [](GraphFixture &f, state::Entity mesh) {
         f.Do(UpdateOf<&primitive::Cylinder::Cap>(f.Node(mesh, 1u), primitive::FillType::Fan));
         ExpectMarked(f, mesh, {8u, 8u, 8u}); }},
    {"CylinderOpenEnds", StoringOutputs(Generated({Set<&primitive::Cylinder::Cap>(primitive::FillType::None)}), 1u, {AttributeDomain::Vertex, AttributeDomain::Vertex}), Marks<8u, 8u>, nullptr},
    {"ConeTopBottom", StoringOutputs(Generated({Set<&primitive::Cylinder::TopRadius>(std::optional{0.f})}), 1u, {AttributeDomain::Vertex, AttributeDomain::Face}), Marks<1u, 1u>, nullptr},
    // Count one face per corner and two per edge for the two-segment bevel, with three edge rows per strip.
    {"BevelOutputs", StoringOutputs({primitive::Cube{}, {{KindOf<action::mesh::Bevel>, {Set<&action::mesh::Bevel::Segments>(2u)}}}, {{0, 1, 0}}, 1}, 1u, {AttributeDomain::Face, AttributeDomain::Face, AttributeDomain::Edge, AttributeDomain::Edge}), Marks<8u, 24u, 24u, 12u>, [](GraphFixture &f, state::Entity mesh) {
         f.Do(UpdateOf<&action::mesh::Bevel::Segments>(f.Node(mesh, 1u), 1u));
         ExpectMarked(f, mesh, {8u, 12u, 24u, 12u}); }},
    {"BooleanOutputs", StoringOutputs({primitive::Cube{}, {{KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{2.f, .25f, .75f})}}, {KindOf<graph::Boolean>, {Set<&graph::Boolean::Operation>(BooleanOperation::Intersection)}}}, {{0, 2, 0}, {1, 2, 1}}, 2}, 2u, {AttributeDomain::Edge, AttributeDomain::Face}), ExpectBooleanOutputs, nullptr},
    {"PokeCenter", StoringOutputs(PlaneUnder(KindOf<action::mesh::Poke>, {}), 1u, {AttributeDomain::Vertex}), Marks<4u>, nullptr},
    {"SubdivideCut", StoringOutputs(PlaneUnder(KindOf<action::mesh::Subdivide>, {}), 1u, {AttributeDomain::Edge}), Marks<16u>, nullptr},
    {"BisectCut", StoringOutputs(PlaneUnder(KindOf<graph::Bisect>, {Set<&graph::Bisect::Point>(vec3{.5f, 0.f, 0.f})}), 1u, {AttributeDomain::Edge}), Marks<2u>, nullptr},
    // Looking along z, x = 0.5 crosses four x-directed edges and splits four faces.
    {"KnifeCut", StoringOutputs({primitive::Cube{}, {{KindOf<graph::Knife>, {Set<&graph::Knife::Start>(vec2{1.5f, -1.f}), Set<&graph::Knife::End>(vec2{1.5f, 3.f}), Set<&graph::Knife::Extent>(vec2{2.f, 2.f})}}}, {{0, 1, 0}}, 1}, 1u, {AttributeDomain::Edge}), Marks<4u>, nullptr},
    // The line x + z = 0 splits two faces along opposite corners.
    {"ConnectCut", StoringOutputs({primitive::Plane{.Subdivisions = {2u, 2u}}, {{"position"}, {"dotproduct", {Literal("in2", vec3{1.f, 0.f, 1.f})}}, {"absval"}, {"ifgreater", {Literal("value1", .01f)}}, {KindOf<action::mesh::ConnectVertices>}}, {{1, 2, 0, "in1"}, {2, 3, 0, "in"}, {3, 4, 0, "value2"}, {4, 5, 1}, {0, 5, 0}}, 5}, 5u, {AttributeDomain::Edge}), Marks<2u>, nullptr},
    {"FillFace", StoringOutputs({EdgeLoop, {{KindOf<action::mesh::Fill>}}, {{0, 1, 0}}, 1}, 1u, {AttributeDomain::Face}), Marks<1u>, nullptr},
    {"GridFillFaces", StoringOutputs({EdgeLoop, {{KindOf<action::mesh::GridFill>, {Set<&action::mesh::GridFill::Span>(2u)}}}, {{0, 1, 0}}, 1}, 1u, {AttributeDomain::Face}), Marks<4u>, nullptr},
    {"BridgeFaces", StoringOutputs({EdgeLoop, {{KindOf<TransformElements>, {Set<&TransformElements::Delta, &Transform::P>(vec3{0.f, 1.f, 0.f})}}, {KindOf<Join>}, {KindOf<action::mesh::BridgeEdgeLoops>}}, {{0, 1, 0}, {0, 2, 0}, {1, 2, 0}, {2, 3, 0}}, 3}, 3u, {AttributeDomain::Face}), Marks<8u>, nullptr},
    {"HullFaces", StoringOutputs({primitive::Cube{}, {{KindOf<action::mesh::ConvexHull>}}, {{0, 1, 0}}, 1}, 1u, {AttributeDomain::Face}), ExpectHull, nullptr},
    {"DuplicateCopies", StoringOutputs(PlaneUnder(KindOf<action::mesh::Duplicate>, {}), 1u, {AttributeDomain::Vertex}), Marks<9u>, nullptr},
    {"DuplicateFaceCopies", StoringOutputs(PlaneUnder(KindOf<action::mesh::Duplicate>, {SelectsOn(Element::Face)}), 1u, {AttributeDomain::Face}), Marks<4u>, nullptr},
    {"SolidifyShellRim", StoringOutputs(PlaneUnder(KindOf<action::mesh::Solidify>, {}), 1u, {AttributeDomain::Face, AttributeDomain::Face}), Marks<4u, 8u>, nullptr},
    {"VolumePoints", {primitive::Cube{}, {{KindOf<VolumeBox>, {Set<&VolumeBox::VoxelSize>(.25f)}}, {KindOf<VolumeToPoints>, {Set<&VolumeToPoints::Mode>(ScatterMode::Grid), Set<&VolumeToPoints::Spacing>(1.f), Set<&VolumeToPoints::Radius>(.3f)}}, {KindOf<PointsToVolume>, {Set<&PointsToVolume::VoxelSize>(.1f)}}, {KindOf<VolumeToMesh>, {Set<&VolumeToMesh::Threshold>(.5f)}}}, {{1, 2, 0}, {2, 3, 0}, {3, 4, 0}}, 4}, [](GraphFixture &f, const BuiltGraph &g) { expect(OutputVolume(f, g.Mesh) > 0.); }, [](GraphFixture &f, state::Entity mesh) { f.Do(UpdateOf<&VolumeToPoints::Radius>(f.Node(mesh, 2u), .7f)); }},
    // A level set draws the surface that Volume to Mesh makes, before and after a transform.
    {"LevelSetDraws", {primitive::Torus{}, {{KindOf<MeshToVolume>, {Set<&MeshToVolume::Type>(VolumeType::LevelSet), Set<&MeshToVolume::VoxelSize>(.1f)}}, {KindOf<TransformElements>, {Set<&TransformElements::Delta, &Transform::P>(vec3{0.f, 1.f, 0.f}), Set<&TransformElements::Delta, &Transform::S>(vec3{1.f, 2.f, 1.f})}}, {KindOf<VolumeToMesh>, {Set<&VolumeToMesh::Threshold>(0.f)}}}, {{0, 1, 0}, {1, 2, 0}, {2, 3, 0}}, 2}, ExpectDrawsSurface, [](GraphFixture &f, state::Entity mesh) {
         for (const auto size : {.15f, .2f, .3f}) f.Stage(UpdateOf<&MeshToVolume::VoxelSize>(f.Node(mesh, 1u), size));
         f.CommitGesture();
         f.Gesture(UpdateOf<&TransformElements::Delta, &Transform::P>(f.Node(mesh, 2u), vec3{1.f, 0.f, 0.f}));
         const auto drawn = f.Shaped(mesh);
         f.Do(action::nodes::FreezeGraph{mesh});
         expect(Near(f.Shaped(mesh).Vertices, drawn.Vertices, 1e-4f) && f.Store().Get(f.Output(mesh)).Grids.front().File.starts_with("asset:/")); }},
    // A volume with fog draws only the fog.
    {"VolumesJoin", {primitive::Cube{}, {{KindOf<MeshToVolume>, {Set<&MeshToVolume::Type>(VolumeType::LevelSet), Set<&MeshToVolume::VoxelSize>(.25f)}}, {KindOf<VolumeBox>, {Set<&VolumeBox::VoxelSize>(.25f)}}, {KindOf<TransformElements>}, {KindOf<Join>}}, {{0, 1, 0}, {1, 3, 0}, {2, 4, 0}, {3, 4, 0}}, 4}, [](GraphFixture &f, const BuiltGraph &g) { expect(f.Shaped(g.Mesh).Grids.size() == 2u && f.Shaped(g.Mesh).Vertices.empty()); }, [](GraphFixture &f, state::Entity mesh) {
         for (const auto x : {.5f, 1.f, 2.f}) f.Stage(UpdateOf<&TransformElements::Delta, &Transform::P>(f.Node(mesh, 3u), vec3{x, 0.f, 0.f}));
         f.CommitGesture();
         f.Do(Link{mesh, f.Node(mesh, 0u), 0u, f.Node(mesh, 4u), 0u});
         expect(f.Fault(f.Node(mesh, 4u)) == NodeFault::JoinedGrids);
         f.Do(SetDisplay{mesh, f.Node(mesh, 1u)}); }},
    // The second field reads the grid that the first one stores. A mesh samples the result at its vertices, and then at turned positions.
    {"VoxelFields", {SampledPlane, {Box, {"position"}, {"extract", {Literal("index", 0)}}, {KindOf<StoreNamedAttribute>, {Named("heat"), OnVoxels}}, {"geompropvalue", {Text("geomprop", "heat"), Literal("default", 0.f)}}, {"add", {Literal("in2", 2.f)}}, {KindOf<StoreNamedAttribute>, {Named("density"), OnVoxels}}, SampleHeat}, {{2, 3, 0, "in"}, {1, 4, 0}, {3, 4, 1}, {5, 6, 0, "in1"}, {4, 7, 0}, {6, 7, 1}, {0, 8, 0}, {7, 8, 1}}, 8}, [](GraphFixture &f, const BuiltGraph &g) {
         ExpectNoFaults(f, g);
         ExpectHeat(f, g.Mesh, [](vec3 p) { return p.x + 2.f; }); }, [](GraphFixture &f, state::Entity mesh) {
         const auto turned = f.Append(mesh, "rotate3d", {Literal("amount", 90.f), Literal("axis", vec3{0.f, 1.f, 0.f}), From("in", f.Node(mesh, 2u))});
         f.Do(Link{mesh, turned, f.Out(turned), f.Node(mesh, 8u), 2u});
         ExpectHeat(f, mesh, [](vec3 p) { return 2.f - p.z; });
         f.Do(SetDisplay{mesh, f.Node(mesh, 7u)}); }},
    // The captured positions stay with their voxels, which move.
    {"CapturedVoxels", {SampledPlane, {Box, {"position"}, {KindOf<Capture>, {Set<&Capture::Domain>(AttributeDomain::Voxel)}}, {KindOf<TransformElements>, {Set<&TransformElements::Delta, &Transform::S>(vec3{2.f, 1.f, 1.f})}}, {"extract", {Literal("index", 0)}}, {KindOf<StoreNamedAttribute>, {Named("density"), OnVoxels}}, SampleHeat}, {{1, 3, 0}, {2, 3, 1}, {3, 4, 0}, {3, 5, 0, "in", 3}, {4, 6, 0}, {5, 6, 1}, {0, 7, 0}, {6, 7, 1}}, 7}, [](GraphFixture &f, const BuiltGraph &g) { ExpectHeat(f, g.Mesh, [](vec3 p) { return .5f * p.x; }); }, [](GraphFixture &f, state::Entity mesh) {
         f.Gesture(UpdateOf<&TransformElements::Delta, &Transform::S>(f.Node(mesh, 4u), vec3{4.f, 1.f, 1.f}));
         ExpectHeat(f, mesh, [](vec3 p) { return .25f * p.x; });
         f.Do(SetDisplay{mesh, f.Node(mesh, 6u)}); }},
    // A box with a side of 2 grows by 0.1, which rounds its corners, and loses the part on one side of a plane, and then a smaller box.
    {"LevelSetEdits", {primitive::Cube{}, {{KindOf<MeshToVolume>, {Set<&MeshToVolume::Type>(VolumeType::LevelSet), Set<&MeshToVolume::VoxelSize>(.05f)}}, {KindOf<OffsetLevelSet>}, {KindOf<ClipVolume>, {Set<&ClipVolume::Min>(vec3{0.f, -2.f, -2.f}), Set<&ClipVolume::Max>(vec3{2.f})}}, {KindOf<primitive::Cube>, {Set<&primitive::Cube::HalfExtents>(vec3{.5f})}}, {KindOf<MeshToVolume>, {Set<&MeshToVolume::Type>(VolumeType::LevelSet), Set<&MeshToVolume::VoxelSize>(.05f)}}, {KindOf<CombineVolumes>, {Set<&CombineVolumes::Operation>(VolumeCombine::Difference)}}, {KindOf<ResampleVolume>, {Set<&ResampleVolume::VoxelSize>(.06f)}}}, {{0, 1, 0}, {1, 2, 0}, {2, 3, 0}, {4, 5, 0}, {3, 6, 0}, {5, 6, 1}, {6, 7, 0}}, 7}, [](GraphFixture &f, const BuiltGraph &g) { expect(std::abs(OutputVolume(f, g.Mesh) - 4.796) < .08) << OutputVolume(f, g.Mesh); }, [](GraphFixture &f, state::Entity mesh) {
         for (const auto distance : {.05f, -.2f}) f.Stage(UpdateOf<&OffsetLevelSet::Distance>(f.Node(mesh, 2u), distance));
         f.CommitGesture();
         f.Do(UpdateOf<&CombineVolumes::Operation>(f.Node(mesh, 6u), VolumeCombine::Intersection));
         expect(std::abs(OutputVolume(f, mesh) - .5) < .03) << OutputVolume(f, mesh);
         f.Do(UpdateOf<&OffsetLevelSet::Distance>(f.Node(mesh, 2u), -5.f));
         expect(f.Shaped(mesh).Vertices.empty()); }},
    // The density equals x, and moves by a quarter along its gradient.
    {"FogEdits", {SampledPlane, {{"position"}, {"extract", {Literal("index", 0)}}, Box, {KindOf<DifferentiateVolume>}, {KindOf<AdvectVolume>, {Named("density"), Named("gradient", 1u), Set<&AdvectVolume::Time>(.25f)}}, {KindOf<SmoothVolume>, {Named("density"), Set<&SmoothVolume::Radius>(.5f)}}, {KindOf<ActivateVoxels>}, {KindOf<DeactivateVoxels>, {Set<&DeactivateVoxels::Tolerance>(.01f)}}, {KindOf<ClipVolume>}, SampleHeat}, {{1, 2, 0, "in"}, {2, 3, ParameterSocket<&VolumeBox::Density>}, {3, 4, 0}, {4, 5, 0}, {5, 6, 0}, {6, 7, 0}, {7, 8, 0}, {8, 9, 0}, {0, 10, 0}, {9, 10, 1}}, 10}, [](GraphFixture &f, const BuiltGraph &g) {
         ExpectNoFaults(f, g);
         ExpectHeat(f, g.Mesh, [](vec3 p) { return p.x - .25f; }); }, [](GraphFixture &f, state::Entity mesh) {
         f.Do(UpdateOf<&DifferentiateVolume::Operation>(f.Node(mesh, 4u), VolumeDerivative::Laplacian));
         expect(f.Fault(f.Node(mesh, 5u)) == NodeFault::NeedsVectors);
         f.Do(SetDisplay{mesh, f.Node(mesh, 4u)}); }},
    {"VolumeFaults", {primitive::Cube{}, {{KindOf<MeshToVolume>, {Set<&MeshToVolume::VoxelSize>(.25f)}}, {KindOf<action::mesh::Subdivide>}, {KindOf<VolumeToMesh>, {Named("none")}}}, {{0, 1, 0}, {1, 2, 0}, {2, 3, 0}}, 3}, [](GraphFixture &f, const BuiltGraph &g) { expect(f.Fault(g.Nodes[2]) == NodeFault::NeedsMesh && f.Fault(g.Nodes[3]) == NodeFault::NeedsVolume); }, [](GraphFixture &f, state::Entity mesh) {
         f.Do(SetTextParameter{f.Node(mesh, 3u), 0u, std::string{"density"}});
         expect(OutputVolume(f, mesh) > 0.); }},
}};
const auto BoxTextured = SampleModels / "BoxTextured/glTF/BoxTextured.gltf";
// Join appends both primitive tables before assigning a new primitive to the generated cube.
GraphCase JoinedMaterials(GraphFixture &f) {
    auto &r = f.R;
    f.Do(action::io::LoadGltf{BoxTextured});
    const auto mesh = SortedEntities(r.view<const GeometryGraph>()).front();
    const auto source = f.Node(mesh, 0u);
    const auto subdivide = f.Append(mesh, KindOf<action::mesh::Subdivide>, {From(0u, source)});
    const auto cube = f.Append(mesh, KindOf<primitive::Cube>);
    const auto join = f.Append(mesh, KindOf<Join>, {From(0u, source), From(0u, subdivide), From(0u, cube)});
    f.Do(SetDisplay{mesh, join});
    const auto joined = [](GraphFixture &f, state::Entity mesh) {
        const auto &record = f.Store().Get(f.Output(mesh));
        const auto &a = f.Store().Arenas();
        std::map<uint32_t, uint32_t> faces;
        for (const auto face : Mesh{f.Store(), f.Output(mesh)}.faces()) ++faces[f.Store().FacePrimitives(f.Output(mesh)).GetOr(*face)];
        return std::pair{faces, a.PrimitiveMaterials.Get(record.PrimitiveMaterials) | std::ranges::to<std::vector>()};
    };
    return {
        mesh,
        [mesh, joined](GraphFixture &f) {
            const auto material = f.WithSource(mesh, [&](uint32_t id) { return f.Store().Arenas().PrimitiveMaterials.Get(f.Store().Get(id).PrimitiveMaterials)[0]; });
            expect(material != 0u);
            expect(joined(f, mesh) == std::pair{std::map<uint32_t, uint32_t>{{0u, 12u}, {1u, 48u}, {2u, 6u}}, std::vector{material, material, 0u}});
        },
        [joined](GraphFixture &f, state::Entity mesh) {
            f.Do(UpdateOf<&action::mesh::Subdivide::Cuts>(f.Node(mesh, 1u), 2u));
            expect(joined(f, mesh).first == std::map<uint32_t, uint32_t>{{0u, 12u}, {1u, 108u}, {2u, 6u}});
        },
    };
}
// Expose the cap from the internal Fill node through the subgraph's Fill port.
GraphCase BisectFillCap(GraphFixture &f) {
    const auto mesh = f.AddMesh(primitive::Cube{});
    const auto source = f.Node(mesh, 0u);
    f.Do(AddNode{mesh, action::nodes::BuiltinSubgraphNode{graph::BuiltinSubgraphId::BisectFill}});
    const auto bisect = graph::ActiveNodeOf(f.R, mesh);
    const auto ports = PortIds(f.R, bisect);
    expect(fatal(ports.size() == 7u));
    const auto store = f.Append(mesh, KindOf<StoreNamedAttribute>, {Named("a"), Set<&StoreNamedAttribute::Domain>(AttributeDomain::Face)});
    f.Do(Link{mesh, source, f.Out(source), bisect, ports[0]});
    f.Do(Link{mesh, bisect, ports[5], store, 0u});
    f.Do(Link{mesh, bisect, ports[6], store, 1u});
    f.Do(SetDisplay{mesh, store});
    return {
        mesh,
        [mesh](GraphFixture &f) { ExpectMarked(f, mesh, {1u}); },
        [point = ports[1]](GraphFixture &f, state::Entity mesh) {
            f.Do(action::nodes::SetPortValue{f.Node(mesh, 1u), point, {std::bit_cast<uint32_t>(.5f), 0u, 0u, 0u}});
            ExpectMarked(f, mesh, {1u});
        },
    };
}

constexpr std::array<GraphRow, 15> BuiltGraphs{{
    {"CapInset", CapInset},
    {"BisectFillCap", BisectFillCap},
    {"StoreSelectionDelete", StoreSelectionDelete},
    {"HeatSubdivide", HeatSubdivide},
    {"CrossSectionOfCone", CrossSectionOfCone},
    {"SplitBySolid", SplitBySolid},
    {"HullOfObjects", HullOfObjects},
    {"ObjectInfo", ObjectInfo},
    {"InstancesOfVolume", InstancesOfVolume},
    {"InstancesBorrowedPublish", Instances<true, false>},
    {"InstancesGeneratedRealize", Instances<false, true>},
    {"InstancesOfSubgraph", InstancesOfSubgraph},
    {"NodeEditing", NodeEditing},
    {"UnsubdivideSelection", UnsubdivideSelection},
    {"JoinedMaterials", JoinedMaterials},
}};

// Store the op result on the consumer's input domain and read it back with geompropvalue.
GraphDescription Stored(GraphDescription graph, const CalledInput &called) {
    const auto [from, to, socket, input, output] = graph.Links[called.Link];
    const auto store = uint32_t(graph.Nodes.size() + 1u), read = store + 1u;
    graph.Nodes.push_back({KindOf<StoreNamedAttribute>, {Named("called"), Set<&StoreNamedAttribute::Domain>(called.Domain)}});
    graph.Nodes.push_back({"geompropvalue", {Text("geomprop", "called"), Literal("default", called.Default)}});
    auto &geometry = *std::ranges::find_if(graph.Links, [&](const auto &link) { return link.To == to && link.Socket == 0u && link.Input.empty(); });
    const auto source = std::exchange(geometry.From, store);
    graph.Links[called.Link] = {from, store, 1u};
    graph.Links.push_back({source, store, 0u});
    graph.Links.push_back({read, to, socket, input});
    return graph;
}
// Reevaluate all nodes after Source together to group consecutive position edits.
void Recook(GraphFixture &f, const GraphDescription &graph, const BuiltGraph &built) {
    const auto first = built.Nodes[std::ranges::find_if(graph.Links, [](const auto &link) { return link.From == 0u && link.Socket == 0u && link.Input.empty(); })->To];
    f.Do(action::nodes::SetBypass{first, true});
    f.Do(action::nodes::SetBypass{first, false});
}
// Compare per-element calls with explicit storage bit for bit and check for released temporary attribute slots.
void CalledEqualsStored(GraphFixture &f, const GraphData &row) {
    const auto called = Build(f, row.Description);
    Recook(f, row.Description, called);
    const bool fields = std::ranges::any_of(row.Description.Nodes, [](const auto &node) { return std::holds_alternative<std::string_view>(node.Kind) && DefinitionOf(std::get<std::string_view>(node.Kind))->Stored; });
    uint32_t released = 0u;
    f.Store().ForEachNamedAttribute(InvalidOffset, [&](uint32_t, const auto &) { ++released; });
    // Each part of a join releases its flat shading.
    const auto parts = std::ranges::count_if(row.Description.Links, [&](const auto &link) { return link.To && row.Description.Nodes[link.To - 1u].Kind == decltype(GraphDescription::Node::Kind){uint16_t(KindOf<Join>)}; });
    expect(fields || released == parts);
    const auto shape = f.Shaped(called.Mesh);
    const auto description = Stored(row.Description, *row.Called);
    const auto stored = Build(f, description);
    Recook(f, description, stored);
    expect(SameBits(f.Shaped(stored.Mesh), shape));
}

// Connect the second mesh's Source to the same ports and display the corresponding output.
state::Entity AddSubgraphNodeOf(GraphFixture &f, state::Entity use, state::Entity other, std::optional<uint16_t> port) {
    auto &r = f.R;
    const auto source = f.Node(GraphOf(r, use), 0u), other_source = f.Node(other, 0u);
    f.Do(AddNode{other, action::nodes::UserSubgraphNode{UserSubgraph(r.get<const SubgraphNode>(use).SubgraphId)}});
    const auto node = ActiveNodeOf(r, other);
    for (const auto &own : r.get<const SubgraphNode>(use).Ports) {
        if (own.Source.FromNode == source) f.Do(Link{other, other_source, f.Out(other_source), node, own.PortId});
    }
    f.Do(SetDisplay{other, node, port});
    return node;
}
// Compare shared subgraphs with inline nodes on two meshes and with two chained occurrences after dragging a literal.
void SharedSubgraph(GraphFixture &f, const GraphData &row) {
    auto &r = f.R;
    const auto float_literal = [&](state::Entity node) -> std::optional<uint16_t> {
        const auto *op = r.try_get<const graph::Op>(node);
        if (!op) return {};
        const auto literal = std::ranges::find(op->Literals, mx::Type::Float, &std::pair<const std::string, mx::Type>::second);
        return literal == op->Literals.end() ? std::nullopt : std::optional{f.OpSocket(node, literal->first)};
    };
    const auto raise = [&](state::Entity node, uint16_t input) {
        const auto value = std::bit_cast<float>(ParameterDefault(r, node, input)->Words[0]);
        for (const auto change : {-.25f, -1.f, .25f}) f.Stage(OpInputOf(node, SocketOf(r, node, input).Name, action::nodes::OpLiteral{mx::Type::Float, {std::bit_cast<uint32_t>(value + change)}}));
        f.CommitGesture();
    };
    const auto displayed_index = row.Description.Display;
    // Connect each copy to the first result wherever the original reads Source.
    const auto chain = Build(f, row.Description);
    const auto original = *f.P->History.Present;
    const auto inline_once = f.Shaped(chain.Mesh);
    const auto displayed = chain.Nodes[displayed_index];
    const SocketLink result{displayed, *ResultSocket(r, displayed)};
    const bool chains = SocketOf(r, result.FromNode, result.FromSocket).Types == TypeBit(DataType::Geometry);
    Shape inline_twice, inline_raised;
    std::optional<size_t> literal;
    if (chains) {
        const std::vector originals(chain.Nodes.begin() + 1, chain.Nodes.end());
        f.Do(DuplicateNodes{chain.Mesh, originals});
        const auto nodes = NodesOf(r, chain.Mesh);
        const auto copy_of = [&](size_t i) { return nodes[nodes.size() - originals.size() + i]; };
        for (size_t i = 0; i < originals.size(); ++i) {
            const auto links = r.get<const NodeInputs>(originals[i]).Links;
            for (uint16_t slot = 0; slot < links.size(); ++slot) {
                if (links[slot].FromNode == chain.Nodes[0]) f.Do(Link{chain.Mesh, result.FromNode, result.FromSocket, copy_of(i), SlotSocketOf(r, originals[i], slot)});
            }
        }
        f.Do(SetDisplay{chain.Mesh, copy_of(displayed_index - 1u)});
        inline_twice = f.Shaped(chain.Mesh);
        for (size_t i = 0; i < originals.size() && !literal; ++i) {
            if (const auto input = float_literal(originals[i])) {
                literal = i;
                raise(originals[i], *input);
                raise(copy_of(i), *input);
                inline_raised = f.Shaped(chain.Mesh);
            }
        }
        f.Navigate(original);
    }
    const auto mesh = chain.Mesh;
    f.Do(action::nodes::Collapse{mesh, {chain.Nodes.begin() + 1, chain.Nodes.end()}});
    expect(SameBits(f.Shaped(mesh), inline_once));
    if (!chains) return;
    const auto first = ActiveNodeOf(r, mesh);
    const auto subgraph = UserSubgraph(r.get<const SubgraphNode>(first).SubgraphId);
    const auto shows = [&](const SubgraphPort &port) { return port.Direction == SocketDirection::Out && port.Source() == result; };
    if (std::ranges::none_of(r.get<const SubgraphInterface>(subgraph).Ports, shows)) f.Do(action::nodes::ExposeSocket{subgraph, result.FromNode, result.FromSocket, {}});
    const auto port = std::ranges::find_if(r.get<const SubgraphInterface>(subgraph).Ports, shows)->Id;
    const auto other = Build(f, {row.Description.Shape, {}, {}, 0u, row.Description.Prepare});
    AddSubgraphNodeOf(f, first, other.Mesh, port);
    expect(SameBits(f.Shaped(other.Mesh), inline_once));
    f.Do(AddNode{mesh, action::nodes::UserSubgraphNode{subgraph}});
    const auto second = ActiveNodeOf(r, mesh);
    for (const auto &own : r.get<const SubgraphNode>(first).Ports) {
        if (own.Source.FromNode == chain.Nodes[0]) f.Do(Link{mesh, first, port, second, own.PortId});
    }
    f.Do(SetDisplay{mesh, second, port});
    expect(SameBits(f.Shaped(mesh), inline_twice));
    if (literal) {
        const auto node = NodesOf(r, subgraph)[*literal];
        raise(node, *float_literal(node));
        expect(SameBits(f.Shaped(mesh), inline_raised));
    }
}

// Exercise direct evaluation, sharing across meshes and Object Info dependencies inside or outside subgraphs.
enum class TimedForm : uint8_t { Inline,
                                 Shared,
                                 Operand,
                                 DefinedOperand };
struct TimedGraph {
    std::string_view Name;
    GraphDescription Description;
    TimedForm Form{TimedForm::Inline};
};
const GraphDescription TimeMoves{primitive::Cube{}, {{"position"}, {"time"}, {"multiply", {Literal("in1", vec3{0.f, .5f, 1.f})}}, {"add"}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}}, {{1, 4, 0, "in1"}, {2, 3, 0, "in2"}, {3, 4, 0, "in2"}, {4, 5, 1}, {0, 5, 0}}, 5};
// Average time-displaced positions per face and then average incident face means per vertex.
const GraphDescription TimeConverts{primitive::Cube{}, {{"position"}, {"time"}, {"multiply", {Literal("in1", vec3{0.f, .5f, 1.f})}}, {"add"}, {"convertdomain", {Converts("vertex", "face", "mean")}}, {"convertdomain", {Converts("face", "vertex", "mean")}}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}}, {{1, 4, 0, "in1"}, {2, 3, 0, "in2"}, {3, 4, 0, "in2"}, {4, 5, 0, "in"}, {5, 6, 0, "in"}, {6, 7, 1}, {0, 7, 0}}, 7};
const std::array<TimedGraph, 13> TimedGraphs{{
    {"TimeSetsPositions", TimeMoves},
    // A single-input Join preserves Set Position's render record repairs.
    {"TimeSetsPositionsJoined", {primitive::Cube{}, {{"position"}, {"time"}, {"multiply", {Literal("in1", vec3{0.f, .5f, 1.f})}}, {"add"}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}, {KindOf<Join>}}, {{1, 4, 0, "in1"}, {2, 3, 0, "in2"}, {3, 4, 0, "in2"}, {4, 5, 1}, {0, 5, 0}, {5, 6, 0}}, 6}},
    {"FrameSelects", {primitive::Plane{.Subdivisions = {4u, 4u}}, {{"position"}, {"extract", {Literal("index", 0)}}, {"frame"}, {"multiply", {Literal("in2", .25f)}}, {"subtract", {Literal("in2", 1.f)}}, {"ifgreater"}, {KindOf<action::mesh::Delete>}}, {{1, 2, 0, "in"}, {2, 6, 0, "value1"}, {3, 4, 0, "in1"}, {4, 5, 0, "in1"}, {5, 6, 0, "value2"}, {6, 7, 1}, {0, 7, 0}}, 7}},
    {"TimePokesFaces", {primitive::Cube{}, {{"normal"}, {"extract", {Literal("index", 0)}}, {"time"}, {"multiply"}, {KindOf<action::mesh::Poke>}}, {{1, 2, 0, "in"}, {2, 4, 0, "in1"}, {3, 4, 0, "in2"}, {4, 5, ParameterSocket<&action::mesh::Poke::Offset>}, {0, 5, 0}}, 5}},
    {"TimeMidChain", {primitive::UVSphere{.Slices = 16, .Stacks = 8}, {{KindOf<action::mesh::SmoothVertices>}, {KindOf<action::mesh::Subdivide>}, {KindOf<ToSphere>, {Set<&ToSphere::Factor>(.5f)}}, {"position"}, {"time"}, {"multiply", {Literal("in1", vec3{0.f, 0.f, .5f})}}, {"add"}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}, {KindOf<action::mesh::Subdivide>}, {KindOf<Shade>, {Set<&Shade::Mode>(ShadeMode::Flat)}}}, {{0, 1, 0}, {1, 2, 0}, {2, 3, 0}, {3, 8, 0}, {4, 7, 0, "in1"}, {5, 6, 0, "in2"}, {6, 7, 0, "in2"}, {7, 8, 1}, {8, 9, 0}, {9, 10, 0}}, 10}},
    {"TimeSharedSubgraph", TimeMoves, TimedForm::Shared},
    {"TimeOperand", TimeMoves, TimedForm::Operand},
    {"TimeDefinedOperand", TimeMoves, TimedForm::DefinedOperand},
    {"TimeConvertsDomains", TimeConverts},
    {"TimeConvertsDomainsShared", TimeConverts, TimedForm::Shared},
    {"TimeMovesLevelSet", {primitive::Cube{}, {{"position"}, {"time"}, {"multiply", {Literal("in1", vec3{0.f, .5f, 1.f})}}, {"add"}, {KindOf<SetPosition>, {Set<&SetPosition::Offset>(false)}}, {KindOf<MeshToVolume>, {Set<&MeshToVolume::Type>(VolumeType::LevelSet), Set<&MeshToVolume::VoxelSize>(.2f)}}}, {{1, 4, 0, "in1"}, {2, 3, 0, "in2"}, {3, 4, 0, "in2"}, {4, 5, 1}, {0, 5, 0}, {5, 6, 0}}, 6}},
    {"TimeEmptiesBox", {primitive::Cube{}, {{"position"}, {"extract", {Literal("index", 0)}}, {"time"}, {"subtract", {Literal("in1", 1.5f)}}, {"multiply"}, {KindOf<VolumeBox>, {Set<&VolumeBox::VoxelSize>(.25f)}}, {KindOf<VolumeToMesh>, {Set<&VolumeToMesh::Threshold>(.6f)}}}, {{1, 2, 0, "in"}, {3, 4, 0, "in2"}, {2, 5, 0, "in1"}, {4, 5, 0, "in2"}, {5, 6, ParameterSocket<&VolumeBox::Density>}, {6, 7, 0}}, 7}},
    {"Untimed", DoubledPositions},
}};
// Return affected meshes and built nodes starting with the first mesh's Source.
std::pair<std::vector<state::Entity>, std::vector<state::Entity>> BuildTimed(GraphFixture &f, const GraphDescription &graph, TimedForm form) {
    auto &r = f.R;
    const auto built = Build(f, graph);
    if (form == TimedForm::Operand || form == TimedForm::DefinedOperand) {
        const auto object = f.Object(built.Mesh);
        const auto reader = Build(f, {primitive::Cube{}, {{KindOf<graph::ObjectInfo>, {Set<&graph::ObjectInfo::Object>(object)}}, {KindOf<Join>}}, {{0, 2, 0}, {1, 2, 0}}, 2});
        if (form == TimedForm::DefinedOperand) f.Do(action::nodes::Collapse{reader.Mesh, {reader.Nodes[1], reader.Nodes[2]}});
        return {{built.Mesh, reader.Mesh}, built.Nodes};
    }
    if (form == TimedForm::Inline) return {{built.Mesh}, built.Nodes};
    f.Do(action::nodes::Collapse{built.Mesh, {built.Nodes.begin() + 1, built.Nodes.end()}});
    const auto other = Build(f, {graph.Shape, {}, {}, 0u}).Mesh;
    AddSubgraphNodeOf(f, ActiveNodeOf(r, built.Mesh), other, r.get<const GeometryGraph>(built.Mesh).DisplayPort);
    return {{built.Mesh, other}, built.Nodes};
}

// Compare time and frame inputs with constants at each visited frame.
// Only playback start and stop add history nodes.
void Timed(GraphFixture &f, const TimedGraph &row) {
    using action::timeline::OffsetFrame, action::timeline::SetFrame, action::timeline::TogglePlay;
    auto &r = f.R;
    constexpr std::array Frames{1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    auto constant = row.Description;
    std::vector<std::pair<uint32_t, bool>> replaced; // Built node index, and whether it reads the time
    for (uint32_t i = 0; i < constant.Nodes.size(); ++i) {
        const auto *op = std::get_if<std::string_view>(&constant.Nodes[i].Kind);
        if (!op || (*op != "frame" && *op != "time")) continue;
        replaced.emplace_back(i + 1u, *op == "time");
        constant.Nodes[i] = {"constant", {Literal("value", 0.f)}};
    }
    std::map<int, std::vector<Shape>> expected;
    {
        const auto [meshes, nodes] = BuildTimed(f, constant, row.Form);
        for (const auto frame : Frames) {
            for (const auto [node, time] : replaced) SetLiteral(f, nodes[node], "value", time ? float(animation::FrameSeconds(r, frame)) : float(frame));
            for (const auto mesh : meshes) expected[frame].push_back(f.Shaped(mesh));
        }
    }
    const auto [meshes, nodes] = BuildTimed(f, row.Description, row.Form);
    const auto frame_now = [&] { return r.get<const TimelinePlayback>(state::Document).CurrentFrame; };
    const auto expect_outputs = [&] {
        const auto &outputs = expected.at(frame_now());
        for (size_t i = 0; i < meshes.size(); ++i) expect(SameBits(f.Shaped(meshes[i]), outputs[i]));
    };
    expect_outputs();
    f.Do(SetFrame{4});
    expect_outputs();
    f.Do(OffsetFrame{1});
    expect_outputs();
    f.Do(OffsetFrame{-2});
    expect_outputs();
    f.Undo();
    expect(frame_now() == 5);
    expect_outputs();
    f.Redo();
    expect(frame_now() == 3);
    expect_outputs();
    // Return the history nodes added by playback.
    // After three frames, unchanged pages must keep history and trie memory within the first three frames' maxima.
    auto &frame_state = r.Resources.get<FrameState>();
    const auto play = [&](uint32_t ticks) {
        const auto before = f.P->History.Nodes.size();
        f.Do(TogglePlay{frame_now()});
        frame_state.FixedFrameStep = true;
        std::pair<uint64_t, uint64_t> held{};
        for (uint32_t tick = 0; tick < ticks; ++tick) {
            f.P->Frame();
            expect_outputs();
            const std::pair sizes{f.P->History.Stats().OwnedBytes, store::SharedNodeBytes()};
            if (tick > 2u) expect(sizes.first <= held.first && sizes.second <= held.second);
            else held = {std::max(held.first, sizes.first), std::max(held.second, sizes.second)};
        }
        frame_state.FixedFrameStep = false;
        f.Do(TogglePlay{frame_now()});
        expect_outputs();
        return f.P->History.Nodes.size() - before;
    };
    play(4u);
    expect(frame_now() == 7);
    expect(play(1u) == 2u);
    expect(play(4u) == 2u);
    expect(frame_now() == 12);
    // Switching the displayed node across a frame change must invalidate the previous frame's output.
    if (row.Form == TimedForm::Inline) {
        const auto display = nodes[row.Description.Display];
        f.Do(action::nodes::SetBypass{display, true});
        f.Do(action::nodes::SetBypass{display, false});
        f.Do(SetDisplay{meshes[0], nodes[0]});
        f.Do(OffsetFrame{1});
        f.Do(SetDisplay{meshes[0], display});
        expect_outputs();
    }
}

// Export voxels that change with time, with one file per frame.
void ExportVolumes(GraphFixture &f) {
    static const TestDir files{"mesheditor-export-volumes"};
    const auto empty = *f.P->History.Present;
    f.Do(action::timeline::SetEndFrame{3});
    Build(f, {primitive::Cube{}, {{"position"}, {"magnitude"}, {"frame"}, {"multiply"}, {KindOf<VolumeBox>, {Set<&VolumeBox::VoxelSize>(.3f)}}, {KindOf<DifferentiateVolume>}}, {{1, 2, 0, "in"}, {2, 4, 0, "in1"}, {3, 4, 0, "in2"}, {4, 5, ParameterSocket<&VolumeBox::Density>}, {5, 6, 0}}, 6});
    const auto voxels = [&] {
        std::vector<std::vector<std::byte>> frames;
        for (const auto frame : {3., 1., 2.}) {
            f.Do(action::timeline::SetFrame{frame});
            for (const auto [_, evaluated] : f.R.view<const EvaluatedMesh>().each())
                if (const auto &grids = f.Store().Get(evaluated.StoreId).Grids; !grids.empty()) frames.push_back(WriteGrids(f.R.Resources.get<const VolumeStore>(), grids).value());
        }
        for (auto &file : frames) file.erase(file.begin(), file.begin() + 57); // The identifier depends on the order of the bricks
        return frames;
    };
    const auto cooked = voxels();
    f.Do(action::io::SaveUsd{.Path = files.Path / "volumes.usda"});
    f.Navigate(empty);
    f.Do(action::io::Load{files.Path / "volumes.usda"});
    const bool same = voxels() == cooked;
    expect(same && cooked.size() == 3u && cooked[0] != cooked[1]);
}

// Compare incremental baking with direct jumps and reuse baked frames on rewind.
// Fit the hull to each frame's geometry and compare excluded collisions with free fall.
// Undoing removal, clearing exclusions or restoring the original start frame must reproduce the landing.
void TimeCollider(GraphFixture &f, const GraphDescription &graph) {
    using action::timeline::SetFrame, action::timeline::TogglePlay;
    auto &r = f.R;
    const auto mesh = Build(f, graph).Mesh;
    f.Do(action::physics::SetMotionType{action::physics::SetMotionType::Type::Static, f.Object(mesh)});
    expect(std::holds_alternative<physics::ConvexHull>(r.get<const ColliderShape>(f.Object(mesh)).Shape));
    const auto body = f.AddCube();
    f.Do(UpdateOf<&Transform::P>(body, vec3{0.f, 3.5f, 0.f}));
    f.Do(action::physics::SetMotionType{action::physics::SetMotionType::Type::Dynamic});
    const auto timed = !r.view<const TimeReads>().empty();
    const auto poses = [&] { return r.get<const BodyPoseCache>(body).Frames; };
    const auto same = [](const std::vector<CachedPose> &a, const std::vector<CachedPose> &b) {
        return std::ranges::equal(a, b, [](const CachedPose &p, const CachedPose &q) { return p.P == q.P && p.R == q.R; });
    };
    constexpr int Last{24};
    f.Do(SetFrame{Last});
    expect(physics::BakedThrough(r) == uint32_t(Last));
    const auto jumped = poses();
    if (timed) expect(jumped.back().P.y > std::ranges::min(jumped | std::views::transform([](const CachedPose &p) { return p.P.y; })));
    f.Do(SetFrame{1});
    physics::InvalidateCache(r);
    f.Do(TogglePlay{1});
    auto &frame_state = r.Resources.get<FrameState>();
    frame_state.FixedFrameStep = true;
    for (int frame = 2; frame <= Last; ++frame) {
        const auto before = poses();
        f.P->Frame();
        expect(physics::BakedThrough(r) == uint32_t(frame));
        auto after = poses();
        after.resize(before.size());
        expect(same(after, before));
    }
    frame_state.FixedFrameStep = false;
    f.Do(TogglePlay{Last});
    expect(same(poses(), jumped));
    f.Do(SetFrame{5});
    expect(physics::BakedThrough(r) == uint32_t(Last));

    const graph::SceneReference excluded{body, graph::ReferenceKind::ExcludedNode, 0};
    f.Do(action::nodes::AssignReference{excluded, f.Object(mesh)});
    expect(r.get<const CollisionExclusions>(body).Nodes == std::vector{f.Object(mesh)});
    f.Do(SetFrame{Last});
    const auto through = poses();
    expect(!same(through, jumped));
    f.Do(action::physics::SetMotionType{action::physics::SetMotionType::Type::None, f.Object(mesh)});
    expect(same(poses(), through));
    f.Undo();
    expect(r.all_of<ColliderShape>(f.Object(mesh)));
    f.Do(action::nodes::AssignReference{excluded, state::Null});
    expect(!r.all_of<CollisionExclusions>(body));
    expect(same(poses(), jumped));
    f.Do(action::timeline::SetStartFrame{5});
    f.Do(action::physics::SetMotionType{action::physics::SetMotionType::Type::None, f.Object(mesh)});
    f.Undo();
    f.Do(action::timeline::SetStartFrame{1});
    expect(same(poses(), jumped));
}
// Full sampling evaluates the mesh at each sample's time, then restores the document.
void MotionBlurKeepsPendingWork(GraphFixture &f) {
    auto &r = f.R;
    const auto cube = f.AddCube();
    f.Do(action::audio::EnsureModalSettings{cube});
    const auto viewport = FirstViewport(r);
    Build(f, TimeMoves);
    f.Do(action::timeline::SetFrame{4});
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::MaterialPreview});
    f.Do(action::UpdateOf<&ViewportDisplay::MotionBlur>(viewport, std::optional{MotionBlur{.Shutter = 2.f, .Steps = 4, .Method = MotionBlurMethod::FullSampling}}));
    r.Resources.get<FrameState>().Capturing = true;
    RequestFrame(r, viewport);
    f.P->Settle();
    f.Do(action::audio::StartModalSolve{cube});
    std::filesystem::path posted;
    const auto result = f.P->History.Dir / "stored.txt";
    expect(File::WriteAtomic(result, std::as_bytes(std::span{"result"})).has_value());
    r.Resources.get<ModelResults>().Requests.push_back({result, {}, {viewport}, [](const state::Registry &) { return true; }, [&](std::filesystem::path asset) { posted = std::move(asset); }});
    f.Render();
    r.Resources.get<FrameState>().Capturing = false;
    expect(r.get<const Viewport>(viewport).RecordedPhase == RenderPhase::BlurAccumulate);
    expect(posted.empty());
    f.P->Frame();
    expect(posted.filename() == result.filename());
    f.FinishModalSolves();
    expect(r.all_of<ModalModes>(cube));
}

constexpr std::array<std::pair<std::string_view, AttributeDomain>, 4> DomainNames{{{"vertex", AttributeDomain::Vertex}, {"edge", AttributeDomain::Edge}, {"face", AttributeDomain::Face}, {"corner", AttributeDomain::Corner}}};
struct ConvertedType {
    mx::Type Type;
    std::vector<std::pair<std::string_view, DomainReduction>> Modes;
};
const std::vector<std::pair<std::string_view, DomainReduction>> Arithmetic{{"mean", DomainReduction::Mean}, {"min", DomainReduction::Min}, {"max", DomainReduction::Max}};
const std::array<ConvertedType, 8> ConvertedTypes{{
    {mx::Type::Boolean, {{"any", DomainReduction::Any}, {"all", DomainReduction::All}}},
    {mx::Type::Integer, Arithmetic},
    {mx::Type::Float, Arithmetic},
    {mx::Type::Vector2, Arithmetic},
    {mx::Type::Vector3, Arithmetic},
    {mx::Type::Vector4, Arithmetic},
    {mx::Type::Color3, Arithmetic},
    {mx::Type::Color4, Arithmetic},
}};
// Use ascending live handles and enumerate corners by face.
std::vector<uint32_t> Elements(const Mesh &mesh, AttributeDomain domain) {
    std::vector<uint32_t> handles;
    if (domain == AttributeDomain::Vertex) {
        for (const auto v : mesh.vertices()) handles.push_back(*v);
    } else if (domain == AttributeDomain::Edge) {
        for (const auto e : mesh.edges()) handles.push_back(*e);
    } else {
        for (const auto face : mesh.faces()) {
            if (domain == AttributeDomain::Face) handles.push_back(*face);
            else
                for (const auto h : test::FaceHalfedges(mesh, face)) handles.push_back(*h);
        }
    }
    std::ranges::sort(handles);
    return handles;
}
// Return source elements adjacent to target t for the domain reduction.
std::vector<uint32_t> Related(const Mesh &mesh, AttributeDomain from, AttributeDomain to, uint32_t t) {
    using D = AttributeDomain;
    const auto &c = mesh.GetConnectivity();
    if (from == to) return {t};
    std::vector<uint32_t> related;
    if (to == D::Vertex) {
        if (from == D::Edge) {
            for (const auto e : mesh.edges()) {
                const auto [a, b] = test::EdgeVertices(mesh, e);
                if (*a == t || *b == t) related.push_back(*e);
            }
            return related;
        }
        for (const auto face : mesh.faces()) {
            for (const auto h : test::FaceHalfedges(mesh, face))
                if (*test::ToVertex(mesh, h) == t) related.push_back(from == D::Face ? *face : *h);
        }
    } else if (to == D::Edge) {
        const auto first = test::Halfedge(mesh, Mesh::EH{t});
        if (from == D::Vertex) {
            const auto [a, b] = test::EdgeVertices(mesh, Mesh::EH{t});
            return {*a, *b};
        }
        for (const auto h : {first, test::Opposite(mesh, first)}) {
            if (!h || !test::Face(mesh, h)) continue;
            if (from == D::Face) related.push_back(*test::Face(mesh, h));
            else related.insert(related.end(), {*c.Previous(h), *h});
        }
    } else if (to == D::Face) {
        for (const auto h : test::FaceHalfedges(mesh, Mesh::FH{t})) related.push_back(from == D::Vertex ? *test::ToVertex(mesh, h) : from == D::Edge ? *c.Edge(h) :
                                                                                                                                                       *h);
    } else if (from == D::Vertex) {
        related.push_back(*test::ToVertex(mesh, Mesh::HH{t}));
    } else if (const auto face = test::Face(mesh, Mesh::HH{t})) {
        if (from == D::Face) related.push_back(*face);
        else related.insert(related.end(), {*c.Edge(Mesh::HH{t}), *c.Edge(c.Next(Mesh::HH{t}))});
    }
    return related;
}
// Use integer-valued floats for exact sums in any reduction order.
AttributeValue InputValue(AttributeType type, uint32_t domain, uint32_t handle) {
    if (type == AttributeType::Bool) return {uint32_t((handle * 7u + domain * 3u + 1u) % 5u < 2u), 0u, 0u, 0u};
    if (type == AttributeType::Int) return {std::bit_cast<uint32_t>(int32_t((handle * 13u + domain * 7u + 5u) % 17u) - 8), 0u, 0u, 0u};
    AttributeValue words{};
    for (uint32_t c = 0u; c < AttributeComponents(type); ++c) words[c] = std::bit_cast<uint32_t>(float(int32_t((handle * 11u + c * 5u + domain * 3u + 3u) % 19u) - 9));
    return words;
}
// Return zero for an empty reduction.
AttributeValue Reduce(AttributeType type, DomainReduction reduction, std::span<const AttributeValue> values) {
    if (values.empty()) return {};
    if (type == AttributeType::Bool) {
        bool reduced = values.front()[0] != 0u;
        for (const auto &value : values) reduced = reduction == DomainReduction::All ? reduced && value[0] != 0u : reduced || value[0] != 0u;
        return {uint32_t(reduced), 0u, 0u, 0u};
    }
    if (type == AttributeType::Int) {
        const auto integer = [](const AttributeValue &value) { return std::bit_cast<int32_t>(value[0]); };
        if (reduction != DomainReduction::Mean) {
            const auto [least, greatest] = std::ranges::minmax(values | std::views::transform(integer));
            return {std::bit_cast<uint32_t>(reduction == DomainReduction::Min ? least : greatest), 0u, 0u, 0u};
        }
        int64_t sum = 0;
        for (const auto &value : values) sum += integer(value);
        const auto count = int64_t(values.size()), quotient = sum / count, remainder = sum % count;
        return {std::bit_cast<uint32_t>(int32_t(2 * std::abs(remainder) >= count ? quotient + (sum < 0 ? -1 : 1) : quotient)), 0u, 0u, 0u};
    }
    AttributeValue reduced{};
    for (uint32_t c = 0u; c < AttributeComponents(type); ++c) {
        float value = std::bit_cast<float>(values.front()[c]);
        for (const auto &next : values | std::views::drop(1)) {
            const auto component = std::bit_cast<float>(next[c]);
            value = reduction == DomainReduction::Mean ? value + component : reduction == DomainReduction::Min ? std::min(value, component) :
                                                                                                                 std::max(value, component);
        }
        reduced[c] = std::bit_cast<uint32_t>(reduction == DomainReduction::Mean ? value * (1.f / float(values.size())) : value);
    }
    return reduced;
}
std::vector<AttributeValue> StoredWords(GraphFixture &f, state::Entity mesh, std::string_view name) {
    const auto &meshes = f.Store();
    const auto id = f.Output(mesh);
    const auto attribute = meshes.FindAttribute(id, name);
    if (attribute == InvalidOffset) return {};
    return Elements(Mesh{meshes, id}, meshes.GetAttribute(attribute).Domain) | std::views::transform([&](uint32_t handle) { return test::AttributeWords(meshes, attribute, handle); }) | std::ranges::to<std::vector>();
}
void ExpectStored(GraphFixture &f, state::Entity mesh, std::string_view name, AttributeDomain domain, auto &&expected) {
    const auto &meshes = f.Store();
    const auto id = f.Output(mesh);
    const auto attribute = meshes.FindAttribute(id, name);
    expect(fatal(attribute != InvalidOffset)) << name;
    expect(meshes.GetAttribute(attribute).Domain == domain) << name;
    const Mesh output{meshes, id};
    for (const auto element : Elements(output, domain)) expect(test::AttributeWords(meshes, attribute, element) == expected(output, element)) << name << element;
}
void Gesture(GraphFixture &f, auto &&add) {
    action::Begin(action::Phase::Record);
    add();
    f.P->Frame();
    f.Audit();
}

// Check every supported domain, mode and type against adjacent-element reductions on mixed polygons with irregular valence and boundaries.
void DomainConversions(GraphFixture &f) {
    const std::array<PrimitiveParameters, 5> shapes{primitive::Plane{.Subdivisions = {3u, 2u}}, primitive::Circle{.Segments = 5}, primitive::IcoSphere{.Subdivisions = 1}, primitive::Cylinder{.Slices = 5}, primitive::UVSphere{.Slices = 6, .Stacks = 4}};
    for (const auto &shape : shapes) {
        for (const auto &[type, modes] : ConvertedTypes) {
            const auto storage = *ops::StorageOf(type);
            const auto mesh = f.AddPrepared(shape, [&](GraphFixture &f, uint32_t source) {
                auto &meshes = f.Store();
                for (uint32_t d = 0u; d < DomainNames.size(); ++d) {
                    const auto &[name, domain] = DomainNames[d];
                    const auto attribute = meshes.AddAttribute(source, domain, storage, std::format("in.{}", name)).value();
                    for (const auto handle : Elements(Mesh{meshes, source}, domain)) test::SetAttributeWords(meshes, attribute, handle, InputValue(storage, d, handle));
                }
            });
            struct Conversion {
                uint32_t Source, Target;
                std::string_view Mode;
                DomainReduction Reduction;
                std::string Name;
            };
            std::vector<Conversion> conversions;
            for (uint32_t from = 0u; from < DomainNames.size(); ++from) {
                for (uint32_t to = 0u; to < DomainNames.size(); ++to) {
                    for (const auto &[mode, reduction] : modes) conversions.push_back({from, to, mode, reduction, std::format("out.{}.{}.{}", from, to, mode)});
                }
            }
            Gesture(f, [&] {
                for (uint32_t d = 0u; d < DomainNames.size(); ++d) action::AddToGesture(AddNode{mesh, action::nodes::OpNode{"geompropvalue"}});
                for (size_t i = 0u; i < conversions.size(); ++i) {
                    action::AddToGesture(AddNode{mesh, action::nodes::OpNode{"convertdomain"}});
                    action::AddToGesture(AddNode{mesh, action::nodes::KindNode{KindOf<StoreNamedAttribute>}});
                }
            });
            const auto nodes = NodesOf(f.R, mesh);
            const auto read = [&](uint32_t d) { return nodes[1u + d]; };
            const auto convert = [&](size_t i) { return nodes[1u + DomainNames.size() + 2u * i]; };
            const auto store = [&](size_t i) { return nodes[2u + DomainNames.size() + 2u * i]; };
            Gesture(f, [&] {
                for (uint32_t d = 0u; d < DomainNames.size(); ++d) {
                    action::AddToGesture(OpInputOf(read(d), "geomprop", std::format("in.{}", DomainNames[d].first)));
                    action::AddToGesture(OpInputOf(read(d), "default", action::nodes::OpLiteral{type, std::vector<uint32_t>(mx::Words(type))}));
                }
                auto geometry = SocketLink{f.Node(mesh, 0u), f.Out(f.Node(mesh, 0u))};
                for (size_t i = 0u; i < conversions.size(); ++i) {
                    const auto &[from, to, mode, reduction, name] = conversions[i];
                    for (const auto [input, value] : {std::pair{"source", DomainNames[from].first}, std::pair{"target", DomainNames[to].first}, std::pair{"mode", mode}}) action::AddToGesture(OpInputOf(convert(i), input, std::string{value}));
                    action::AddToGesture(Link{mesh, read(from), f.Out(read(from)), convert(i), f.OpSocket(convert(i), "in")});
                    action::AddToGesture(SetTextParameter{store(i), 0u, name});
                    action::AddToGesture(UpdateOf<&StoreNamedAttribute::Domain>(store(i), DomainNames[to].second));
                    action::AddToGesture(Link{mesh, geometry.FromNode, geometry.FromSocket, store(i), 0u});
                    action::AddToGesture(Link{mesh, convert(i), f.Out(convert(i)), store(i), 1u});
                    geometry = {store(i), f.Out(store(i))};
                }
                action::AddToGesture(SetDisplay{mesh, geometry.FromNode});
            });
            const auto &meshes = f.Store();
            for (const auto &[from, to, mode, reduction, name] : conversions) {
                ExpectStored(f, mesh, name, DomainNames[to].second, [&](const Mesh &output, uint32_t t) {
                    return Reduce(storage, reduction, Related(output, DomainNames[from].second, DomainNames[to].second, t) | std::views::transform([&](uint32_t s) { return InputValue(storage, from, s); }) | std::ranges::to<std::vector>());
                });
                expect(meshes.GetAttribute(meshes.FindAttribute(f.Output(mesh), name)).Type == storage);
            }
        }
    }
}

// Describe an implicit domain conversion at Link and the optional stored result.
struct ConvertedLink {
    std::string_view Name;
    GraphDescription Description;
    uint32_t Link;
    std::string_view Source, Target, Mode;
    std::string_view Stored{};
};
GraphDescription Explicit(GraphDescription graph, const ConvertedLink &row) {
    const auto convert = uint32_t(graph.Nodes.size() + 1u);
    graph.Nodes.push_back({"convertdomain", {Converts(row.Source, row.Target, row.Mode)}});
    const auto from = std::exchange(graph.Links[row.Link].From, convert);
    graph.Links.push_back({from, convert, 0u, "in"});
    return graph;
}
const std::vector<NodeUpdate> TopHalf{Literal("point", vec3{0.f, 0.f, .5f}), Literal("side", 0)};
const std::array<ConvertedLink, 8> ConvertedLinks{{
    {"SelectionReadsFacePositions", {primitive::Cube{}, {{"position"}, {"extract", {Literal("index", 2)}}, {"ifgreater", {Literal("value2", 0.f)}}, {KindOf<action::mesh::Delete>, {Set<&action::mesh::Delete::Mode>(DeleteMode::Faces)}}}, {{1, 2, 0, "in"}, {2, 3, 0, "value1"}, {3, 4, 1}, {0, 4, 0}}, 4}, 0u, "vertex", "face", "mean"},
    // Vertex selection requires any incident face and face selection requires all vertices.
    {"SelectionReadsFaceField", {primitive::Cube{}, {{"planeside", TopHalf}, {"convertdomain", {Converts("vertex", "face", "all")}}, {KindOf<action::mesh::Delete>}}, {{1, 2, 0, "in"}, {2, 3, 1}, {0, 3, 0}}, 3}, 1u, "face", "vertex", "any"},
    {"SelectionReadsVertexField", {primitive::Cube{}, {{"planeside", TopHalf}, {KindOf<StoreNamedAttribute>, {Named("top")}}, {"geompropvalue", {Text("geomprop", "top"), Literal("default", false)}}, {KindOf<action::mesh::Delete>, {Set<&action::mesh::Delete::Mode>(DeleteMode::Faces)}}}, {{1, 2, 1}, {0, 2, 0}, {3, 4, 1}, {2, 4, 0}}, 4}, 2u, "vertex", "face", "all"},
    {"PokeReadsVertexHeat", {primitive::Cube{}, {{"geompropvalue", {Text("geomprop", "heat"), Literal("default", 0.f)}}, {KindOf<action::mesh::Poke>}}, {{1, 2, ParameterSocket<&action::mesh::Poke::Offset>}, {0, 2, 0}}, 2, AddHeightHeat}, 0u, "vertex", "face", "mean"},
    {"PositionsReadFaceNormals", {primitive::Cube{}, {{"normal"}, {KindOf<StoreNamedAttribute>, {Named("facing"), Set<&StoreNamedAttribute::Domain>(AttributeDomain::Face)}}, {"geompropvalue", {Text("geomprop", "facing"), Literal("default", vec3{})}}, {KindOf<SetPosition>}}, {{1, 2, 1}, {0, 2, 0}, {3, 4, 1}, {2, 4, 0}}, 4}, 2u, "face", "vertex", "mean"},
    {"EdgesStoreVertexHeat", {primitive::Cube{}, {{"geompropvalue", {Text("geomprop", "heat"), Literal("default", 0.f)}}, {KindOf<StoreNamedAttribute>, {Named("edge heat"), Set<&StoreNamedAttribute::Domain>(AttributeDomain::Edge)}}}, {{1, 2, 1}, {0, 2, 0}}, 2, AddHeightHeat}, 0u, "vertex", "edge", "mean", "edge heat"},
    {"CornersStorePositions", {primitive::Cube{}, {{"position"}, {KindOf<StoreNamedAttribute>, {Named("corner position"), Set<&StoreNamedAttribute::Domain>(AttributeDomain::Corner)}}}, {{1, 2, 1}, {0, 2, 0}}, 2}, 0u, "vertex", "corner", "mean", "corner position"},
    {"CornersStoreFaceIndex", {primitive::Cube{}, {{"elementindex"}, {KindOf<StoreNamedAttribute>, {Named("index"), Set<&StoreNamedAttribute::Domain>(AttributeDomain::Face)}}, {"geompropvalue", {Text("geomprop", "index"), Literal("default", 0)}}, {KindOf<StoreNamedAttribute>, {Named("corner index"), Set<&StoreNamedAttribute::Domain>(AttributeDomain::Corner)}}}, {{1, 2, 1}, {0, 2, 0}, {3, 4, 1}, {2, 4, 0}}, 4}, 2u, "face", "corner", "max", "corner index"},
}};
// Compare implicit conversion bit for bit with an explicit Convert Domain node in its default mode.
void AutomaticEqualsExplicit(GraphFixture &f, const ConvertedLink &row) {
    const auto automatic = Build(f, row.Description);
    const auto shape = f.Shaped(automatic.Mesh);
    const auto converted = Build(f, Explicit(row.Description, row));
    expect(!f.Fault(converted.Nodes.back()));
    expect(SameBits(f.Shaped(converted.Mesh), shape));
    if (row.Stored.empty()) return;
    const auto stored = StoredWords(f, automatic.Mesh, row.Stored);
    expect(!stored.empty() && StoredWords(f, converted.Mesh, row.Stored) == stored);
}

std::map<uint32_t, uint32_t> Ordinals(const Mesh &mesh, AttributeDomain domain) {
    std::map<uint32_t, uint32_t> ordinals;
    for (const auto handle : Elements(mesh, domain)) ordinals.emplace(handle, uint32_t(ordinals.size()));
    return ordinals;
}

MeshSource UvGrid(uint32_t count, auto &&uv, auto &&position) {
    MeshSource source;
    std::vector<vec2> uvs;
    for (uint32_t z = 0u; z <= count; ++z) {
        for (uint32_t x = 0u; x <= count; ++x) {
            uvs.push_back(uv(x, z));
            source.Data.Positions.push_back(position(x, z));
        }
    }
    source.Attrs.Custom.push_back(TexcoordAttribute("st", uvs, AttributeDomain::Vertex));
    for (uint32_t z = 0u; z < count; ++z) {
        for (uint32_t x = 0u; x < count; ++x) {
            const auto v = z * (count + 1u) + x;
            source.Data.AddFace(std::array{v, v + count + 1u, v + count + 2u, v + 1u});
        }
    }
    return source;
}
MeshSource UvSquare(uint32_t quads) {
    const auto uv = [quads](uint32_t x, uint32_t z) { return vec2{float(x) / float(quads), float(z) / float(quads)}; };
    return UvGrid(quads, uv, [&](uint32_t x, uint32_t z) { return vec3{uv(x, z).x, 0.f, uv(x, z).y}; });
}
// Use corner colors and two UV sets with exactly representable means.
MeshSource UvColorGrid() {
    auto source = UvGrid(2u, [](uint32_t x, uint32_t z) { return vec2{float(x) / 2.f, float(z) / 2.f}; }, [](uint32_t x, uint32_t z) { return vec3{float(x) - 1.f, 0.f, float(z) - 1.f}; });
    std::vector<vec2> second;
    std::vector<vec4> colors;
    for (uint32_t z = 0u; z < 3u; ++z) {
        for (uint32_t x = 0u; x < 3u; ++x) {
            second.emplace_back(float(x), 2.f * float(z));
            colors.emplace_back(float(x) / 4.f, float(z) / 4.f, .5f, 1.f);
        }
    }
    source.Attrs.Custom.push_back(TexcoordAttribute("st1", second, AttributeDomain::Vertex));
    test::AddColors(source.Attrs, colors);
    return source;
}
// Store the last node's field under the row name and check its value per element.
struct StoredFieldRow {
    std::string Name;
    std::variant<PrimitiveParameters, MeshSource> Shape;
    std::vector<GraphDescription::Node> Nodes;
    std::vector<GraphDescription::Link> Links;
    AttributeDomain Domain;
    std::function<AttributeValue(const Mesh &, uint32_t element)> Expected;
};
std::vector<StoredFieldRow> StoredFieldRows() {
    using D = AttributeDomain;
    std::vector<StoredFieldRow> rows;
    for (const auto &[name, domain] : DomainNames) {
        rows.push_back({std::format("index {}", name), primitive::Cylinder{.Slices = 5}, {{"elementindex"}}, {}, domain, [domain](const Mesh &m, uint32_t element) { return AttributeValue{Ordinals(m, domain).at(element)}; }});
    }
    // Evaluate the input on the source domain to obtain the largest incident face ordinal per vertex.
    rows.push_back({"around", primitive::Cylinder{.Slices = 5}, {{"elementindex"}, {"convertdomain", {Converts("face", "vertex", "max")}}}, {{1, 2, 0, "in"}}, D::Vertex, [](const Mesh &m, uint32_t vertex) {
                        const auto faces = Ordinals(m, D::Face);
                        return AttributeValue{std::ranges::max(Related(m, D::Face, D::Vertex, vertex) | std::views::transform([&](uint32_t face) { return faces.at(face); }))};
                    }});
    // Sample Plane Side at vertices, edge midpoints or face centers according to the consumer domain.
    constexpr vec3 Normal{1.f, 1.f, 0.f};
    for (const auto &[name, domain] : DomainNames) {
        if (domain == D::Corner) continue;
        for (int32_t side = 0; side < 3; ++side) {
            rows.push_back({std::format("side {} {}", side, name), primitive::Cube{}, {{"planeside", {Literal("normal", Normal), Literal("side", side)}}}, {}, domain, [domain, side, n = Normalize(Normal)](const Mesh &m, uint32_t element) {
                                const auto vertices = Related(m, D::Vertex, domain, element);
                                vec3 center{};
                                for (const auto v : vertices) center += test::Position(m, Mesh::VH{v});
                                center /= float(vertices.size());
                                const auto distance = Dot(n, center), bound = 1e-4f * std::max(1.f, Length(center));
                                const auto held = distance > bound ? 0 : distance < -bound ? 1 :
                                                                                             2;
                                return AttributeValue{uint32_t(held == side)};
                            }});
        }
    }
    // Average corner values when the consumer uses another domain.
    // Check direct and nested reads of the second UVs, default ramp input from the first and direct and nested color reads.
    const auto second = [](const Mesh &m, uint32_t corner) {
        const auto uv = test::Texcoords(m.GetStore(), m.GetStoreId(), "st1")[corner];
        return vec4{uv.x, uv.y, 0.f, 0.f};
    };
    const auto ramp = [](const Mesh &m, uint32_t corner) { return vec4{std::clamp(test::Texcoords(m.GetStore(), m.GetStoreId())[corner].x, 0.f, 1.f), 0.f, 0.f, 0.f}; };
    const auto color = [](const Mesh &m, uint32_t corner) { return test::ColorAt(m.GetStore(), m.GetStoreId(), corner); };
    // Compare the requested components of each element's mean corner value.
    const auto reads = [&](std::string_view name, std::vector<GraphDescription::Node> nodes, std::vector<GraphDescription::Link> links, std::initializer_list<D> domains, uint32_t components, std::function<vec4(const Mesh &, uint32_t)> value) {
        for (const auto domain : domains) {
            const auto domain_name = std::ranges::find(DomainNames, domain, &std::pair<std::string_view, D>::second)->first;
            rows.push_back({std::format("{} {}", name, domain_name), UvColorGrid(), nodes, links, domain, [domain, components, value](const Mesh &m, uint32_t element) {
                                const auto corners = Related(m, D::Corner, domain, element);
                                vec4 mean{};
                                for (const auto corner : corners) mean += value(m, corner);
                                mean /= float(corners.size());
                                AttributeValue words{};
                                for (uint32_t c = 0u; c < components; ++c) words[c] = std::bit_cast<uint32_t>(mean[c]);
                                return words;
                            }});
        }
    };
    reads("second", {{"texcoord", {Text("geomprop", "st1")}}}, {}, {D::Vertex, D::Face}, 2u, second);
    reads("nested second", {{"testsecondtexcoord"}}, {}, {D::Vertex, D::Face}, 2u, second);
    reads("ramp", {{"ramplr", {Literal("valuer", 1.f)}}}, {}, {D::Vertex, D::Face}, 1u, ramp);
    reads("color", {{"geomcolor", {OutputType(mx::Type::Color4)}}}, {}, {D::Vertex, D::Face, D::Edge}, 4u, color);
    reads("nested color", {{"testcolor"}}, {}, {D::Vertex, D::Face}, 4u, color);
    return rows;
}
void StoredFields(GraphFixture &f) {
    for (const auto &row : StoredFieldRows()) {
        auto nodes = row.Nodes;
        auto links = row.Links;
        const auto store = uint32_t(nodes.size() + 1u);
        nodes.push_back({KindOf<StoreNamedAttribute>, {Named(row.Name), Set<&StoreNamedAttribute::Domain>(row.Domain)}});
        links.push_back({store - 1u, store, 1u});
        links.push_back({0u, store, 0u});
        const auto g = Build(f, {row.Shape, std::move(nodes), std::move(links), store});
        expect(std::ranges::none_of(g.Nodes, [&](state::Entity node) { return f.Fault(node).has_value(); })) << row.Name;
        ExpectStored(f, g.Mesh, row.Name, row.Domain, row.Expected);
    }
}

std::vector<float> BakedTexels(GraphFixture &f, state::Entity node) {
    const auto image = OccurrenceImageOf(f.R, GraphOf(f.R, node), std::array{node});
    expect(fatal(image.has_value()));
    return Texels(image->Image);
}
// Apply a separable blur in UV space with samples clamped to image bounds.
// Weight by box overlap or use a Gaussian with standard deviation one sixth of the kernel width.
std::vector<float> Blurred(std::span<const float> texels, uint32_t width, uint32_t height, uint32_t stride, float size, bool gaussian) {
    // Sample at offset k from t along the pass axis with clamping at the image bounds.
    const auto pass = [&](std::span<const float> in, float extent, auto &&at) {
        std::vector<float> out(in.size());
        const auto radius = int(std::ceil(gaussian ? .5f * extent : .5f * extent + .5f));
        const auto deviation = double(extent) / 6.0;
        for (uint32_t t = 0u; t < width * height; ++t) {
            for (uint32_t c = 0u; c < stride; ++c) {
                double sum = 0.0, total = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    const double weight = gaussian ? std::exp(-double(k * k) / (2.0 * deviation * deviation)) : std::max(0.f, std::min(float(k) + .5f, .5f * extent) - std::max(float(k) - .5f, -.5f * extent));
                    sum += weight * in[at(t, k) * stride + c];
                    total += weight;
                }
                out[t * stride + c] = float(sum / total);
            }
        }
        return out;
    };
    const auto rows = pass(texels, size * float(width), [&](uint32_t t, int k) { return t / width * width + uint32_t(std::clamp(int(t % width) + k, 0, int(width) - 1)); });
    return pass(rows, size * float(height), [&](uint32_t t, int k) { return uint32_t(std::clamp(int(t / width) + k, 0, int(height) - 1)) * width + t % width; });
}
// Force each zero-margin bake by reading its output in Set Position.
std::vector<state::Entity> BakeEach(GraphFixture &f, state::Entity mesh, std::span<const state::Entity> values, uint32_t width, uint32_t height) {
    const auto root = f.Node(mesh, 0u);
    std::vector<state::Entity> bakes;
    std::optional<state::Entity> offset;
    for (const auto value : values) {
        const auto bake = bakes.emplace_back(f.Append(mesh, KindOf<Bake>, {Set<&Bake::Width>(width), Set<&Bake::Height>(height), Set<&Bake::Margin>(0u), From(0u, root), From(1u, value)}));
        const auto read = f.Append(mesh, "image", {From("file", bake), Literal("default", vec3{})});
        offset = offset ? f.Append(mesh, "add", {From("in1", *offset), From("in2", read)}) : read;
    }
    f.AppendShown(mesh, KindOf<SetPosition>, {From(1u, *offset)});
    return bakes;
}
std::pair<state::Entity, state::Entity> UvComponents(GraphFixture &f) {
    const auto mesh = f.AddSourced(UvSquare(4)).first;
    const auto uv = f.Append(mesh, "texcoord");
    return {uv, f.Append(mesh, "separate2", {From("in", uv)})};
}
state::Entity Step(GraphFixture &f, state::Entity components, std::string_view axis, float threshold) {
    const auto mesh = GraphOf(f.R, components);
    const auto step = f.Append(mesh, "ifgreater", {Literal("value2", threshold), Literal("in1", 1.f), Literal("in2", 0.f)});
    f.Do(Link{mesh, components, f.OpSocket(components, axis), step, f.OpSocket(step, "value1")});
    return step;
}
state::Entity Blur(GraphFixture &f, state::Entity input, float size, std::string filter) {
    return f.Append(GraphOf(f.R, input), "blur", {From("in", input), Literal("size", size), Text("filtertype", std::move(filter))});
}
state::Entity HeightNormal(GraphFixture &f, state::Entity height, float scale) { return f.Append(GraphOf(f.R, height), "heighttonormal", {From("in", height), Literal("scale", scale)}); }
constexpr uint32_t BakeWidth{37}, BakeHeight{29};
state::Entity BakeOf(GraphFixture &f, state::Entity value) { return BakeEach(f, GraphOf(f.R, value), std::array{value}, BakeWidth, BakeHeight).front(); }

// Compare bakes at texel centers, blurs against a CPU pass and normals against forward height differences.
enum class ImageProperty : uint8_t { Readback,
                                     Blur,
                                     Derivative };
struct ImageRow {
    std::string_view Name;
    ImageProperty Property;
    state::Entity (*Build)(GraphFixture &);
    float Parameter{}; // A blur's size, or a derivative's scale
    bool Gaussian{};
};
const std::array<ImageRow, 13> ImageRows{{
    {"NoiseReadback", ImageProperty::Readback, [](GraphFixture &f) { const auto [uv, xy] = UvComponents(f); return f.Append(GraphOf(f.R, uv), "noise2d", {From("texcoord", uv), OutputType(mx::Type::Float), Literal("amplitude", 4.f)}); }},
    {"PositionReadback", ImageProperty::Readback, [](GraphFixture &f) { return f.Append(f.AddSourced(UvSquare(4)).first, "position"); }},
    {"NormalReadback", ImageProperty::Readback, [](GraphFixture &f) { return f.Append(f.AddSourced(UvSquare(4)).first, "normal"); }},
    {"BoxStep", ImageProperty::Blur, [](GraphFixture &f) { return Blur(f, Step(f, UvComponents(f).second, "outx", .625f), .25f, "box"); }, .25f},
    {"GaussianStep", ImageProperty::Blur, [](GraphFixture &f) { return Blur(f, Step(f, UvComponents(f).second, "outy", .3125f), .25f, "gaussian"); }, .25f, true},
    {"BlurredBlur", ImageProperty::Blur, [](GraphFixture &f) { return Blur(f, Blur(f, Step(f, UvComponents(f).second, "outx", .625f), .25f, "box"), .25f, "box"); }, .25f},
    {"ImageBox", ImageProperty::Blur, [](GraphFixture &f) { return Blur(f, BakeOf(f, Step(f, UvComponents(f).second, "outx", .625f)), .2f, "box"); }, .2f},
    {"ImageGaussian", ImageProperty::Blur, [](GraphFixture &f) { return Blur(f, BakeOf(f, Step(f, UvComponents(f).second, "outy", .3125f)), .15f, "gaussian"); }, .15f, true},
    {"SharedTextureBox", ImageProperty::Blur, [](GraphFixture &f) {
         f.Do(action::io::LoadGltf{BoxTextured});
         const auto mesh = SortedEntities(f.R.view<const GeometryGraph>()).front();
         const auto owner = f.Append(mesh, "blur"), blur = f.Append(mesh, "blur", {Literal("size", .02f)});
         f.R.patch<graph::Op>(blur, [&](graph::Op &op) { op.Shared.emplace("in", SocketLink{owner, f.OpSocket(owner, "in")}); });
         f.Commit("Share the image input");
         f.Do(OpInputOf(owner, "in", ImageRead{SortedEntities(f.R.view<const Image>()).front(), true}));
         return blur; }, .02f},
    {"LinearNormal", ImageProperty::Derivative, [](GraphFixture &f) { const auto uv = UvComponents(f).first; return HeightNormal(f, f.Append(GraphOf(f.R, uv), "dotproduct", {From("in1", uv), Literal("in2", vec2{.8f, -.5f})}), 4.f); }, 4.f},
    {"SquareNormal", ImageProperty::Derivative, [](GraphFixture &f) {
         const auto xy = UvComponents(f).second;
         return HeightNormal(f, f.Append(GraphOf(f.R, xy), "multiply", {From("in1", xy), From("in2", xy)}), 4.f); }, 4.f},
    {"WaveNormal", ImageProperty::Derivative, [](GraphFixture &f) {
         const auto xy = UvComponents(f).second;
         const auto mesh = GraphOf(f.R, xy);
         const auto phase = f.Append(mesh, "multiply", {Literal("in2", 2.f * std::numbers::pi_v<float>), From("in1", xy, 1u)});
         return HeightNormal(f, f.Append(mesh, "multiply", {From("in1", f.Append(mesh, "sin", {From("in", phase)})), Literal("in2", .2f)}), 1.f); }, 1.f},
    {"ImageHeightNormal", ImageProperty::Derivative, [](GraphFixture &f) {
         const auto step = Step(f, UvComponents(f).second, "outx", .5f);
         const auto mesh = GraphOf(f.R, step);
         return HeightNormal(f, f.Append(mesh, "image", {From("file", BakeOf(f, Blur(f, step, .25f, "box"))), Literal("default", 0.f), Text("uaddressmode", "clamp"), Text("vaddressmode", "clamp")}), 4.f); }, 4.f},
}};
// Decode sRGB bytes into linear floats.
std::vector<float> DecodedTexture(GraphFixture &f, const ImageRead &read) {
    const auto &picture = std::ranges::find(f.R.Resources.get<const TextureStore>().Textures, read.ImageEntity, &TextureEntry::ImageEntity)->Texture;
    return ReadbackImageRgba8(f.R.Resources.get<const mtl::Context>(), picture, 0u, 0u, picture.Extent) | std::views::transform([](std::byte b) {
               const auto c = float(b) / 255.f;
               return c <= .04045f ? c / 12.92f : std::pow((c + .055f) / 1.055f, 2.4f);
           }) |
        std::ranges::to<std::vector>();
}
// Delete images referenced by material, contact surface, six-face light and blur inputs.
void DeleteImages(GraphFixture &f) {
    f.Do(action::io::LoadGltf{Fixtures / "AudioSurface/AudioSurface.gltf"});
    f.Do(action::io::LoadGltf{Fixtures / "ImageLightShared/ImageLightShared.gltf"});
    f.Do(action::io::LoadGltf{BoxTextured});
    const auto picture = f.AddImage(Fixtures / "ImageFormats/Picture.png");
    f.Append(SortedEntities(f.R.view<const GeometryGraph>()).front(), "blur", {Literal("size", .02f), From("in", ImageRead{picture, true})});
    for (const auto image : SortedEntities(f.R.view<const Image>())) f.Do(action::nodes::DeleteItems{{image}});
}
// A blur keeps the shape and the field of view of a photo, and a bake has no field of view.
void PhotoFieldOfView(GraphFixture &f) {
    const auto [uv, xy] = UvComponents(f);
    const auto mesh = GraphOf(f.R, uv);
    const auto photo = f.Append(mesh, "documentimage", {From("in", ImageRead{f.AddImage(Fixtures / "ImageFormats/Photo.jpg"), true})});
    const auto image = [&](state::Entity node) {
        OccurrenceImageOf(f.R, mesh, std::array{node});
        const auto *held = HeldOutput(f.R, mesh, {node}, 0u);
        return held ? ValueOf(*held) : NoImage;
    };
    const auto fov = image(photo).FieldOfView;
    expect(std::abs(fov - 2.f * std::atan(12.f / 26.f)) < 1e-5f);
    for (const float size : {0.f, .1f, 1.28f}) {
        const auto blurred = image(Blur(f, Blur(f, photo, size, "box"), size, "box"));
        expect(blurred.FieldOfView == fov && 2u * blurred.Width == 3u * blurred.Height) << size;
    }
    expect(image(BakeOf(f, uv)).FieldOfView == 0.f);
}
bool Near(std::span<const float> a, std::span<const float> b, float tolerance) {
    return a.size() == b.size() && std::ranges::equal(a, b, [&](float x, float y) { return std::abs(x - y) <= tolerance; });
}
void CheckImage(GraphFixture &f, const ImageRow &row) {
    const auto node = row.Build(f);
    const auto mesh = GraphOf(f.R, node);
    expect(!f.Fault(node));
    switch (row.Property) {
        case ImageProperty::Readback: {
            const auto bake = BakeOf(f, node);
            const auto texels = BakedTexels(f, bake);
            const auto read = f.Append(mesh, "image", {From("file", bake), texels.size() == BakeWidth * BakeHeight ? Literal("default", 0.f) : Literal("default", vec3{}), Text("filtertype", "closest")});
            expect(texels == BakedTexels(f, BakeOf(f, read)) && size_t(std::ranges::count(texels, 0.f)) < texels.size());
            break;
        }
        case ImageProperty::Blur: {
            const auto image = OccurrenceImageOf(f.R, mesh, std::array{node});
            expect(fatal(image.has_value()));
            const auto blurred = Texels(image->Image);
            const auto width = image->Width, height = image->Height, stride = uint32_t(blurred.size()) / (width * height);
            const auto &op = f.R.get<const graph::Op>(node);
            const auto input = InputOf(f.R, node, f.OpSocket(node, "in")).FromNode;
            const auto *read = ImageInputOf(f.R, op, "in");
            const auto texels = read                                                                                                                     ? DecodedTexture(f, *read) :
                f.R.get<const GraphNode>(input).Kind == KindOf<Bake> || (f.R.all_of<graph::Op>(input) && f.R.get<const graph::Op>(input).Node == "blur") ? BakedTexels(f, input) :
                                                                                                                                                           BakedTexels(f, BakeEach(f, mesh, std::array{input}, width, height).front());
            expect(Near(blurred, Blurred(texels, width, height, stride, row.Parameter, row.Gaussian), 2e-3f));
            break;
        }
        case ImageProperty::Derivative: {
            constexpr uint32_t Width{64}, Height{48};
            const auto height_node = InputOf(f.R, node, f.OpSocket(node, "in")).FromNode;
            const auto bakes = BakeEach(f, mesh, std::array{node, height_node}, Width, Height);
            const auto normals = BakedTexels(f, bakes[0]), heights = BakedTexels(f, bakes[1]);
            const auto stride = uint32_t(normals.size()) / (Width * Height), height_stride = uint32_t(heights.size()) / (Width * Height);
            // Use forward differences to the right and down except at the last column and row, with V increasing upward.
            uint32_t held = 0u, checked = 0u;
            for (uint32_t t = 0u; t < Width * Height; ++t) {
                if (t % Width == Width - 1u || t / Width == Height - 1u) continue;
                const auto h = [&](uint32_t at) { return heights[at * height_stride]; };
                const auto gu = (h(t + 1u) - h(t)) * float(Width), gv = (h(t) - h(t + Width)) * float(Height);
                const auto n = Normalize(vec3{-row.Parameter / 16.f * gu, -row.Parameter / 16.f * gv, 1.f}) * .5f + .5f;
                ++checked;
                held += std::abs(normals[t * stride] - n.x) < 1e-4f && std::abs(normals[t * stride + 1u] - n.y) < 1e-4f && std::abs(normals[t * stride + 2u] - n.z) < 1e-4f;
            }
            expect(held == checked) << held << checked;
            break;
        }
    }
}

struct RayHit {
    float Distance{}; // In lengths of the ray's direction, or zero for no hit
    vec3 Normal{};
};
RayHit NearestHit(std::span<const std::array<vec3, 3>> triangles, vec3 origin, vec3 along) {
    RayHit nearest;
    for (const auto &[a, b, c] : triangles) {
        const auto ab = b - a, ac = c - a, across = Cross(along, ac), from = origin - a, turned = Cross(from, ab);
        const auto determinant = Dot(ab, across);
        if (std::abs(determinant) < 1e-9f) continue;
        const auto u = Dot(from, across) / determinant, v = Dot(along, turned) / determinant, distance = Dot(ac, turned) / determinant;
        if (u >= 0.f && v >= 0.f && u + v <= 1.f && distance > 0.f && (nearest.Distance == 0.f || distance < nearest.Distance)) nearest = {distance, Normalize(Cross(ab, ac))};
    }
    return nearest;
}
std::vector<std::array<vec3, 3>> TrianglesOf(const Mesh &mesh) {
    std::vector<std::array<vec3, 3>> triangles;
    for (const auto corners : mesh.DerivedTriangles()) triangles.push_back(test::TrianglePositions(mesh, corners));
    return triangles;
}
// Compare each texel with the nearest triangle on its ray.
struct ViewRow {
    std::string_view Name;
    PrimitiveParameters Shape;
    uint32_t Width, Height;
    quat Turn{1, 0, 0, 0};
    std::optional<vec3> Place{}; // Of a linked camera with a right angle of view, or a view that fits the mesh
};
const std::array<ViewRow, 5> ViewRows{{
    {"FittedView", primitive::UVSphere{}, 61u, 43u},
    {"TurnedView", primitive::Cube{.HalfExtents = {1.f, .3f, .6f}}, 40u, 57u, Normalize(quat{.8f, .3f, -.5f, .1f})},
    {"CameraView", primitive::Torus{}, 53u, 53u, Normalize(quat{.9f, -.4f, .1f, 0.f}), vec3{.2f, 1.9f, 1.7f}},
    {"ViewFromInside", primitive::Cube{}, 47u, 31u, Normalize(quat{.7f, .2f, .6f, .1f}), vec3{.3f, -.2f, .4f}},
    // Its images pass the texels and scratch of one submit.
    {"LargeView", primitive::Cube{}, 2560u, 2560u},
}};
void CheckView(GraphFixture &f, const ViewRow &row) {
    const auto mesh = f.AddMesh(row.Shape);
    const auto triangles = TrianglesOf(Mesh{f.Store(), f.Output(mesh)});
    std::vector updates{Set<&MeshToImage::Width>(row.Width), Set<&MeshToImage::Height>(row.Height), Set<&MeshToImage::Rotation>(row.Turn), From(0u, f.Node(mesh, 0u)), From(2u, f.Append(mesh, "position"))};
    if (row.Place) {
        const vec4 turn{row.Turn.x, row.Turn.y, row.Turn.z, row.Turn.w};
        const float fov = .5f * std::numbers::pi_v<float>;
        MeshSource point{.Data = MeshData{{*row.Place}}};
        point.Attrs.Custom = {CustomAttributeOf(CameraRotation, AttributeType::Vec4, std::as_bytes(std::span{&turn, 1u})), CustomAttributeOf(CameraFov, AttributeType::Float, std::as_bytes(std::span{&fov, 1u}))};
        updates.push_back(From(1u, f.Append(mesh, KindOf<graph::ObjectInfo>, {Set<&graph::ObjectInfo::Object>(f.AddSourced(std::move(point)).second)})));
    }
    const auto view = f.Append(mesh, KindOf<MeshToImage>, updates);
    // Force the view by reading its Value output in Set Position.
    f.AppendShown(mesh, KindOf<SetPosition>, {From(1u, f.Append(mesh, "image", {Literal("default", vec3{}), From("file", view, 2u)}))});
    expect(fatal(!f.Fault(view)));
    const auto texels = [&](uint32_t output) {
        const auto image = OccurrenceImageOf(f.R, mesh, std::array{view}, output);
        expect(fatal(image.has_value() && image->Width == row.Width && image->Height == row.Height));
        return Texels(image->Image);
    };
    const auto depths = texels(0u), normals = texels(1u), values = texels(2u);
    const auto count = row.Width * row.Height, stride = uint32_t(values.size()) / count;
    const auto value = [&](uint32_t t) { return vec3{values[t * stride], values[t * stride + 1u], values[t * stride + 2u]}; };
    const float up = std::tan(row.Place ? .25f * std::numbers::pi_v<float> : .5f * MeshToImage{}.Fov);
    const vec2 extent{up * float(row.Width) / float(row.Height), up};
    const auto ray = [&](uint32_t t) { return row.Turn * vec3{(2.f * (float(t % row.Width) + .5f) / float(row.Width) - 1.f) * extent.x, (1.f - 2.f * (float(t / row.Width) + .5f) / float(row.Height)) * extent.y, -1.f}; };
    const auto center = uint32_t(std::ranges::max_element(depths) - depths.begin());
    const auto place = row.Place.value_or(value(center) - ray(center) * depths[center]);
    if (!row.Place) {
        // The view holds the mesh within nine tenths of its extent and reaches that along one axis.
        float reach = 0.f;
        for (const auto &corner : triangles | std::views::join) {
            const auto point = Conjugate(row.Turn) * (corner - place);
            reach = std::max({reach, std::abs(point.x) / (-point.z * extent.x), std::abs(point.y) / (-point.z * extent.y)});
        }
        expect(std::abs(reach - .9f) < 1e-3f) << reach;
    }
    uint32_t seen = 0u, wrong = 0u;
    for (uint32_t t = 0u; t < count; ++t) {
        const auto along = ray(t);
        auto [nearest, facing] = NearestHit(triangles, place, along);
        if (nearest == 0.f) {
            wrong += depths[t] != 0.f || normals[t * 4u + 3u] != 0.f || Length(value(t)) != 0.f;
            continue;
        }
        ++seen;
        if (Dot(facing, along) > 0.f) facing = -facing;
        const auto normal = row.Turn * (vec3{normals[t * 4u], normals[t * 4u + 1u], normals[t * 4u + 2u]} * 2.f - 1.f);
        wrong += std::abs(depths[t] - nearest) > 1e-4f || Length(value(t) - (place + along * nearest)) > 1e-3f || normals[t * 4u + 3u] != 1.f || Dot(normal, facing) < .9f;
    }
    expect(seen > 0u && wrong == 0u) << seen << wrong;
}
// The drawn silhouette may differ from the rays' by one pixel.
void CheckViewDepth(GraphFixture &f) {
    const auto mesh = f.AddMesh(primitive::Torus{});
    f.AddEmpty("Drawn without a surface");
    const auto viewport = FirstViewport(f.R);
    const auto triangles = TrianglesOf(Mesh{f.Store(), f.Output(mesh)});
    // `ray_at` returns the origin and direction of the ray through a point of the frame, from -1 to 1 along x and y.
    const auto check = [&](std::string_view name, float aspect, bool parallel, auto &&ray_at) {
        f.Image({288u, 192u});
        const auto map = ReadbackViewportDepth(f.R, viewport);
        expect(fatal(map.has_value())) << name;
        const auto [width, height] = map->Extent;
        expect(std::abs(float(width) - aspect * float(height)) < 2.f) << name << width << height;
        std::vector<float> nearness;
        for (uint32_t t = 0u; t < width * height; ++t) {
            const auto [origin, along] = ray_at(vec2{2.f * (float(t % width) + .5f) / float(width) - 1.f, 1.f - 2.f * (float(t / width) + .5f) / float(height)});
            const auto depth = NearestHit(triangles, origin, along).Distance;
            nearness.push_back(depth == 0.f ? 0.f : 1.f / depth);
            if (parallel && depth > 0.f) nearness.back() = DefaultPerspectiveFarClip - depth;
        }
        NormalizeNearness(nearness);
        uint32_t seen = 0u, wrong = 0u;
        for (uint32_t t = 0u; t < nearness.size(); ++t) {
            seen += nearness[t] > 0.f;
            wrong += std::abs(nearness[t] - map->Nearness[t]) > .02f;
        }
        expect(seen > 500u && wrong * 20u < seen) << name << seen << wrong;
    };
    const auto view = ViewCameraOf(f.R, viewport);
    check("free view", 1.5f, false, [&](vec2 at) {
        const auto ray = view.PixelToWorldRay({1.5f * at.x, -at.y}, {{-1.5f, -1.f}, {3.f, 2.f}});
        return std::pair{ray.o, ray.d / -Dot(ray.d, view.Forward())};
    });

    // The frame of a camera is part of the view, and the mesh continues outside it.
    const Transform place{.P = {.4f, 1.7f, 3.6f}, .R = Normalize(quat{.96f, -.2f, .06f, .1f})};
    const auto camera = f.Add(action::object::AddCamera{std::make_unique<ObjectCreateInfo>(ObjectCreateInfo{.Name = "Camera", .Transform = place})});
    f.Do(action::view::SetLookThroughCamera{viewport, camera});
    const auto frame = [&](std::string_view name, vec2 half, bool parallel, auto &&ray_at) {
        f.Do(UpdateOf<&CameraOptics::Horizontal>(camera, half.x));
        f.Do(UpdateOf<&CameraOptics::HalfHeight>(camera, half.y));
        check(name, half.x / half.y, parallel, ray_at);
    };
    const auto lens = f.R.get<const CameraOptics>(camera).FocalLength();
    for (const auto &[name, half] : {std::pair{"tall frame", vec2{.008f, .02f}}, std::pair{"wide frame", vec2{.02f, .007f}}}) {
        frame(name, half, false, [&](vec2 at) { return std::pair{place.P, place.R * vec3{at.x * half.x / lens, at.y * half.y / lens, -1.f}}; });
    }
    f.Do(action::object::SetProjection{true, camera});
    const vec2 half{.7f, 1.4f};
    frame("parallel frame", half, true, [&](vec2 at) { return std::pair{place.P + place.R * vec3{at.x * half.x, at.y * half.y, 0.f}, place.R * vec3{0.f, 0.f, -1.f}}; });
    // The menu's action adds the map as an image, in its own history step.
    const auto images = SortedEntities(f.R.view<const Image>()).size();
    const auto present = f.P->History.Present;
    action::Post(action::view::AddViewDepth{viewport});
    f.P->Frame();
    f.P->Frame();
    expect(SortedEntities(f.R.view<const Image>()).size() == images + 1u && f.P->History.Present != present);
}

std::filesystem::path WriteWav(const std::filesystem::path &path, uint32_t rate, std::span<const float> frames, uint32_t channels = 1u) {
    std::filesystem::create_directories(path.parent_path());
    WavWriter writer{path, rate, channels};
    expect(writer.Write(frames));
    return path;
}
std::pair<state::Entity, state::Entity> AddAudioPage(GraphFixture &f) {
    f.Do(action::nodes::AddAudioGraph{});
    const auto graph = AudioGraphOf(f.R);
    EnterGraph(f.Panels->Nodes, graph);
    return {graph, NodesOf(f.R, graph).front()};
}

// Record a performance, then compare live playback, timeline playback and the exported sounds.
void SceneAudio(GraphFixture &f) {
    static const TestDir dir{"mesheditor-scene-audio"};
    auto &r = f.R;
    const auto rate = DeviceSampleRate(r);
    f.Do(action::io::LoadGltf{Fixtures / "AudioModal/AudioModal.gltf"});
    f.Do(action::io::LoadGltf{SampleModels / "SimpleMorph/glTF/SimpleMorph.gltf"});
    const auto bodies = r.view<const ModalModes>();
    const auto morphs = r.view<const MorphWeightRange>();
    expect(fatal(!bodies.empty() && !morphs.empty()));
    const auto body = *bodies.begin(), object = *morphs.begin();
    const auto vertex = *GetMesh(r, r.get<const ObjectGeometry>(object).Entity).VertexAt(2);
    const auto seek = [&](double seconds) { f.Do(action::timeline::SetFrame{1. + seconds * r.get<const TimelineRange>(state::Document).Fps}); };
    const auto play = [&] {
        std::vector<float> out;
        RenderAudioOffline(r, out, 2);
        RenderAudioOffline(r, out, 5);
        return out;
    };

    // The vertex and the loop take different regions of the same Clip.
    std::vector<float> signal(rate + 4, .125f);
    signal[2] = .5f;
    signal[3] = -.25f;
    const auto file = f.Append(AddAudioPage(f).first, KindOf<Clip>);
    f.Do(action::nodes::TextParameterOf<&Clip::File>(file, WriteWav(dir.Path / "tap.wav", rate, signal)));
    f.Do(action::audio::EditClipRange{file, {1, rate + 2}});
    SampleClip clip{.Range = {1}, .Node = file, .Socket = f.Out(file)};
    f.Do(action::audio::AssignVertexSamples{{vertex}, std::make_unique<SampleClip>(clip), object});
    seek(0);
    f.Do(action::audio::StartExcite{vertex, object});
    const auto live = play();
    expect(live.front() != 0.f || live[1] != 0.f);
    expect(r.view<const AudioStrike>().empty());
    f.Do(UpdateOf<&Animations::Record>(state::Document, true));
    f.Do(action::audio::StartExcite{vertex, object, 0.});
    const auto contact = r.get<const ModalModes>(body).Vertices.front();
    for (const double time : {2., 2.001}) f.Do(action::audio::StartExcite{contact, body, time});
    f.Undo();
    f.Redo();
    seek(0);
    expect(play() == live);

    clip.Range.End = 4;
    const auto emitter = f.AddEmpty("Loop");
    const AudioEmitter loop{.Clip = clip, .Mode = SoundMode::LoopToEnd, .Start = 1.25, .End = 1.5, .Offset = 1. / rate, .Gain = 2., .Spatial = false};
    f.Do(action::audio::SetEmitter{emitter, std::make_unique<AudioEmitter>(loop)});
    seek(loop.Start);
    f.Do(action::animation::InsertKey{{emitter, animation::Target<&AudioEmitter::Gain>()}});
    const auto rendered = play();
    for (size_t i = 0; i < rendered.size(); ++i)
        expect(rendered[i] == loop.Gain * FullScalePressure * signal[2 + (i / OutputChannels + 1) % 3]);

    for (const auto suffix : {".usda", ".usdc", ".usdz"}) {
        const auto path = dir.Path / std::format("performance{}", suffix);
        const auto saved = usd::SaveStage(path, r, 1, 0);
        expect(fatal(saved.has_value())) << (saved ? "" : saved.error());
        const auto stage = usd::Open(path);
        expect(fatal(bool(stage)));
        const auto scene = usd::ReadScene(*stage);
        expect(fatal(bool(scene)));
        std::vector<const usd::SceneSound *> sounds;
        for (const auto &sound : scene->Sounds)
            if (sound.Emitter) sounds.push_back(&sound);
        std::ranges::sort(sounds, {}, [](const auto *s) { return s->Emitter->Start; });
        expect(fatal(sounds.size() == 3u)) << suffix;
        const auto &strike = *sounds[0]->Emitter, &repeat = *sounds[1]->Emitter, &modal = *sounds[2]->Emitter;
        expect(strike.Spatial && strike.Mode == SoundMode::OnceToEnd && strike.Start == 0. && strike.End == 1. && std::abs(strike.Offset - 2. / rate) < 1.e-10);
        const auto &tracks = scene->Nodes[sounds[0]->Node].Tracks;
        std::array<double, 3> point{};
        expect(tracks.size() == 1u && animation::SampleOperation(tracks.front(), 1., point) && point == std::array{1.5, 1.5, 0.});
        expect(!repeat.Spatial && repeat.Mode == loop.Mode && repeat.Start == loop.Start && repeat.End == loop.End && repeat.Gain == loop.Gain);
        expect(std::abs(repeat.Offset - loop.Offset) < 1.e-10);
        expect(modal.Spatial && modal.Start == 2.);
        if (path.extension() != ".usdz") {
            expect(std::ranges::equal(LoadClipMedia(repeat.Clip.File, rate).Read({}, true), std::span{signal}.subspan(2, 3)));
            expect(std::ranges::any_of(LoadClipMedia(modal.Clip.File, rate).Read({}, true), [](float v) { return v != 0.f; }));
        }
    }
}

// The audio graph plays the sum of the streams linked into its Audio Output node, with a full-scale sample at the monitor's 20 Pa.
void AudioPage(GraphFixture &f) {
    using action::nodes::TextParameterOf;
    constexpr float FullScale{20.f};
    const auto [graph, output] = AddAudioPage(f);
    f.Fails(action::nodes::AddAudioGraph{});
    f.Fails(DeleteNodes{graph, {output}});
    f.Fails(AddNode{graph, action::nodes::KindNode{KindOf<Join>}});

    const auto rate = DeviceSampleRate(f.R);
    const auto render = [&](uint32_t frames) {
        std::vector<float> mix;
        RenderAudioOffline(f.R, mix, frames);
        return mix;
    };
    const auto plays = [&](uint32_t frames, auto sample, float tolerance = 1e-4f) {
        const auto mix = render(frames);
        expect(fatal(mix.size() == size_t(frames) * OutputChannels));
        size_t i = 0;
        for (; i < mix.size(); ++i) {
            const float level = FullScale * sample(i / OutputChannels, i % OutputChannels);
            if (level == 0.f ? mix[i] != 0.f : !(std::abs(mix[i] - level) < tolerance)) break;
        }
        expect(i == mix.size()) << "first wrong sample" << i;
    };
    const auto silent = [&] { plays(AudioBlock, [](auto, auto) { return 0.f; }); };

    // A tone starts at a zero crossing and keeps its phase through a frequency change.
    const auto tone = f.Append(graph, KindOf<Tone>);
    silent();
    f.Do(Link{graph, tone, f.Out(tone), output, 0u});
    double phase = 0.;
    const auto sine = [&](float level, double hz, uint32_t frames) {
        const double advance = 2. * std::numbers::pi * hz / rate;
        plays(frames, [&](uint32_t i, auto) { return level * float(std::sin(phase + advance * i)); }, 1e-3f);
        phase += advance * frames;
    };
    sine(.25f, 220., 3u * AudioBlock);
    f.Do(UpdateOf<&Tone::Frequency>(tone, 880.f));
    f.Do(UpdateOf<&Tone::Level>(tone, .5f));
    sine(.5f, 880., AudioBlock);
    f.Do(UpdateOf<&AudioOutput::Level>(output, 0.f));
    silent();
    f.Do(UpdateOf<&AudioOutput::Level>(output, 1.f));

    // Compare the power of isolated noise with the same source passed through at zero Mix.
    const auto noise = f.Append(graph, KindOf<Noise>);
    const auto isolate = f.Append(graph, KindOf<IsolateVoice>, {From(0u, noise)});
    f.Do(Link{graph, isolate, f.Out(isolate), output, 0u, 1u});
    f.Do(DeleteNodes{graph, {tone}});
    const auto power = [&] {
        const auto mix = render(400u * AudioBlock);
        const auto settled = std::span{mix}.subspan(mix.size() / 2u);
        return std::inner_product(settled.begin(), settled.end(), settled.begin(), 0.) / double(settled.size());
    };
    const auto wet = power();
    f.Do(UpdateOf<&IsolateVoice::Mix>(isolate, 0.f));
    const auto dry = power();
    expect(!f.Fault(isolate) && dry > .5 && wet < .1 * dry) << wet << dry;
    f.Do(DeleteNodes{graph, {noise, isolate}});
    silent();
    if (!ml::ModelNodesBuilt) {
        // An effect without its model passes its input through.
        const auto source = f.Append(graph, KindOf<Tone>);
        const auto transfer = f.Append(graph, KindOf<TransferTimbre>, {From(0u, source)});
        f.Do(Link{graph, transfer, f.Out(transfer), output, 0u});
        phase = 0.;
        sine(.25f, 220., 3u * AudioBlock);
        expect(bool(f.Fault(transfer)));
        f.Do(DeleteNodes{graph, {source, transfer}});
        silent();
    }

    static const TestDir files{"mesheditor-audio-page"};
    std::vector<float> note(700u);
    for (uint32_t i = 0u; i < note.size(); ++i) note[i] = .4f * std::sin(.05f * float(i)) * std::exp(-.004f * float(i));
    // Render whole blocks because a setting reaches the program at a block's start.
    const auto file = f.Append(graph, KindOf<Clip>);
    f.Do(Link{graph, file, f.Out(file), output, 0u});
    silent();
    f.Do(TextParameterOf<&Clip::File>(file, WriteWav(files.Path / "note.wav", rate, note)));
    expect(!f.Fault(file));
    const uint32_t kept = 300u;
    const auto playback = [&](size_t length, float level, bool loop) {
        plays(8u * AudioBlock, [&](uint32_t i, auto) { return loop || i < length ? level * note[i % length] : 0.f; });
    };
    playback(note.size(), 1.f, false);
    f.Do(UpdateOf<&Clip::Loop>(file, true));
    playback(note.size(), 1.f, true);
    f.Do(action::audio::EditClipRange{file, {0, kept}});
    f.Do(UpdateOf<&Clip::Level>(file, .5f));
    playback(kept, .5f, true);
    const auto &audio = f.R.Resources.get<const AudioSamples>();
    const auto before = f.P->History.Present;
    action::Post(action::audio::SetPreview{file});
    f.P->Frame();
    expect(fatal(bool(audio.Live->Preview)));
    const auto &voice = audio.Live->Preview->Voice;
    expect(voice.Loop && voice.Clip.Range.Size() == kept && voice.Clip.Level == .5f);
    action::Post(action::audio::SetPreview{});
    action::Post(action::audio::Retrigger{file});
    f.P->Frame();
    expect(!audio.Live->Preview && f.P->History.Present == before);
    playback(kept, .5f, true);
    // A reader inherits duration, multiplies levels and controls its own looping.
    const auto reader = f.Append(graph, KindOf<Clip>, {Set<&Clip::Level>(2.f), From(ParameterSocket<&Clip::File>, file)});
    f.Do(Link{graph, reader, f.Out(reader), output, 0u, 1u});
    // The two clips sum until the reader ends and the source continues looping alone.
    plays(8u * AudioBlock, [&](uint32_t i, auto) { return (i < kept ? 1.5f : .5f) * note[i % kept]; });
    // The models that hear speech read the samples that play, at their own rate.
    expect(std::ranges::equal(ClipOutputs(f.R), std::array{ClipOutput{file, f.Out(file)}, ClipOutput{reader, f.Out(reader)}}));
    const auto heard = HeardSoundOf(f.R, ClipOutput{reader, f.Out(reader)});
    expect(!heard.Identity.empty() && std::abs(float(heard.Samples().size()) - float(kept) * ml::HearingRate / float(rate)) <= 1.f);
    expect(HeardSoundOf(f.R, files.Path / "missing.wav").Identity.empty() && HeardSoundOf(f.R, ClipOutput{}).Identity.empty());
    f.Do(action::nodes::Unlink{graph, output, 0u});
    // A file replaced on disk plays its new samples.
    std::vector<float> both;
    for (const float sample : note) both.insert(both.end(), {sample, -.5f * sample});
    f.Do(TextParameterOf<&Clip::File>(file, WriteWav(files.Path / "note.wav", rate, both, 2u)));
    plays(8u * AudioBlock, [&](uint32_t i, uint32_t c) { return i < kept ? both[2u * i + c] : 0.f; });
    // A clip cannot read itself through its links.
    f.Fails(Link{graph, reader, f.Out(reader), file, ParameterSocket<&Clip::File>});
    f.Do(TextParameterOf<&Clip::File>(file, files.Path / "missing.wav"));
    expect(f.Fault(file) == NodeFault::Parameter && !f.Fault(reader));
    silent();
}

#ifdef ML_MODELS
// Smoke tests: model outputs are not checked, and a model that is not installed fails its line.

template<auto M> NodeUpdate SetText(field::Type<M> value) {
    return [value](GraphFixture &f, state::Entity node) { f.Do(action::nodes::TextParameterOf<M>(node, value)); };
}

// Read the installed models folder before the tests hide it.
const std::string InstalledModels{ml::ModelsFolder().string()};
const auto HumanFixtures = Fixtures / "Human", FaceFixtures = Fixtures / "Face";
// Half a second of https://commons.wikimedia.org/wiki/File:TPowell_tricking.ogv (CC0)
const auto PersonVideo = Fixtures / "Video/Person.mp4";

// Run frames until done, or until no model has run for three seconds.
bool Await(GraphFixture &f, auto &&done) {
    for (uint32_t idle = 0u; idle < 300u && !done(); ++idle) {
        if (ComputingModelResults(f.R)) idle = 0u;
        const auto before = f.P->History.Present;
        f.P->Frame();
        if (f.P->History.Present != before) f.Audit();
        std::this_thread::sleep_for(std::chrono::milliseconds{10});
    }
    return done();
}
bool AwaitResult(GraphFixture &f, state::Entity node) {
    bool computing = false;
    const auto done = [&] {
        computing |= ComputingModelResults(f.R, std::array{node});
        return f.R.any_of<HeldResult, Inner<HeldResult>>(node) || f.Fault(node);
    };
    return Await(f, done) && computing && !f.Fault(node);
}

void ModelNodes(GraphFixture &f) {
    auto &r = f.R;
    f.Do(action::io::LoadGltf{BoxTextured});
    const ImageRead texture{SortedEntities(r.view<const Image>()).front(), true};
    const auto mesh = f.AddSourced(UvSquare(8)).first;
    const auto runs = [&](state::Entity graph, state::Entity node) {
        return Await(f, [&] { return OccurrenceImageOf(r, graph, std::array{node}) || OccurrenceTextOf(r, graph, std::array{node}) || f.Fault(node); }) && !f.Fault(node);
    };
    for (const auto &[op, prompt] : std::to_array<std::pair<std::string_view, std::string_view>>({{"image2depth", ""}, {"image2normal", ""}, {"image2points", ""}, {"image2metricdepth", ""}, {"denoise", ""}, {"cutout", ""}, {"upscale", ""}, {"text2image", "A red apple on a white table"}, {"edit", "Make it blue."}, {"image2mask", "person"}, {"text2text", "Name one fruit, in one word."}, {"image2text", ""}})) {
        const auto node = f.Append(mesh, op, prompt.empty() ? std::vector<NodeUpdate>{} : std::vector{Text("prompt", std::string{prompt})});
        if (!op.starts_with("text")) f.Do(OpInputOf(node, "in", texture));
        expect(runs(mesh, node)) << op;
    }
    const auto ball = f.AddMesh(primitive::IcoSphere{});
    const auto view = f.Append(ball, KindOf<MeshToImage>, {From(0u, f.Node(ball, 0u))});
    const auto follows = f.Append(ball, "text2image", {Text("prompt", "A glass ball"), From("depth", view)});
    const auto combines = f.Append(ball, "edit", {Text("prompt", "Put the pattern of image 2 on image 1."), From("in", follows), From("in2", texture)});
    for (const auto node : {follows, combines}) expect(runs(ball, node));
    const auto material = SortedEntities(r.view<const Material>()).front();
    f.Do(action::nodes::AddMaterialGraph{material});
    const auto picture = f.Append(material, "documentimage", {From("in", texture)});
    for (const auto builtin : {BuiltinSubgraphId::TextToMaterial, BuiltinSubgraphId::ImageToMaterial}) {
        f.Do(AddNode{material, action::nodes::BuiltinSubgraphNode{builtin}});
        const auto use = ActiveNodeOf(r, material);
        const auto ports = PortIds(r, use);
        if (builtin == BuiltinSubgraphId::TextToMaterial) f.Do(action::nodes::SetPortText{use, ports.front(), "Mossy cobblestones"});
        else f.Do(Link{material, picture, f.Out(picture), use, ports.front()});
        const std::array inputs{PbrInput::BaseColor, PbrInput::Metallic, PbrInput::Roughness, PbrInput::Normal, PbrInput::Displacement};
        for (size_t i = 0u; i < inputs.size(); ++i) f.Do(Link{material, use, ports[ports.size() - inputs.size() + i], SurfaceNodeOf(r, material), uint16_t(inputs[i])});
        const NodePath maps{use, NodesOf(*BuiltinSubgraph(builtin).Registry, BuiltinSubgraph(builtin).Entity).front()};
        const auto holds_maps = [&] {
            const auto *held = HeldOutputs(r, material, maps);
            return held && !held->Images.empty();
        };
        expect(Await(f, [&] { return holds_maps() || f.Fault(use); }) && !f.Fault(use)) << SubgraphNodeName(r, use);
    }
    for (const auto kind : {KindOf<MeshToQuads>, KindOf<MeshToParts>}) {
        const auto shape = f.AddMesh(primitive::IcoSphere{});
        const auto node = f.AppendShown(shape, kind);
        expect(AwaitResult(f, node));
    }
    // Mesh to Quads fails on a zero-area face: the node records the failed result and faults.
    const auto flat = f.AddSourced(MeshSource{.Data = MeshData{{{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {2.f, 0.f, 0.f}}, {{0u, 1u, 2u}}}}).first;
    const auto layout = f.AppendShown(flat, KindOf<MeshToQuads>);
    const auto fails = [&] { return Await(f, [&] { return f.Fault(layout) == NodeFault::Model; }); };
    expect(fails() && r.all_of<HeldResult>(layout) && r.get<const HeldResult>(layout).Path.empty());
    f.Do(action::nodes::RetryModelResults{{layout}});
    expect(!f.Fault(layout) && !r.all_of<HeldResult>(layout) && fails());
}

// A result posted before deletion or restore must not add a history step or restart the worker.
void CheckModelPosts(GraphFixture &f, state::Entity deleted = state::Null) {
    const auto &history = f.P->History;
    const auto before = history.Present;
    for (uint32_t frame = 0; frame < 3u; ++frame) f.P->Frame();
    f.Audit();
    expect(!ComputingModelResults(f.R));
    if (deleted == state::Null) expect(history.Present == before);
    else expect(!f.R.valid(deleted) && history.Nodes[history.Present.value()].Parent == before);
}

void WriteText(const std::filesystem::path &path, std::string_view text = "result") {
    std::filesystem::create_directories(path.parent_path());
    expect(File::WriteAtomic(path, std::as_bytes(std::span{text})).has_value());
}
// Stored results stand in for the models, whose installed files are empty.
void InstallEmpty(const std::filesystem::path &folder, std::initializer_list<const char *> names) {
    for (const auto *name : names) WriteText(folder / name);
    setenv("MESHML_NODES", folder.c_str(), 1);
}
std::filesystem::path MapsResult(std::string_view prompt) { return ModelResultName("text2material", std::format("0\ntrue\n{}", prompt), ".images"); }
auto LayoutResults(GraphFixture &f, state::Entity mesh) {
    return [identity = IdentityOf(FacedMeshOf(Mesh{f.Store(), f.Output(mesh)}))](uint32_t seed) { return ModelResultName("mesh2quads", identity + std::format("\n{}", seed), ".ply"); };
}
state::Entity AddMaterialPage(GraphFixture &f) {
    f.AddCube();
    f.Do(action::view::SetViewportShading{FirstViewport(f.R), ViewportShadingMode::MaterialPreview});
    const auto material = f.Created<Material>(action::object::AddMaterial{0u});
    f.Do(action::nodes::AddMaterialGraph{material});
    return material;
}

void RestoredRequests(GraphFixture &f) {
    static const TestDir files{"mesheditor-restored-requests"};
    auto &r = f.R;
    InstallEmpty(files.Path, {"mesh2quads.mlx", "mesh2quads.extraction", "text2text.gguf", "text2text.prompt", "text2image.mlx", "text2image.prompt", "text2image.vocab.gguf", "text2material.mlx", "text2material.vocab"});
    const auto mesh = f.AddMesh(primitive::Cube{});
    const auto paint = AddTextToTexture(f, mesh);
    const auto ports = PortIds(r, paint);
    const auto shape = f.AddMesh(primitive::Cube{});
    const auto quads = f.Append(shape, KindOf<MeshToQuads>);
    const auto layout = LayoutResults(f, shape);
    const auto page = AddAudioPage(f).first;
    const auto answer = f.Append(page, KindOf<TextToText>);
    const auto material = AddMaterialPage(f);
    const auto maps = f.Append(material, "text2material");
    ShowImage(f, material, maps, f.Out(maps));
    const auto holds = [&](state::Entity node, const std::filesystem::path &result) {
        return std::ranges::any_of(OccurrencesOf<HeldResult>(r), [&](const auto &held) { return held.first.front() == node && held.second.Path.filename() == result.filename(); });
    };
    auto &results = r.Resources.get<ModelResults>();
    // The mesh's depth is part of the name, so read it from the step's request, which undo drops.
    const auto painted_image = [&](const std::string &prompt) {
        DropRequests(results); // Requests start no model until the next commit.
        f.Do(action::nodes::SetPortText{paint, ports[1], prompt});
        const auto request = std::ranges::find_if(results.Requests, [&](const auto &made) { return made.Holder.front() == paint; });
        expect(fatal(request != results.Requests.end())) << prompt;
        const auto result = request->Result;
        f.Undo();
        return result;
    };
    // The later seeds and prompts replace ones that have a result.
    for (const uint32_t seed : {0u, 1u, 2u, 3u}) {
        const auto prompt = std::to_string(seed);
        const auto text = AnswerRequest("text2text", prompt, 0).Result;
        const auto restore = [&](state::Entity node, const std::filesystem::path &result, auto &&set) {
            // The result is there when the step requests it, so no model starts. Undo discards the posted step that sets it, or in later seeds the request.
            WriteText(result);
            set();
            if (seed < 2u && !results.Requests.empty()) f.P->Frame();
            f.Undo();
            std::filesystem::remove(result);
            f.Redo();
            CheckModelPosts(f);
            expect(!holds(node, result));
            WriteText(result);
            if (seed % 3u == 0u) f.Reopen(files.Path / "other");
            else f.AddCube();
            expect(Await(f, [&] { return holds(node, result); }));
            f.ValidateReplay();
            f.Undo();
            f.ValidateReplay();
            f.Redo();
        };
        restore(quads, layout(seed), [&] {
            if (seed == 0u) f.Route(shape, {f.Node(shape, 0u), quads});
            else f.Do(UpdateOf<&MeshToQuads::Seed>(quads, seed));
        });
        restore(answer, text, [&] { f.Do(action::nodes::TextParameterOf<&TextToText::Prompt>(answer, prompt)); });
        restore(paint, painted_image(prompt), [&] { f.Do(action::nodes::SetPortText{paint, ports[1], prompt}); });
        restore(maps, MapsResult(prompt), [&] { f.Do(OpInputOf(maps, "prompt", prompt)); });
    }
    // One op's text is the prompt of another.
    const auto writer = f.Append(mesh, "text2text", {Text("prompt", "said")});
    const auto told = painted_image("told"), kept = painted_image("kept");
    WriteText(AnswerRequest("text2text", "said", 0).Result, "told");
    WriteText(told);
    f.Do(Link{mesh, writer, f.Out(writer), paint, ports[1]});
    expect(Await(f, [&] { return holds(paint, told); }) && !f.Fault(writer));
    const auto picture = f.AddSourced(UvSquare(1)).first;
    // A result or failure posted for a node that the next step deletes adds no step and no error, and a new node takes it.
    const auto image = ModelResultName("text2image", "0\nkept", ".png");
    const auto replace = [&](const std::filesystem::path &result, auto &&add) {
        for (const bool fails : {false, true}) {
            if (fails) {
                std::filesystem::remove(result);
                results.Failed.push_back(result);
            } else WriteText(result);
            const auto node = add();
            if (!results.Requests.empty()) f.P->Frame();
            expect(results.Requests.empty() && !r.any_of<HeldResult, Inner<HeldResult>>(node)) << result.filename().string();
            action::Emit(DeleteNodes{GraphOf(r, node), {node}});
            CheckModelPosts(f, node);
            const auto again = add();
            expect(Await(f, [&] { return r.any_of<HeldResult, Inner<HeldResult>>(again); }) && holds(again, result) != fails && results.Jobs.empty()) << result.filename().string();
            f.Do(DeleteNodes{GraphOf(r, again), {again}});
        }
        results.Failed.clear();
    };
    replace(image, [&] {
        const auto node = f.Append(picture, "text2image", {Text("prompt", "kept")});
        OccurrenceImageOf(r, picture, std::array{node});
        return node;
    });
    replace(layout(9u), [&] {
        const auto node = f.Append(shape, KindOf<MeshToQuads>, {Set<&MeshToQuads::Seed>(9u)});
        f.Do(SetDisplay{shape, node});
        f.Do(Link{shape, f.Node(shape, 0u), f.Out(f.Node(shape, 0u)), node, 0u});
        return node;
    });
    replace(AnswerRequest("text2text", "kept", 0).Result, [&] { return f.Append(page, KindOf<TextToText>, {SetText<&TextToText::Prompt>("kept")}); });
    const auto painted = [&] {
        const auto node = AddTextToTexture(f, mesh);
        f.Do(action::nodes::SetPortText{node, PortIds(r, node)[1], "kept"});
        return node;
    };
    replace(kept, painted);
    // The copied nodes of a built-in subgraph keep the results its node held, so they request none.
    WriteText(kept);
    const auto used = painted();
    expect(Await(f, [&] { return holds(used, kept); }));
    const auto keeps = [&](auto action) {
        const auto held = [&] { return std::ranges::count_if(OccurrencesOf<HeldResult>(r), [&](const auto &held) { return held.second.Path.filename() == kept.filename(); }); };
        const auto before = held();
        f.Do(std::move(action));
        CheckModelPosts(f);
        expect(held() == before);
        f.Undo();
    };
    keeps(action::nodes::MakeUnique{used});
    keeps(action::nodes::Expand{used});
    // A file of the system's own volume cannot be cloned into the project, so this result is copied.
    const auto far = AnswerRequest("text2text", "far", 0).Result;
    std::filesystem::create_symlink("/System/Library/CoreServices/SystemVersion.plist", far);
    const auto copied = f.Append(page, KindOf<TextToText>, {SetText<&TextToText::Prompt>("far")});
    expect(Await(f, [&] { return holds(copied, far); }));
    expect(File::Read(HeldResultFile(r, std::array{copied})) == File::Read(far));
    f.ValidateReplay();
}

// Each use of a subgraph holds the results of its own inputs.
void ResultsPerUse(GraphFixture &f) {
    static const TestDir files{"mesheditor-results-per-use"};
    auto &r = f.R;
    InstallEmpty(files.Path, {"mesh2quads.mlx", "mesh2quads.extraction", "text2material.mlx", "text2material.vocab"});
    const auto holds = [&](const NodePath &path, const std::filesystem::path &result) {
        const auto *held = CookedOf<HeldResult>(r, path);
        return held && held->Path.filename() == result.filename();
    };
    const auto used = [&](state::Entity use) { return UserSubgraph(r.get<const SubgraphNode>(use).SubgraphId); };
    const auto count = [&] { return OccurrencesOf<HeldResult>(r).size(); };
    const auto edits = [&](state::Entity graph, std::array<state::Entity, 2> uses, const std::array<std::filesystem::path, 2> &names) {
        const auto [first, second] = uses;
        const auto subgraph = used(first), inside = NodesOf(r, subgraph).front();
        const auto keeps = [&] { return holds({first, inside}, names[0]) && holds({second, inside}, names[1]); };
        expect(Await(f, keeps));
        // The files are gone, so a request would start a model.
        for (const auto &name : names) std::filesystem::remove(name);
        const auto held = count();
        const auto step = [&](auto action, auto &&check) {
            f.Do(std::move(action));
            CheckModelPosts(f);
            expect(check());
        };
        step(action::nodes::DuplicateNodes{graph, {first}}, [&] { return keeps() && holds({ActiveNodeOf(r, graph), inside}, names[0]); });
        step(DeleteNodes{graph, {ActiveNodeOf(r, graph)}}, [&] { return keeps() && count() == held; });
        step(action::nodes::DuplicateNodes{subgraph, {inside}}, [&] {
            const auto copy = ActiveNodeOf(r, subgraph);
            return keeps() && holds({first, copy}, names[0]) && holds({second, copy}, names[1]);
        });
        step(DeleteNodes{subgraph, {ActiveNodeOf(r, subgraph)}}, [&] { return keeps() && count() == held; });
        step(action::nodes::MakeUnique{second}, [&] { return holds({first, inside}, names[0]) && holds({second, NodesOf(r, used(second)).front()}, names[1]) && count() == held; });
        step(action::nodes::Collapse{graph, {first}}, [&] { return holds({ActiveNodeOf(r, graph), first, inside}, names[0]) && count() == held; });
        step(action::nodes::Expand{ActiveNodeOf(r, graph)}, [&] { return holds({ActiveNodeOf(r, graph), inside}, names[0]) && count() == held; });
        step(action::nodes::Expand{ActiveNodeOf(r, graph)}, [&] { return holds({ActiveNodeOf(r, graph)}, names[0]) && count() == held; });
        f.ValidateReplay();
        f.Reopen(files.Path / "other");
        CheckModelPosts(f);
        expect(count() == held);
    };

    const auto material = AddMaterialPage(f);
    const std::array maps{MapsResult("one"), MapsResult("two")};
    for (const auto &name : maps) WriteText(name);
    const auto use_twice = [&](state::Entity graph, state::Entity node, uint16_t output, uint16_t input) {
        f.Do(action::nodes::Collapse{graph, {node}});
        const auto first = ActiveNodeOf(r, graph), subgraph = used(first);
        // The collapsed node has an output port already if another node read it.
        if (InterfaceOf(r, first)->Ports.empty()) f.Do(action::nodes::ExposeSocket{subgraph, node, output, {}});
        f.Do(action::nodes::ExposeSocket{subgraph, node, input, {}});
        f.Do(AddNode{graph, action::nodes::UserSubgraphNode{subgraph}});
        return std::array{first, ActiveNodeOf(r, graph)};
    };
    const auto op = f.Append(material, "text2material");
    const auto map_uses = use_twice(material, op, f.Out(op), f.OpSocket(op, "prompt"));
    for (const auto &[use, prompt, input] : {std::tuple{map_uses[0], "one", PbrInput::BaseColor}, {map_uses[1], "two", PbrInput::Emissive}}) {
        const auto ports = PortIds(r, use);
        f.Do(action::nodes::SetPortText{use, ports[1], prompt});
        ShowImage(f, material, use, ports[0], input);
    }
    edits(material, map_uses, maps);

    const auto mesh = f.AddMesh(primitive::Cube{});
    const auto source = f.Node(mesh, 0u);
    const auto layout = LayoutResults(f, mesh);
    const std::array layouts{layout(1u), layout(2u)};
    // The first is for the seed that a new use reads.
    for (const uint32_t seed : {0u, 1u, 2u}) WriteText(layout(seed));
    const auto quads = f.Append(mesh, KindOf<MeshToQuads>, {From(0u, source)});
    const auto quad_uses = use_twice(mesh, quads, f.Out(quads), ParameterSocket<&MeshToQuads::Seed>);
    const auto join = f.Append(mesh, KindOf<Join>);
    for (uint32_t i = 0u; i < 2u; ++i) {
        const auto use = quad_uses[i];
        for (const auto &port : std::vector{InterfaceOf(r, use)->Ports}) {
            if (port.Direction == SocketDirection::Out) f.Do(Link{mesh, use, port.Id, join, 0u});
            else if (ReadsDefault(port)) f.Do(action::nodes::SetPortValue{use, port.Id, {i + 1u}});
            else f.Do(Link{mesh, source, f.Out(source), use, port.Id});
        }
    }
    f.Do(SetDisplay{mesh, join});
    edits(mesh, quad_uses, layouts);
}

void ModelScenes(GraphFixture &f) {
    const auto mesh = f.AddSourced(UvSquare(8)).first;
    const auto uv = f.Append(mesh, "texcoord");
    const auto center = f.Append(mesh, "subtract", {From("in1", uv), Literal("in2", vec2{.5f, .5f})});
    const auto distance = f.Append(mesh, "magnitude", {From("in", center)});
    const auto images = BakeEach(f, mesh, std::array{distance, center}, 128u, 72u);
    const auto made = [&](state::Entity scene, size_t count) {
        f.Route(mesh, {scene});
        for (const auto image : std::span{images}.first(count)) f.Do(Link{mesh, image, f.Out(image), scene, 0u});
        expect(AwaitResult(f, scene));
    };
    for (const bool metres : {false, true}) made(f.Append(mesh, KindOf<ImagesToScene>, {Set<&ImagesToScene::Metres>(metres)}), metres ? 1u : images.size());
    made(f.Append(mesh, KindOf<ImageToSplats>), 1u);
    made(f.Append(mesh, KindOf<ImagesToSplats>), images.size());
}

void ModelAudioNodes(GraphFixture &f) {
    static const TestDir files{"mesheditor-model-audio-nodes"};
    auto &r = f.R;
    const auto [graph, output] = AddAudioPage(f);
    const auto rate = DeviceSampleRate(r);
    std::vector<float> tone(rate);
    for (uint32_t i = 0u; i < rate; ++i) tone[i] = .4f * std::sin(.05f * float(i)) * std::exp(-3.f * float(i) / float(rate));
    std::vector<float> played;
    const auto runs = [&](uint16_t kind, const std::vector<NodeUpdate> &updates) {
        const auto node = f.Append(graph, kind, updates);
        f.Do(Link{graph, node, f.Out(node), output, 0u});
        RenderAudioOffline(r, played, AudioBlock);
        const bool ran = !TakesModelResult(r, node) || AwaitResult(f, node);
        RenderAudioOffline(r, played, 2u * rate);
        expect(ran && !FaultAt(r, std::array{node})) << kind;
        f.Do(action::nodes::Unlink{graph, output, 0u});
        return node;
    };
    const auto stems = runs(KindOf<SeparateStems>, {SetText<&SeparateStems::File>(WriteWav(files.Path / "tone.wav", rate, tone))});
    runs(KindOf<Distort>, {From(0u, stems, 3u)});
    const auto transfer = runs(KindOf<TransferTimbre>, {From(0u, stems, 3u)});
    f.Do(Link{graph, transfer, f.Out(transfer), output, 0u});
    RenderAudioOffline(r, played, rate);
    f.Do(UpdateOf<&TransferTimbre::Timbre>(transfer, Timbre::AudiobookSpeaker));
    RenderAudioOffline(r, played, 2u * rate);
    f.P->Frame();
    expect(!FaultAt(r, std::array{transfer}));
    f.Do(action::nodes::Unlink{graph, output, 0u});
    runs(KindOf<TextToMusicStream>, {SetText<&TextToMusicStream::Prompt>("Warm electric piano"), From(ParameterSocket<&TextToMusicStream::File>, stems)});
    runs(KindOf<TextToMusic>, {Set<&TextToMusic::Seconds>(10.f), SetText<&TextToMusic::Description>("A slow solo piano melody")});
    runs(KindOf<TextToSoundEffect>, {Set<&TextToSoundEffect::Seconds>(1.f), SetText<&TextToSoundEffect::Description>("A heavy wooden door slams shut")});
    const auto speech = runs(KindOf<TextToSpeech>, {SetText<&TextToSpeech::Text>("Hello there.")});
    runs(KindOf<TextToSpeech>, {SetText<&TextToSpeech::Text>("Hello again."), From(ParameterSocket<&TextToSpeech::VoiceClip>, speech)});
    runs(KindOf<ConvertVoice>, {From(ParameterSocket<&ConvertVoice::Speech>, speech), From(ParameterSocket<&ConvertVoice::Voice>, stems, 3u)});
    const auto clip = f.Append(graph, KindOf<Clip>, {From(ParameterSocket<&Clip::File>, speech)});
    const auto heard = f.Append(graph, KindOf<SpeechToText>, {From(ParameterSocket<&SpeechToText::File>, clip)});
    const auto answer = f.Append(graph, KindOf<TextToText>, {SetText<&TextToText::Prompt>("Say hello in three words."), From(ParameterSocket<&TextToText::Context>, heard)});
    runs(KindOf<TextToSpeech>, {From(ParameterSocket<&TextToSpeech::Text>, answer)});
    expect(!f.Fault(heard) && !f.Fault(answer));
}

void ModelImports(GraphFixture &f) {
    f.Do(action::io::Load{HumanFixtures / "Human.png"});
    expect(Await(f, [&] { return std::ranges::any_of(f.R.view<const Inner<HeldResult>>().each(), [](const auto &entry) { return std::get<1>(entry).Values.size() == 2u; }); }));
    expect(AwaitResult(f, f.Created<GraphNode>(action::io::Load{.Path = HumanFixtures / "Human.png", .Splats = true}, [](const GraphNode &node) { return node.Kind == KindOf<ImageToSplats>; })));
}

void ModelCommands(GraphFixture &f) {
    auto &r = f.R;
    f.Do(action::io::LoadGltf{HumanFixtures / "Human.glb"});
    const auto rigged = [&](state::Entity other) {
        const auto objects = SortedEntities(r.view<const ObjectGeometry>());
        const auto found = std::ranges::find_if(objects, [&](state::Entity e) { return e != other && CanRig(r, e); });
        expect(fatal(found != objects.end()));
        return *found;
    };
    const auto steps = [&](bool requested) {
        const auto before = f.P->History.Present;
        expect(requested && Await(f, [&] { return f.P->History.Present != before; }));
    };
    const auto object = rigged(state::Null);
    f.Do(action::object::PaintFromImage{object, HumanFixtures / "Human.png"});
    // The image is a document texture, which loads over several frames before the node reads it.
    const auto painted = SortedEntities(r.view<const MeshToTexture, const GraphNode>());
    expect(fatal(painted.size() == 1u));
    expect(AwaitResult(f, painted.front()));
    steps(RequestRig(r, object));
    steps(RequestMotion(r, object, "A person walks forward", 2.f, 0u));
    steps(RequestVideoMotion(r, object, PersonVideo, {}));
    f.Image();
    const auto map = ReadbackViewportDepth(r, FirstViewport(r));
    expect(fatal(map.has_value()));
    steps(RequestViewImage(r, map->Nearness, map->Extent, "A bronze statue", 0u));
    const auto armature = r.get<const ArmatureModifier>(object).ArmatureObjectEntity;
    f.Do(action::io::LoadGltf{HumanFixtures / "Human.glb"});
    const auto second = rigged(object);
    f.Do(UpdateOf<&Transform::P>(second, vec3{.02f, .01f, 0.f}));
    // Deleting the object or armature before a stored result is applied drops the result or failure, with no step of its own and no error.
    auto &results = r.Resources.get<ModelResults>();
    const auto drops = [&](auto &&request, state::Entity deleted, const char *name) {
        for (const auto [posted, fails] : {std::pair{true, false}, std::pair{false, false}, std::pair{false, true}}) {
            expect(fatal(request() && results.Requests.size() == 1u)) << name;
            const auto result = results.Requests.front().Result;
            expect(fatal(std::filesystem::exists(result))) << name;
            if (fails) results.Failed.push_back(result);
            if (posted) f.P->Frame();
            expect(results.Requests.empty() == posted) << name;
            action::Emit(action::nodes::DeleteItems{{deleted}});
            CheckModelPosts(f, deleted);
            expect(std::filesystem::exists(result)) << name;
            results.Failed.clear();
            f.Undo();
        }
    };
    const auto skins = [&] { return RequestRig(r, second, armature); };
    // A command chosen again computes a result that failed.
    expect(fatal(skins()));
    const auto retried = results.Requests.front().Result;
    results.Failed.push_back(retried);
    results.Requests.clear();
    steps(skins());
    expect(!std::ranges::contains(results.Failed, retried));
    f.Undo();
    drops([&] { return RequestRig(r, second); }, second, "Rig");
    drops(skins, second, "Skin to Armature, mesh deleted");
    drops(skins, armature, "Skin to Armature, armature deleted");
    drops([&] { return RequestMotion(r, object, "A person walks forward", 2.f, 0u); }, armature, "Animate");
    // An imported armature takes a motion on its own bones, and a quadruped's takes none.
    const auto imported = [&](const char *sample) {
        return f.Created<ArmatureObject>(action::io::LoadGltf{SampleModels / sample / "glTF-Binary" / std::format("{}.glb", sample)});
    };
    steps(RequestMotion(r, imported("CesiumMan"), "A person walks forward", 2.f, 0u));
    auto &errors = r.Resources.get<action::Errors>().Messages;
    expect(RequestMotion(r, imported("Fox"), "A person walks forward", 2.f, 0u) && Await(f, [&] { return !errors.empty(); }));
    errors.clear();
    // A head and its teeth take one animation.
    f.Do(action::io::LoadGltf{FaceFixtures / "Face.glb"});
    const auto faces = FacesIn(r, SortedEntities(r.view<const ObjectGeometry>()));
    expect(fatal(faces.size() == 2u));
    const auto speaks = [&](std::span<const state::Entity> objects) { return RequestFace(r, objects, HeardSoundOf(r, FaceFixtures / "Speech.wav"), {.Emotion = ml::FaceEmotion::Joy}, "Speech"); };
    steps(speaks(faces));
    drops([&] { return speaks({&faces.front(), 1u}); }, faces.front(), "Animate Face");
}
#endif

} // namespace

void TestGraphs() {
    GraphFixture f, other;
#ifdef ML_MODELS
    // Define the model tests first so that sharded processes start the longest tests immediately.
    const auto smoke = [&f](const char *name, void (&script)(GraphFixture &)) {
        boost::ut::test(name) = [&f, name, &script] {
            const TestDir dir{std::format("/tmp/mesheditor-scratch/{}", name).c_str()}, results{std::format("mesheditor-results-{}", name).c_str()};
            setenv("MESHML_RESULTS", results.Path.c_str(), 1);
            setenv("MESHML_NODES", InstalledModels.c_str(), 1);
            f.Begin(dir.Path);
            script(f);
            HideModels();
        };
    };
    smoke("ModelNodes", ModelNodes);
    smoke("RestoredRequests", RestoredRequests);
    smoke("ResultsPerUse", ResultsPerUse);
    smoke("ModelScenes", ModelScenes);
    smoke("ModelAudioNodes", ModelAudioNodes);
    smoke("ModelImports", ModelImports);
    smoke("ModelCommands", ModelCommands);
#endif
    OperatorKinds(f, other);
    for (const auto &row : DataGraphs) {
        Survives(f, other, row.Name, [&row](GraphFixture &f) {
            const auto built = Build(f, row.Description);
            const auto faces = [](GraphFixture &f, state::Entity mesh, std::optional<uint32_t> expected) {
                if (!expected) return;
                const auto count = Mesh{f.Store(), f.Output(mesh)}.FaceCount();
                expect(count == *expected) << "faces" << count;
            };
            GraphCase graph{built.Mesh, [&row, built, faces](GraphFixture &f) { if (row.Oracle) row.Oracle(f, built); faces(f, built.Mesh, row.Faces); }};
            if (row.Edit) graph.Edit = [&row, faces](GraphFixture &f, state::Entity mesh) { row.Edit(f, mesh); faces(f, mesh, row.EditedFaces); };
            return graph;
        });
        if (row.Called) Scenario(f, other, std::format("{}Called", row.Name), [&row](GraphFixture &f) { CalledEqualsStored(f, row); });
        Scenario(f, other, std::format("{}Shared", row.Name), [&row](GraphFixture &f) { SharedSubgraph(f, row); });
    }
    boost::ut::test("DomainConversions") = [&f] {
        const TestDir dir{"/tmp/mesheditor-scratch/DomainConversions"};
        f.Begin(dir.Path);
        DomainConversions(f);
    };
    for (const auto &row : ConvertedLinks) Scenario(f, other, std::string{row.Name}, [&row](GraphFixture &f) { AutomaticEqualsExplicit(f, row); });
    Scenario(f, other, "StoredFields", StoredFields);
    Scenario(f, other, "DeleteImages", DeleteImages);
    for (const auto &row : ImageRows) Scenario(f, other, std::string{row.Name}, [&row](GraphFixture &f) { CheckImage(f, row); });
    for (const auto &row : ViewRows) Scenario(f, other, std::string{row.Name}, [&row](GraphFixture &f) { CheckView(f, row); });
    Scenario(f, other, "ViewDepth", CheckViewDepth);
    Scenario(f, other, "PhotoFieldOfView", PhotoFieldOfView);
    Scenario(f, other, "AudioPage", AudioPage);
    Scenario(f, other, "SceneAudio", SceneAudio);
    for (const auto &row : TimedGraphs) Scenario(f, other, std::string{row.Name}, [&row](GraphFixture &f) { Timed(f, row); });
    Scenario(f, other, "TimeCollider", [](GraphFixture &f) { TimeCollider(f, TimeMoves); });
    Scenario(f, other, "UntimedCollider", [](GraphFixture &f) { TimeCollider(f, DoubledPositions); });
    Scenario(f, other, "MotionBlurKeepsPendingWork", MotionBlurKeepsPendingWork);
    Scenario(f, other, "ExportVolumes", ExportVolumes);
    for (const auto &row : BuiltGraphs) Survives(f, other, row.Name, row.Build);
    TestOperators(f, other);
    SubgraphInstances(f, other);
    Scenario(f, other, "NestedPlacements", NestedPlacements);
    Scenario(f, other, "InstancedPlacements", InstancedPlacements);
    Scenario(f, other, "HistoryPanelEdit", HistoryPanelEdit);
    Scenario(f, other, "ViewportSelection", ViewportSelection);
    boost::ut::test("BeginKeepsStates") = [&f] {
        const TestDir dir{"/tmp/mesheditor-scratch/BeginKeepsStates"}, next{"/tmp/mesheditor-scratch/BeginKeepsStates-next"};
        f.Begin(dir.Path);
        BeginKeepsStates(f, next.Path);
    };
    boost::ut::test("CopiedGraphLacksVoxels") = [&f, &other] {
        const TestDir dir{"/tmp/mesheditor-scratch/CopiedGraphLacksVoxels"}, next{"/tmp/mesheditor-scratch/CopiedGraphLacksVoxels-next"};
        f.Begin(dir.Path);
        CopiedGraphLacksVoxels(f, other, next.Path);
    };
    Scenario(f, other, "GestureLodRepair", GestureLodRepair);
    Scenario(f, other, "GestureOnNewRecord", GestureOnNewRecord);
    for (const auto &row : JoinDragRows) Scenario(f, other, std::string{row.Name}, [&row](GraphFixture &f) { JoinDrags(f, row); });
    Scenario(f, other, "LinkedSkinPoses", LinkedSkinPoses);
    Scenario(f, other, "ContextualSubgraph", ContextualSubgraph);
    Scenario(f, other, "PortText", PortText);
    Scenario(f, other, "DuplicateSkipsParts", DuplicateSkipsParts);
}
