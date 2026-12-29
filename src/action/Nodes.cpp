#include "action/Nodes.h"
#include "TransformMath.h"
#include "action/Dispatch.h"
#include "action/Errors.h"
#include "action/Object.h"
#include "graph/AudioGraphs.h"
#include "graph/Cook.h"
#include "graph/GeometryCache.h"
#include "graph/ModelResults.h"
#include "graph/NodeView.h"
#include "graph/OpNodes.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshStore.h"
#include "object/ObjectOps.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "selection/SelectionComponents.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewportEvents.h"

namespace action::nodes {
namespace {
using namespace graph;

InlineSelection MeshSelection(const state::Registry &r, state::Entity mesh_entity) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto id = *DrawnStoreId(r, mesh_entity);
    InlineSelection selection{.Domain = r.get<const EditMode>(state::Document).Value};
    const auto *plan = r.try_get<const CookPlan>(mesh_entity);
    const auto *reads = r.try_get<const TimeReads>(mesh_entity);
    if (plan && reads && !CacheNodes(*reads, *plan).empty()) {
        const auto shape = meshes.Points(id);
        if (shape && shape->Ids && selection.Domain == Element::Vertex) {
            const auto ids = shape.Ids();
            meshes.GetSelectedElements(id, Element::Vertex).ForEach([&](uint32_t v) { selection.PointIds.push_back(std::bit_cast<int64_t>(ids[v])); });
            std::ranges::sort(selection.PointIds);
            return selection;
        }
        selection.CacheDomain = CacheDomainHash(meshes, id, selection.Domain);
    }
    for (const auto [element, captured] : {std::pair{Element::Vertex, &selection.Vertices}, std::pair{Element::Edge, &selection.Edges}, std::pair{Element::Face, &selection.Faces}}) {
        const auto selected = meshes.GetSelectedElements(id, element);
        std::vector<SelectedBlock> blocks;
        selected.ForEachBlock([&](uint32_t block, uint32_t) {
            SelectionBlock words;
            std::ranges::copy(selected.Bits.subspan(block * MeshElementBlockWords, MeshElementBlockWords), words.begin());
            blocks.push_back({block, words});
        });
        *captured = CompactSelection(std::move(blocks));
    }
    return selection;
}
void CaptureSelection(state::Registry &r, state::Entity node, state::Entity mesh_entity) {
    r.emplace_or_replace<InlineSelection>(node, MeshSelection(r, mesh_entity));
    const auto *active = r.try_get<const MeshActiveElement>(mesh_entity);
    const auto reference = active && r.get<const EditMode>(state::Document).Value == Element::Vertex ? active->Handle : InvalidOffset;
    VisitKind(r.get<const GraphNode>(node).Kind, [&]<typename K> {
        if constexpr (requires { &K::Reference; }) r.patch<K>(node, [&](K &p) { p.Reference = reference; });
    });
}

void CaptureUseSelection(state::Registry &r, state::Entity use, uint16_t port, state::Entity mesh_entity) {
    r.patch<SubgraphNode>(use, [&](SubgraphNode &s) {
        auto found = std::ranges::lower_bound(s.Ports, port, {}, &SubgraphNodePort::PortId);
        if (found == s.Ports.end() || found->PortId != port) found = s.Ports.insert(found, {.PortId = port});
        found->Selection = MeshSelection(r, mesh_entity);
    });
}

// Resolve the occurrence path to a registry and graph, returning the mesh for an empty path or none for an invalid path.
std::optional<SubgraphRef> GraphAt(const state::Registry &r, state::Entity mesh_entity, std::span<const state::Entity> path) {
    SubgraphRef at{&r, mesh_entity};
    for (const auto use : path) {
        const auto *record = at.Registry->valid(use) ? at.Registry->try_get<const GraphNode>(use) : nullptr;
        if (!record || record->Graph != at.Entity || !at.Registry->all_of<SubgraphNode>(use)) return {};
        at = SubgraphOf(*at.Registry, use);
    }
    return at;
}
// Return null for invalid paths and built-in subgraphs.
state::Entity GraphAlong(const state::Registry &r, state::Entity mesh_entity, std::span<const state::Entity> path) {
    const auto at = GraphAt(r, mesh_entity, path);
    return at && at->Registry == &r ? at->Entity : state::Null;
}

bool HandleWritable(const state::Registry &r, std::span<const state::Entity> path, state::Entity node, HandleParameter parameter) {
    const auto *record = r.try_get<const GraphNode>(node);
    if (!record || r.all_of<NodeBypassed>(node) || uint8_t(parameter) >= HandleSpecs.size()) return false;
    const auto &spec = HandleSpecs[uint8_t(parameter)];
    if (record->Kind != spec.Kind) return false;
    const auto sockets = KindSockets(record->Kind);
    for (uint32_t socket = 0; socket < InputCount[record->Kind]; ++socket) {
        if (!spec.Reads(sockets[socket])) continue;
        const auto input = ResolveSocket(r, {path.begin(), path.end()}, InputOf(r, node, uint16_t(socket)), true);
        if (input.Source.FromNode != state::Null || input.Constant) return false;
    }
    return true;
}

const LinkMap Unlinked = [](SocketLink) { return SocketLink{}; };

bool Cyclic(const CookPlan &plan) { return plan.Order.size() != plan.Nodes.size(); }
// Check cycle freedom in the edited graph and every mesh using it.
std::vector<state::Entity> PlanOwners(const state::Registry &r, state::Entity graph) {
    auto planned = MeshesUsing(r, graph);
    if (!std::ranges::contains(planned, graph)) planned.push_back(graph);
    return planned;
}
std::optional<uint16_t> DisplayedSocket(const state::Registry &r, state::Entity node, std::optional<uint16_t> port) {
    const auto socket = port ? port : ResultSocket(r, node);
    if (!socket) return {};
    const auto descriptor = SocketOf(r, node, *socket);
    return descriptor.Direction == SocketDirection::Out && (descriptor.Types & ResultTypes) ? socket : std::nullopt;
}
bool IsNodeOf(const state::Registry &r, state::Entity graph, state::Entity node) {
    const auto *record = r.valid(node) ? r.try_get<const GraphNode>(node) : nullptr;
    return record && record->Graph == graph;
}
bool ListsNodes(const state::Registry &r, state::Entity graph, std::span<const state::Entity> nodes) {
    if (!std::ranges::all_of(nodes, [&](state::Entity node) { return IsNodeOf(r, graph, node); })) return false;
    std::vector<state::Entity> sorted{nodes.begin(), nodes.end()};
    std::ranges::sort(sorted);
    return std::ranges::adjacent_find(sorted) == sorted.end();
}
std::vector<state::Entity> SelectedNodes(const state::Registry &r, state::Entity graph) {
    std::vector<state::Entity> selected;
    if (const auto *active = r.try_get<const GraphActive>(graph))
        for (const auto node : active->Selection)
            if (IsNodeOf(r, graph, node)) selected.push_back(node);
    return selected;
}
void Select(state::Registry &r, state::Entity graph, std::span<const state::Entity> nodes, state::Entity active) {
    GraphActive selection{active, {nodes.begin(), nodes.end()}};
    std::ranges::sort(selection.Selection);
    r.emplace_or_replace<GraphActive>(graph, std::move(selection));
}

std::optional<uint16_t> PrimaryInput(uint16_t kind) {
    if (!ResultSocket(kind)) return {};
    const auto sockets = KindSockets(kind);
    for (uint16_t s = 0; s < InputCount[kind]; ++s)
        if (sockets[s].Types & ResultTypes) return s;
    return {};
}

// Follow the primary display input through nested ports to the document socket.
std::optional<NodePath> OnDisplayPath(const state::Registry &r, const GeometryGraph &graph, state::Entity node, uint16_t socket) {
    auto path = graph.DisplayPath;
    auto display = DisplayLink(r, graph);
    std::vector<std::pair<NodePath, SocketLink>> visited;
    while (display.FromNode != state::Null) {
        if (std::ranges::any_of(visited, [&](const auto &v) { return v.second == display && v.first == path; })) return {};
        visited.emplace_back(path, display);
        const auto &at = RegistryAt(r, path);
        const bool own = &at == &r;
        const auto from = display.FromNode;
        if (at.all_of<Subgraph>(from)) {
            if (path.empty()) return {};
            const auto use = path.back();
            path.pop_back();
            const auto &outer = RegistryAt(r, path);
            if (&outer == &r && use == node && display.FromSocket == socket) return path;
            display = InputOf(outer, use, display.FromSocket);
        } else if (at.all_of<SubgraphNode>(from) && at.all_of<NodeBypassed>(from)) {
            const auto input = SubgraphBypassInput(at, from, display.FromSocket);
            if (!input) return {};
            if (own && from == node && *input == socket) return path;
            display = InputOf(at, from, *input);
        } else if (at.all_of<SubgraphNode>(from)) {
            const auto subgraph = SubgraphOf(at, from);
            const auto *port = PortOf(at, from, display.FromSocket);
            if (!port) return {};
            path.push_back(from);
            if (subgraph.Registry == &r && subgraph.Entity == node && display.FromSocket == socket) return path;
            display = port->Source();
        } else {
            const auto input = PrimaryInput(at.get<const GraphNode>(from).Kind);
            if (!input) return {};
            if (own && from == node && *input == socket) return path;
            display = InputOf(at, from, *input);
        }
    }
    return {};
}

// Follow the new consumer chain through output ports to its last displayed node.
std::optional<std::pair<NodePath, SocketLink>> ExtendedDisplay(const state::Registry &r, const GeometryGraph &graph, const CookPlan &plan, const SocketEdit &edit) {
    const auto display = ResolveSocket(r, graph.DisplayPath, DisplayLink(r, graph), false);
    if (display.Source.FromNode == state::Null || OnDisplayPath(r, graph, edit.Node, edit.Socket)) return {};
    auto shown_path = display.Path;
    shown_path.push_back(display.Source.FromNode);
    const auto shown = IndexOf(plan, shown_path);
    if (shown == NoNode) return {};
    const auto count = uint32_t(plan.Nodes.size());
    std::vector<uint32_t> next(count, NoNode);
    uint32_t start = NoNode;
    for (uint32_t n = 0; n < count; ++n) {
        const auto input = plan.Nodes[n].Kind == KindOf<SubgraphNode> ? std::nullopt : PrimaryInput(plan.Nodes[n].Kind);
        if (!input) continue;
        const auto link = plan.Inputs[plan.InputFirst[n] + *input];
        if (link.FromNode == NoNode) continue;
        if (ResultSocket(plan.Nodes[link.FromNode].Kind) != link.FromSocket) continue;
        auto &reader = next[link.FromNode];
        reader = reader == NoNode ? n : count;
        if (link.FromNode != shown || link.FromSocket != display.Source.FromSocket) continue;
        NodePath path{std::from_range, PathOf(plan, n)};
        path.pop_back();
        const auto before = ResolveSocket(r, path, InputOf(Authored(r, plan.Nodes[n]), plan.Nodes[n].Entity, *input), false);
        if (before.Path != display.Path || before.Source != display.Source) start = start == NoNode ? n : count;
    }
    if (start >= count) return {};
    while (next[start] < count) start = next[start];
    NodePath path{std::from_range, PathOf(plan, start)};
    path.pop_back();
    SocketLink output{plan.Nodes[start].Entity, *ResultSocket(plan.Nodes[start].Kind)};
    const auto result_path = path;
    const auto result = output;
    while (!path.empty()) {
        const auto use = path.back();
        auto outer = path;
        outer.pop_back();
        const auto &at = RegistryAt(r, outer);
        std::optional<uint16_t> port;
        for (const auto &p : InterfaceOf(at, use)->Ports) {
            if (p.Direction != SocketDirection::Out) continue;
            const auto resolved = ResolveSocket(r, outer, {use, p.Id}, false, &edit);
            if (resolved.Path != result_path || resolved.Source != result) continue;
            if (port) return std::pair{path, output};
            port = p.Id;
        }
        if (!port) break;
        output = {use, *port};
        path = std::move(outer);
    }
    return std::pair{path, output};
}

SetDisplay DisplayOf(state::Entity mesh_entity, const NodePath &path, SocketLink link, const state::Registry &at) {
    return {mesh_entity, link.FromNode, link.FromNode != state::Null && at.all_of<SubgraphNode>(link.FromNode) ? std::optional{link.FromSocket} : std::nullopt, path};
}
} // namespace

bool IsAudio(const NodeSpec &node) {
    const auto *kind = std::get_if<KindNode>(&node);
    return kind && kind->Kind < KindCount && KindSpecs[kind->Kind].Group == KindGroup::Audio;
}

bool IsOps(const state::Registry &r, const NodeSpec &node) {
    return std::visit(
        overloaded{
            [](const KindNode &spec) { return spec.Kind == KindOf<SubgraphNode>; },
            [](const OpNode &) { return true; },
            // AddNode reports a missing subgraph.
            [&](const UserSubgraphNode &spec) { return !IsNodeGraph(r, spec.SubgraphEntity) || HoldsOnlyOps({&r, spec.SubgraphEntity}); },
            [](const BuiltinSubgraphNode &spec) { return size_t(spec.SubgraphId) >= BuiltinSubgraphCount || HoldsOnlyOps(BuiltinSubgraph(spec.SubgraphId)); },
        },
        node
    );
}

void Apply(state::Registry &r, const Action &action) {
    const auto graph_of = [&](state::Entity graph) {
        if (!IsNodeGraph(r, graph)) Fail(r, "The graph is not a geometry graph, a subgraph, a material's graph or the audio graph");
        return IsNodeGraph(r, graph);
    };
    // A user-edited material graph replaces any display-only color preview.
    const auto author_material = [&](state::Entity graph) {
        if (const auto *m = r.try_get<const Material>(graph); m && GetMaterials(r)[m->Index].DisplayFallback)
            r.Resources.get<MaterialRecords>().GetMutableSpan<PBRMaterial>({m->Index, 1}).front().DisplayFallback = 0;
    };
    // Reject removal of a material's Surface node or the audio graph's Audio Output node.
    const auto holds_sink = [&](std::span<const state::Entity> nodes) {
        if (std::ranges::none_of(nodes, [&](state::Entity node) { return r.get<const GraphNode>(node).Kind == KindOf<Surface> || r.get<const GraphNode>(node).Kind == KindOf<AudioOutput>; })) return false;
        Fail(r, "A material's graph keeps its Surface node, and the audio graph its Audio Output node");
        return true;
    };
    const auto kind_of = [&](state::Entity node) { return r.get<const GraphNode>(node).Kind; };
    std::visit(
        overloaded{
            [&](const AddNode &a) {
                if (!graph_of(a.Graph)) return;
                if (IsAudio(a.Node) != r.all_of<AudioGraph>(a.Graph)) return Fail(r, "The audio graph holds audio nodes, and no other graph does");
                if (TakesOnlyOps(r, a.Graph) && !IsOps(r, a.Node)) return Fail(r, "A material's graph and the subgraphs it uses hold only ops and subgraphs of ops");
                const auto fail = [&](std::string message) {
                    Fail(r, std::move(message));
                    return state::Null;
                };
                const auto node = std::visit(
                    overloaded{
                        [&](const KindNode &spec) {
                            if (spec.Kind >= KindCount) return fail("Unknown node kind");
                            bool added = false, operable = !spec.Operation;
                            VisitKind(spec.Kind, [&]<typename K> {
                                added = Kind<K>.Added || std::same_as<K, DefineShape>;
                                if constexpr (Operated<K>) operable |= spec.Operation && std::ranges::contains(field::EnumValues<decltype(K::Operation)>, decltype(K::Operation)(*spec.Operation));
                            });
                            if (!added) return fail("Add an op node by its MaterialX node, a Surface node with a material's graph, and an Audio Output node with the audio graph");
                            if (!operable) return fail("Operation is not one of the node kind's operations");
                            if (spec.Kind == KindOf<SubgraphNode>) return CreateSubgraphNode(r, a.Graph, CreateSubgraph(r, "Subgraph"));
                            const auto created = CreateNode(r, spec.Kind);
                            if (spec.Operation) VisitKind(spec.Kind, [&]<typename K> {
                                if constexpr (Operated<K>) r.patch<K>(created, [&](K &p) { p.Operation = decltype(K::Operation)(*spec.Operation); });
                            });
                            if (spec.Kind == KindOf<Source>) r.emplace<SourceState>(created);
                            AddToGraph(r, a.Graph, {created, spec.Kind}, std::vector<SocketLink>(InputCount[spec.Kind]));
                            return created;
                        },
                        [&](const OpNode &spec) {
                            auto op = MakeOp(spec.Node);
                            if (!op) return fail(op.error());
                            const auto created = r.create();
                            const auto inputs = DefinitionOf(op->Node)->Inputs;
                            r.emplace<Op>(created, std::move(*op));
                            AddToGraph(r, a.Graph, {created, KindOf<Op>}, std::vector<SocketLink>(inputs));
                            return created;
                        },
                        [&](const UserSubgraphNode &spec) {
                            if (!r.valid(spec.SubgraphEntity) || !r.all_of<Subgraph, GraphNodes>(spec.SubgraphEntity)) return fail("The subgraph does not exist");
                            // Reject direct and indirect recursive subgraphs.
                            if (Uses(r, spec.SubgraphEntity, a.Graph)) return fail("A subgraph cannot contain itself");
                            return CreateSubgraphNode(r, a.Graph, spec.SubgraphEntity);
                        },
                        [&](const BuiltinSubgraphNode &spec) {
                            if (size_t(spec.SubgraphId) >= BuiltinSubgraphCount) return fail("The built-in subgraph does not exist");
                            return CreateSubgraphNode(r, a.Graph, spec.SubgraphId);
                        },
                    },
                    a.Node
                );
                if (node != state::Null) Select(r, a.Graph, std::array{node}, node);
            },
            [&](const Link &a) {
                if (!graph_of(a.Graph)) return;
                const auto here = [&](state::Entity node) { return node == a.Graph ? r.all_of<Subgraph>(node) : IsNodeOf(r, a.Graph, node); };
                if (!here(a.FromNode) || !here(a.ToNode)) return Fail(r, "Connect nodes of one graph through their ports");
                if ((r.any_of<SubgraphNode, Subgraph>(a.FromNode) ? !PortOf(r, a.FromNode, a.FromSocket) : a.FromSocket >= SocketsOf(r, a.FromNode).size()) ||
                    (r.any_of<SubgraphNode, Subgraph>(a.ToNode) ? !PortOf(r, a.ToNode, a.ToSocket) : a.ToSocket >= InputCountOf(r, a.ToNode))) return Fail(r, "A link refers to a missing socket");
                // Reverse port direction inside the subgraph.
                const auto facing = [&](state::Entity node, uint16_t socket) {
                    const auto *port = PortOf(r, node, socket);
                    if (!port || node != a.Graph) return SocketOf(r, node, socket);
                    return PortSocket(r, node, *port, port->Direction == SocketDirection::In ? SocketDirection::Out : SocketDirection::In);
                };
                const auto from = facing(a.FromNode, a.FromSocket);
                const auto to = facing(a.ToNode, a.ToSocket);
                if (from.Direction != SocketDirection::Out || to.Direction != SocketDirection::In || !Links(from, to)) return Fail(r, "Link compatible output and input sockets");
                const auto links = InputLinks(r, a.ToNode, a.ToSocket);
                const SocketLink source{a.FromNode, a.FromSocket};
                if (to.Multi && std::ranges::contains(links, source)) return InsertInput(r, a.ToNode, source, a.Index);
                const SocketEdit edit{a.ToNode, to.Multi && !links.empty() ? uint16_t(r.get<const NodeInputs>(a.ToNode).Links.size()) : a.ToSocket, source};
                // Validate resolved links and cycle freedom in every affected plan.
                std::vector<std::pair<state::Entity, std::pair<NodePath, SocketLink>>> displays;
                for (const auto owner : PlanOwners(r, a.Graph)) {
                    const auto plan = Plan(r, owner, false, &edit);
                    // Check bypass connections for cycles separately.
                    if (Cyclic(plan) || Cyclic(Plan(r, owner, true, &edit))) return Fail(r, "A link cannot close a cycle");
                    for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
                        if (plan.Nodes[n].Kind == KindOf<SubgraphNode>) continue;
                        for (uint16_t slot = 0; slot < InputsOf(plan, n); ++slot) {
                            const auto &link = plan.Inputs[plan.InputFirst[n] + slot];
                            if (link.FromNode == NoNode) continue;
                            if (!Links(NodeSockets(plan, link.FromNode)[link.FromSocket], NodeSockets(plan, n)[SlotSocket(plan.Nodes[n].Kind, slot)])) return Fail(r, "A field cannot link into an input that takes a single value");
                        }
                    }
                    if (const auto *graph = r.try_get<const GeometryGraph>(owner)) {
                        if (auto display = ExtendedDisplay(r, *graph, plan, edit)) displays.emplace_back(owner, std::move(*display));
                    }
                }
                if (to.Multi) InsertInput(r, a.ToNode, edit.Source, a.Index);
                else SetInput(r, a.ToNode, a.ToSocket, edit.Source);
                author_material(a.Graph);
                for (const auto &[mesh, display] : displays) Apply(r, Action{DisplayOf(mesh, display.first, display.second, RegistryAt(r, display.first))});
            },
            [&](const Unlink &a) {
                if (!graph_of(a.Graph)) return;
                if (!(a.ToNode == a.Graph || IsNodeOf(r, a.Graph, a.ToNode)) || (r.any_of<SubgraphNode, Subgraph>(a.ToNode) ? !PortOf(r, a.ToNode, a.ToSocket) : a.ToSocket >= InputCountOf(r, a.ToNode))) return Fail(r, "An unlink refers to a missing input");
                const auto links = InputLinks(r, a.ToNode, a.ToSocket).size();
                if (a.Index > 0u && a.Index >= links) return Fail(r, "Link index is out of range for the input");
                const auto slot = r.any_of<SubgraphNode, Subgraph>(a.ToNode) ? a.ToSocket : SlotOf(kind_of(a.ToNode), a.ToSocket, a.Index);
                const auto source = InputOf(r, a.ToNode, slot);
                // Move the display to the source only when removing the last link.
                std::vector<SetDisplay> displays;
                for (const auto mesh : links == 1u ? MeshesUsing(r, a.Graph) : std::vector<state::Entity>{}) {
                    auto path = OnDisplayPath(r, r.get<const GeometryGraph>(mesh), a.ToNode, a.ToSocket);
                    if (!path) continue;
                    auto display = source;
                    while (display.FromNode != state::Null && RegistryAt(r, *path).all_of<Subgraph>(display.FromNode) && !path->empty()) {
                        const auto use = path->back();
                        path->pop_back();
                        display = InputOf(RegistryAt(r, *path), use, display.FromSocket);
                    }
                    if (display.FromNode != state::Null && !RegistryAt(r, *path).all_of<Subgraph>(display.FromNode)) displays.push_back(DisplayOf(mesh, *path, display, RegistryAt(r, *path)));
                }
                SetInput(r, a.ToNode, slot, {});
                author_material(a.Graph);
                for (const auto &display : displays) Apply(r, Action{display});
            },
            [&](const SetDisplay &a) {
                const auto *graph = r.try_get<const GeometryGraph>(a.MeshEntity);
                if (!graph) return Fail(r, "The mesh has no geometry graph");
                std::optional<uint16_t> port;
                if (a.Node != state::Null) {
                    const auto at = GraphAt(r, a.MeshEntity, a.Path);
                    const auto *record = at && at->Registry->valid(a.Node) ? at->Registry->try_get<const GraphNode>(a.Node) : nullptr;
                    if (!record || record->Graph != at->Entity) return Fail(r, "A display refers to a missing node");
                    const auto &held = *at->Registry;
                    const auto socket = DisplayedSocket(held, a.Node, a.Port);
                    if (!socket) return Fail(r, "Only geometry or instances can be displayed");
                    if (held.all_of<SubgraphNode>(a.Node)) port = socket;
                }
                const auto path = a.Node == state::Null ? std::vector<state::Entity>{} : a.Path;
                if (graph->DisplayNode != a.Node || graph->DisplayPort != port || graph->DisplayPath != path) {
                    r.patch<GeometryGraph>(a.MeshEntity, [&](GeometryGraph &edited) {
                        edited.DisplayNode = a.Node;
                        edited.DisplayPort = port;
                        edited.DisplayPath = path;
                    });
                }
            },
            [&](const SelectItems &a) {
                if (!r.valid(a.Graph)) return Fail(r, "The graph does not exist");
                auto items = a.Items;
                std::ranges::sort(items);
                if (std::ranges::adjacent_find(items) != items.end()) return Fail(r, "The selection must list distinct items");
                if (!IsNodeGraph(r, a.Graph)) return Fail(r, "Select nodes of a geometry graph or a material's graph");
                const auto valid = [&](state::Entity node) { return IsNodeOf(r, a.Graph, node) || (node == a.Graph && r.all_of<Subgraph>(node)); };
                if (!std::ranges::all_of(items, valid) || (a.Active != state::Null && !valid(a.Active))) return Fail(r, "Select nodes of the graph");
                r.emplace_or_replace<GraphActive>(a.Graph, a.Active != state::Null ? a.Active : ActiveNodeOf(r, a.Graph), std::move(items));
            },
            [&](const MoveNodes &a) {
                if (!r.valid(a.Graph)) return Fail(r, "The graph does not exist");
                if (!std::ranges::all_of(a.Positions, [&](const auto &p) { return ShowsItem(r, a.Graph, p.Node) && (!p.Output || p.Node == a.Graph); })) return Fail(r, "A layout item is outside this graph");
                for (const auto &p : a.Positions) SetGraphPosition(r, a.Graph, p.Node, p.Position, p.Output);
            },
            [&](const AutoLayout &a) {
                if (!r.valid(a.Graph)) return Fail(r, "The graph does not exist");
                r.remove<GraphLayout>(a.Graph);
            },
            [&](const UnplaceNode &a) {
                if (!r.valid(a.Graph)) return Fail(r, "The graph does not exist");
                ClearGraphPosition(r, a.Graph, a.Node, a.Output);
            },
            [&](const SetExtrudeOffset &a) {
                if (!r.all_of<graph::Extrude>(a.Node)) return Fail(r, "The operation is not an extrusion");
                const auto *handle = r.try_get<const OperationHandle>(state::Document);
                if (!HandleWritable(r, handle && handle->Node == a.Node ? std::span{handle->Path} : std::span<const state::Entity>{}, a.Node, HandleParameter::ExtrudeOffset)) return Fail(r, "Disconnect the extrusion offset inputs before editing the offset handle");
                r.patch<graph::Extrude>(a.Node, [&](auto &p) {
                    p.Offset = a.Value;
                    p.OffsetScale = 1.f;
                    p.AlongNormals = false;
                });
            },
            [&](const EditSelection &a) {
                const auto *node = r.try_get<const GraphNode>(a.Node);
                const auto *object = r.try_get<const ObjectGeometry>(a.Object);
                if (!node || !object || r.all_of<SelectionEditing>(state::Document)) return Fail(r, "Selection editing needs a node and its scene placement");
                if (!r.all_of<GeometryGraph>(object->Entity) || node->Graph != GraphAlong(r, object->Entity, a.Path)) return Fail(r, "Selection editing needs the node's occurrence in the object's graph");
                std::optional<uint16_t> geometry;
                std::optional<InlineSelection> current;
                if (a.Port) {
                    const auto *port = r.all_of<SubgraphNode>(a.Node) ? PortOf(r, a.Node, *a.Port) : nullptr;
                    if (!port || !port->Selection || port->Direction != SocketDirection::In || InputOf(r, a.Node, *a.Port).FromNode != state::Null) return Fail(r, "Selection editing needs an unconnected selection port");
                    for (const auto &p : InterfaceOf(r, a.Node)->Ports) {
                        if (p.Direction == SocketDirection::In && p.Types == TypeBit(DataType::Geometry)) {
                            geometry = p.Id;
                            break;
                        }
                    }
                    if (const auto *own = NodePortOf(r, a.Node, *a.Port)) current = own->Selection;
                } else {
                    const auto sockets = SocketsOf(r, a.Node);
                    const auto selection = std::ranges::find(sockets, true, &Socket::Selection);
                    if (selection == sockets.end() || InputOf(r, a.Node, uint16_t(selection - sockets.begin())).FromNode != state::Null) return Fail(r, "Selection editing needs an unconnected Selection input");
                    if (sockets.front().Types == TypeBit(DataType::Geometry)) geometry = 0u;
                    if (const auto *inline_selection = r.try_get<const InlineSelection>(a.Node)) current = *inline_selection;
                }
                if (!geometry) return Fail(r, "Selection editing needs a geometry input");
                const auto *world = WorldTransformOf(r, a.Object);
                const auto *membership = RootMembership(r, a.Object);
                if (!world || !membership) return Fail(r, "Selection editing needs a placed scene object");
                const auto id = SelectionInput(r, object->Entity, a.Path, a.Node, *geometry);
                if (id == InvalidOffset) return Fail(r, "Connect input geometry before editing selection");
                const auto mesh = r.create(), placement = r.create();
                r.emplace<EvaluatedMesh>(mesh, id, NodePath{});
                r.emplace<MeshGeometryDirty>(mesh, EditSelectionAfter::Keep);
                r.emplace<MeshElementSelection>(mesh);
                r.emplace<SceneMembership>(placement, *membership);
                r.emplace<Transform>(placement, ToTransform(*world));
                r.emplace<ObjectGeometry>(placement, mesh);
                std::optional<InlineSelection> prior;
                if (r.all_of<MeshElementSelection>(object->Entity)) {
                    prior = MeshSelection(r, object->Entity);
                    prior->Domain = r.Resources.get<const MeshStore>().GetSelectionSummary(*DrawnStoreId(r, object->Entity)).Mode;
                }
                r.emplace<SelectionEditing>(state::Document, a.Node, object->Entity, mesh, placement, r.get<const Interaction>(state::Document).Mode, r.get<const EditMode>(state::Document).Value, std::move(prior), a.Port);
                r.patch<Interaction>(state::Document, [](auto &s) { s.Mode = InteractionMode::Edit; });
                r.patch<EditMode>(state::Document, [&](auto &s) { if (current) s.Value = current->Domain; });
                SetMeshSelection(r, mesh, current ? &*current : nullptr);
                if (a.Port || r.get<const EditMode>(state::Document).Value != Element::Vertex) return;
                VisitKind(node->Kind, [&]<typename K> {
                    if constexpr (requires { &K::Reference; }) {
                        const auto reference = r.get<const K>(a.Node).Reference;
                        auto &meshes = r.Resources.get<MeshStore>();
                        if (!meshes.IsLiveElement(id, Element::Vertex, ElementHandle{reference})) return;
                        meshes.WriteSelectionSummary(id).ActiveHandle = reference;
                        r.emplace<MeshActiveElement>(mesh, reference);
                    }
                });
            },
            [&](FinishSelection) {
                if (!r.all_of<SelectionEditing>(state::Document)) return;
                const auto saved = std::move(r.edit<SelectionEditing>(state::Document));
                if (saved.PriorSelection) SetMeshSelection(r, saved.Graph, &*saved.PriorSelection);
                r.remove<SelectionEditing>(state::Document);
                r.destroy(saved.Placement);
                r.destroy(saved.Mesh);
                r.patch<Interaction>(state::Document, [&](auto &s) { s.Mode = saved.PriorMode; });
                r.patch<EditMode>(state::Document, [&](auto &s) { s.Value = saved.PriorElement; });
            },
            [&](const SetOperationHandle &a) {
                if (a.Node == state::Null) {
                    r.remove<OperationHandle>(state::Document);
                    return;
                }
                const auto *node = r.try_get<const GraphNode>(a.Node);
                const auto *object = r.try_get<const ObjectGeometry>(a.Object);
                if (!node || !object || !r.all_of<GeometryGraph>(object->Entity) || node->Graph != GraphAlong(r, object->Entity, a.Path) || !HandleWritable(r, a.Path, a.Node, a.Parameter)) {
                    Fail(r, "The operation needs a scene placement and a cooked input for its viewport handle");
                    return;
                }
                PrepareOperationHandle(r, object->Entity, a.Path, a.Node);
                r.emplace_or_replace<OperationHandle>(state::Document, a.Node, a.Object, a.Parameter, a.Path);
            },
            [&](const SetBypass &a) {
                const auto *node = r.try_get<const GraphNode>(a.Node);
                if (!node) return Fail(r, "The node does not exist");
                if (node->Kind == KindOf<SubgraphNode>) {
                    const auto *interface = InterfaceOf(r, a.Node);
                    const auto &ports = interface ? interface->Ports : std::vector<SubgraphPort>{};
                    if (a.Enabled && (std::ranges::none_of(ports, [](const auto &p) { return p.Direction == SocketDirection::Out; }) || std::ranges::any_of(ports, [&](const auto &p) { return p.Direction == SocketDirection::Out && !SubgraphBypassInput(r, a.Node, p.Id); }))) return Fail(r, "Each bypassed output needs one compatible input");
                } else if (!BypassInput(node->Kind)) return Fail(r, "The node has no compatible bypass input");
                const bool bypassed = r.all_of<NodeBypassed>(a.Node);
                if (a.Enabled == bypassed) return;
                const auto set = [&](bool enabled) {
                    if (enabled) r.emplace<NodeBypassed>(a.Node);
                    else r.remove<NodeBypassed>(a.Node);
                };
                set(a.Enabled);
                if (std::ranges::any_of(PlanOwners(r, node->Graph), [&](state::Entity owner) { return Cyclic(Plan(r, owner, true)); })) {
                    set(bypassed);
                    return Fail(r, "The bypass would close a cycle");
                }
            },
            [&](const EditCache &a) { Apply(r, a); },
            [&](const SetInlineSelection &a) {
                const auto *node = r.try_get<const GraphNode>(a.Node);
                if (!node || !std::ranges::contains(SocketsOf(r, a.Node), true, &Socket::Selection)) return Fail(r, "Only a node with a selection input takes an inline selection");
                r.emplace_or_replace<InlineSelection>(a.Node, *a.Selection);
            },
            [&](const FreezeGraph &a) {
                const auto *evaluated = r.all_of<GeometryGraph>(a.MeshEntity) ? r.try_get<const EvaluatedMesh>(a.MeshEntity) : nullptr;
                if (!evaluated) return;
                // Capture the displayed record as the new Source state at step end.
                if (!MaterializeSurface(r, a.MeshEntity)) return Fail(r, "Could not freeze the displayed surface with its skin and blend shapes");
                const auto *own = r.try_get<const GraphOwnedMesh>(a.MeshEntity);
                for (const auto mesh : {a.MeshEntity, own ? own->MeshEntity : state::Null}) {
                    if (mesh == state::Null) continue;
                    if (const auto stored = StoreDrawnVoxels(r, mesh); !stored) return Fail(r, stored.error());
                }
                const auto record = r.get<const EvaluatedMesh>(a.MeshEntity).StoreId;
                const auto nodes = NodesOf(r, a.MeshEntity);
                // Convert placements to child instances or mesh objects under every drawing object.
                // Detach the owned mesh before deleting the nodes to preserve these objects' geometry.
                if (const auto *placements = r.try_get<const GraphPlacements>(a.MeshEntity)) {
                    const auto kept = *placements;
                    r.remove<GraphPlacements>(a.MeshEntity);
                    for (const auto object : ObjectsDrawing(r, std::array{a.MeshEntity})) {
                        r.remove<PlacementSelection>(object);
                        for (const auto &transform : kept.Transforms) {
                            const auto e = r.create();
                            r.emplace<Transform>(e, transform);
                            SetParent(r, e, object);
                            if (kept.Subgraph != state::Null) {
                                EmplaceObject(r, e, ObjectType::Empty);
                                r.emplace<Visibility>(e);
                                EmplaceUniqueName(r, e, NameStem(GetName(r, kept.Subgraph)));
                                r.emplace<Instance>(e, InstanceBranch{kept.Subgraph});
                            } else {
                                r.emplace<ObjectGeometry>(e, kept.MeshEntity);
                                EmplaceObject(r, e, ObjectType::Mesh);
                            }
                            ApplyVisibility(r, e);
                        }
                    }
                }
                if (r.all_of<GraphOwnedMesh>(a.MeshEntity)) r.replace<GraphOwnedMesh>(a.MeshEntity, state::Null);
                r.remove<GraphOwnedMesh>(a.MeshEntity);
                const auto source = CreateNode(r, KindOf<Source>);
                r.emplace<SourceState>(source, store::Hash128{}, record);
                RootGraph(r, a.MeshEntity, source, KindOf<Source>);
                r.replace<EvaluatedMesh>(a.MeshEntity, record, NodePath{source});
                r.destroy(nodes);
            },
            [&](const DuplicateNodes &a) {
                if (!graph_of(a.Graph)) return;
                if (a.Nodes.empty() || !ListsNodes(r, a.Graph, a.Nodes)) return Fail(r, "A duplicate lists distinct nodes of the graph");
                if (holds_sink(a.Nodes)) return;
                // Capture pending Source geometry before copying its state reference.
                FinishSourceStates(r);
                std::vector<state::Entity> originals;
                for (const auto node : NodesOf(r, a.Graph))
                    if (std::ranges::contains(a.Nodes, node)) originals.push_back(node);
                const auto active = ActiveNodeOf(r, a.Graph);
                const auto copies = CopyInto(r, a.Graph, r, originals, Unlinked);
                CopyHeldResults(r, copies);
                std::vector<state::Entity> selected;
                for (const auto node : originals) selected.push_back(copies(node));
                const auto copied_active = copies(active);
                Select(r, a.Graph, selected, copied_active != state::Null ? copied_active : copies(originals.back()));
            },
            [&](const DeleteNodes &a) {
                if (!graph_of(a.Graph)) return;
                if (a.Nodes.empty() || !ListsNodes(r, a.Graph, a.Nodes)) return Fail(r, "A delete lists distinct nodes of the graph");
                if (holds_sink(a.Nodes)) return;
                const auto nodes = NodesOf(r, a.Graph);
                auto removed_sorted = a.Nodes;
                std::ranges::sort(removed_sorted);
                const auto is_removed = [&](state::Entity node) { return std::ranges::binary_search(removed_sorted, node); };
                const auto carried = [&](SocketLink link) {
                    const auto *port = PortOf(r, link.FromNode, link.FromSocket);
                    return port ? PortSocket(r, link.FromNode, *port, SocketDirection::Out) : SocketOf(r, link.FromNode, link.FromSocket);
                };
                // Reconnect through a subgraph's bypass input or the sole compatible input on other nodes.
                // A bypass input need not feed its output, so removed nodes can lead back to a followed link.
                const auto through = [&](this const auto &self, SocketLink link, std::vector<SocketLink> followed = {}) -> SocketLink {
                    if (link.FromNode == state::Null || !is_removed(link.FromNode)) return link;
                    if (std::ranges::contains(followed, link)) return {};
                    followed.push_back(link);
                    if (r.all_of<SubgraphNode>(link.FromNode)) {
                        const auto input = SubgraphBypassInput(r, link.FromNode, link.FromSocket);
                        return input ? self(InputOf(r, link.FromNode, *input), followed) : SocketLink{};
                    }
                    const auto output = SocketOf(r, link.FromNode, link.FromSocket);
                    SocketLink source{};
                    uint32_t sources = 0;
                    for (const auto input : r.get<const NodeInputs>(link.FromNode).Links) {
                        const auto read = self(input, followed);
                        if (read.FromNode == state::Null) continue;
                        const auto value = carried(read);
                        if (!(value.Types & output.Types) || value.Varies != output.Varies) continue;
                        source = read;
                        ++sources;
                    }
                    return sources == 1 ? source : SocketLink{};
                };
                const auto reads = [&](state::Entity from, state::Entity node) {
                    std::vector<state::Entity> reached{from};
                    for (size_t i = 0; i < reached.size(); ++i) {
                        const auto at = reached[i];
                        if (at == node) return true;
                        if (at == a.Graph || is_removed(at)) continue;
                        ForEachInput(r, at, [&](uint16_t, SocketLink link) {
                            if (link.FromNode != state::Null && !std::ranges::contains(reached, link.FromNode)) reached.push_back(link.FromNode);
                        });
                    }
                    return false;
                };
                // Reject a source that reads the node, which would close a cycle.
                const auto reconnected = [&](state::Entity node, uint16_t socket, SocketLink link) {
                    const auto source = through(link);
                    const auto *port = PortOf(r, node, socket);
                    const auto into = port ? PortSocket(r, node, *port, SocketDirection::In) : SocketOf(r, node, socket);
                    return source.FromNode != state::Null && Links(carried(source), into) && !reads(source.FromNode, node) ? source : SocketLink{};
                };
                for (const auto node : nodes) {
                    if (is_removed(node)) continue;
                    DetachChoices(r, node, is_removed);
                    if (const auto *use = r.try_get<const SubgraphNode>(node)) {
                        const auto ports = use->Ports;
                        for (const auto &port : ports) {
                            if (is_removed(port.Source.FromNode)) SetInput(r, node, port.PortId, reconnected(node, port.PortId, port.Source));
                        }
                    } else {
                        auto inputs = r.get<const NodeInputs>(node).Links;
                        bool changed = false;
                        for (uint16_t i = 0; i < inputs.size(); ++i) {
                            if (!is_removed(inputs[i].FromNode)) continue;
                            inputs[i] = reconnected(node, SlotSocketOf(r, node, i), inputs[i]);
                            changed = true;
                        }
                        if (changed) r.replace<NodeInputs>(node, NodeInputs{NormalizedInputs(kind_of(node), std::move(inputs))});
                    }
                }
                if (r.all_of<Subgraph>(a.Graph)) {
                    const auto ports = r.get<const SubgraphInterface>(a.Graph).Ports;
                    for (const auto &port : ports)
                        if (port.Direction == SocketDirection::Out && is_removed(port.Source().FromNode)) SetInput(r, a.Graph, port.Id, through(port.Source()));
                }
                // Redirect nested displays through removed nodes at the same path position.
                for (const auto mesh : MeshesUsing(r, a.Graph)) {
                    const auto &graph = r.get<const GeometryGraph>(mesh);
                    const auto shown = DisplayedPath(graph);
                    const auto at = std::ranges::find_if(shown, is_removed);
                    if (at == shown.end()) continue;
                    NodePath path{shown.begin(), at};
                    const auto node = *at;
                    auto display = through(at + 1 == shown.end() ? DisplayLink(r, graph) : SocketLink{node, ResultSocket(r, node).value_or(0u)});
                    if (display.FromNode == state::Null && !r.all_of<SubgraphNode>(node) && !r.get<const NodeInputs>(node).Links.empty()) display = through(r.get<const NodeInputs>(node).Links.front());
                    while (display.FromNode != state::Null && display.FromNode == a.Graph && !path.empty()) {
                        const auto use = path.back();
                        path.pop_back();
                        display = InputOf(RegistryAt(r, path), use, display.FromSocket);
                    }
                    if (display.FromNode == a.Graph) display = {};
                    // Clear displays that resolve to neither geometry nor instances.
                    const auto &held = RegistryAt(r, path);
                    if (display.FromNode != state::Null && !DisplayedSocket(held, display.FromNode, held.all_of<SubgraphNode>(display.FromNode) ? std::optional{display.FromSocket} : std::nullopt)) display = {};
                    Apply(r, Action{DisplayOf(mesh, path, display, held)});
                }
                std::vector<state::Entity> remaining;
                for (const auto node : nodes)
                    if (!is_removed(node)) remaining.push_back(node);
                OrderGraph(r, a.Graph, remaining);
                auto active = ActiveNodeOf(r, a.Graph);
                if (!std::ranges::contains(nodes, active) || is_removed(active)) {
                    const auto *graph = r.try_get<const GeometryGraph>(a.Graph);
                    const auto display = graph && graph->DisplayPath.empty() ? graph->DisplayNode : state::Null;
                    active = display != state::Null ? display : remaining.empty() ? state::Null :
                                                                                    remaining.back();
                }
                auto selected = SelectedNodes(r, a.Graph);
                std::erase_if(selected, is_removed);
                Select(r, a.Graph, selected, active);
                DropHeldResults(r, is_removed);
                r.destroy(removed_sorted);
            },
            [&](const InsertNode &a) {
                if (!graph_of(a.Graph)) return;
                if (!IsNodeOf(r, a.Graph, a.Node) || !(a.ToNode == a.Graph || IsNodeOf(r, a.Graph, a.ToNode))) return Fail(r, "An insert refers to a missing node or input");
                const auto view = ProjectGraph(r, a.Graph, {});
                const auto count = uint32_t(view.Nodes.size());
                const auto node = NodeOf(view, a.Node), to_node = a.ToNode == a.Graph && count > 0u && OutputBoundary(view, count - 1u) ? count - 1u : NodeOf(view, a.ToNode);
                if (node == NoNode || to_node == NoNode) return Fail(r, "Insert within one graph");
                // Use page port order for subgraph nodes and boundaries and NodeInputs order otherwise.
                const auto slots = SlotsOf(view, to_node);
                const auto slot = [&] {
                    if (r.any_of<SubgraphNode, Subgraph>(a.ToNode)) {
                        const auto ids = std::span{view.SocketIds}.subspan(view.SocketFirst[to_node], slots);
                        return uint16_t(std::ranges::find(ids, a.ToSocket) - ids.begin());
                    }
                    const auto to_kind = kind_of(a.ToNode);
                    return a.ToSocket < InputCountOf(r, a.ToNode) && (a.Index == 0u || a.ToSocket == MultiInput[to_kind]) ? SlotOf(to_kind, a.ToSocket, a.Index) : slots;
                }();
                if (slot >= slots || !Inserts(view, node, to_node, slot)) return Fail(r, "Insert needs a node with unlinked geometry sockets that are compatible with the link, and must not create a cycle");
                if (a.Shift) {
                    // Visit the reader and all downstream nodes in dependency order.
                    std::vector<bool> moved(count);
                    moved[to_node] = true;
                    const auto edges = [&](auto visit) {
                        for (uint32_t n = 0u; n < count; ++n)
                            for (auto i = view.InputFirst[n]; i < view.InputFirst[n + 1u]; ++i)
                                if (const auto from = view.Wires[i].FromNode; from != NoNode) visit(from, n);
                    };
                    for (const auto n : DependencyOrder(count, edges)) {
                        for (auto i = view.InputFirst[n]; i < view.InputFirst[n + 1u] && !moved[n]; ++i) moved[n] = view.Wires[i].FromNode != NoNode && moved[view.Wires[i].FromNode];
                    }
                    for (uint32_t n = 0u; n < count; ++n) {
                        const auto item = view.Nodes[n].Item;
                        const bool output = OutputBoundary(view, n);
                        if (const auto cell = moved[n] ? GraphPosition(r, a.Graph, item, output) : std::nullopt) SetGraphPosition(r, a.Graph, item, {cell->x + a.Shift, cell->y}, output);
                    }
                }
                const auto kind = view.Nodes[node].Kind;
                const auto link = view.Wires[view.InputFirst[to_node] + slot];
                SetInput(r, a.Node, *MainSocket(kind, SocketDirection::In), {view.Nodes[link.FromNode].Item, SocketId(view, link.FromNode, link.FromSocket)});
                SetInput(r, a.ToNode, r.any_of<SubgraphNode, Subgraph>(a.ToNode) ? a.ToSocket : slot, {a.Node, *MainSocket(kind, SocketDirection::Out)});
            },
            [&](const AddMaterialGraph &a) {
                if (!r.valid(a.Material) || !r.all_of<Material>(a.Material)) return Fail(r, "The material does not exist");
                if (r.all_of<MaterialGraph>(a.Material)) return Fail(r, "The material already has a node graph");
                author_material(a.Material);
                r.emplace<MaterialGraph>(a.Material);
                r.emplace<GraphNodes>(a.Material);
                const auto surface = CreateNode(r, KindOf<Surface>);
                AddToGraph(r, a.Material, {surface, KindOf<Surface>}, std::vector<SocketLink>(InputCount[KindOf<Surface>]));
                Select(r, a.Material, std::array{surface}, surface);
            },
            [&](const AddMaterialVolume &a) {
                if (!r.valid(a.Material) || !r.all_of<Material>(a.Material)) return Fail(r, "The material does not exist");
                if (!r.all_of<MaterialGraph>(a.Material)) Apply(r, Action{AddMaterialGraph{a.Material}});
                const auto surface = SurfaceNodeOf(r, a.Material);
                Apply(r, Action{AddNode{a.Material, OpNode{"standard_volume"}}});
                const auto node = ActiveNodeOf(r, a.Material);
                SetInput(r, surface, graph::detail::VolumeSocket, {node, InputCountOf(r, node)});
            },
            [&](const AddAudioGraph &) {
                if (AudioGraphOf(r) != state::Null) return Fail(r, "The document already has an audio graph");
                const auto graph = r.create();
                r.emplace<AudioGraph>(graph);
                r.emplace<GraphNodes>(graph);
                const auto output = CreateNode(r, KindOf<AudioOutput>);
                AddToGraph(r, graph, {output, KindOf<AudioOutput>}, std::vector<SocketLink>(InputCount[KindOf<AudioOutput>]));
                Select(r, graph, std::array{output}, output);
            },
            [&](const SetTextParameter &a) {
                bool set = false;
                if (const auto *held = r.valid(a.Node) ? r.try_get<const GraphNode>(a.Node) : nullptr) {
                    VisitKind(held->Kind, [&]<typename K> {
                        if constexpr (Parameterized<K>) field::ForEachIndex<K>([&]<size_t I> {
                            using F = field::At<K, I>::Field;
                            if constexpr (std::same_as<F, AttributeName>) {
                                const auto *name = I == a.Field ? std::get_if<std::string>(&a.Value) : nullptr;
                                if (!name) return;
                                set = true;
                                // Names with a leading period are internal, and nodes on volumes choose a grid themselves without a name.
                                if ((name->empty() && KindSpecs[held->Kind].Group != KindGroup::Volumes) || name->size() >= F{}.size() || name->starts_with('.')) return Fail(r, "An attribute name needs 1 to 63 characters and no leading '.'");
                                r.patch<K>(a.Node, [&](K &kind) { field::Get<field::At<K, I>{}>(kind) = AttributeNameOf(*name); });
                            } else if constexpr (TextParameter<F>) {
                                const auto *value = I == a.Field ? std::get_if<F>(&a.Value) : nullptr;
                                if (value) r.patch<K>(a.Node, [&](K &kind) { field::Get<field::At<K, I>{}>(kind) = *value; });
                                set |= value != nullptr;
                            }
                        });
                    });
                }
                if (!set) Fail(r, "The node has no parameter of the value's type at the field");
            },
            [&](const ApplyModelResult &a) {
                if (!a.Node || !TakesModelResult(r, *a.Node)) return Fail(r, "The node does not store a model result");
                const auto *held = CookedOf<HeldResult>(r, *a.Node);
                const auto before = held ? held->Path : std::filesystem::path{};
                Keep(r, *a.Node, HeldResult{.Path = a.Path});
                // Mesh to Texture outputs the same mesh with or without a result.
                if (a.Path.filename().string().contains(".mesh2texture.")) object::GivePaintedTextures(r, std::array{GraphOf(r, a.Node->front())}, a.Path, before);
                else InvalidateNode(r, DocumentPath(r, *a.Node).back());
            },
            [&](const FailModelResult &a) {
                if (!a.Node || !TakesModelResult(r, *a.Node)) return Fail(r, "The node does not store a model result");
                const auto *held = CookedOf<HeldResult>(r, *a.Node);
                Keep(r, *a.Node, HeldResult{held ? held->Path : std::filesystem::path{}, a.Result});
                InvalidateNode(r, DocumentPath(r, *a.Node).back());
            },
            [&](const RetryModelResults &a) {
                auto failed = OccurrencesOf<HeldResult>(r);
                std::erase_if(failed, [&](const auto &held) { return held.second.Failed.empty() || !std::ranges::starts_with(held.first, a.Node); });
                if (failed.empty()) return Fail(r, "The node does not hold a failed result");
                for (auto &[path, held] : failed) {
                    std::erase_if(r.Resources.get<ModelResults>().Failed, [&](const auto &file) { return file.filename() == held.Failed; });
                    if (held.Path.empty()) Drop<HeldResult>(r, path);
                    else Keep(r, path, HeldResult{.Path = std::move(held.Path)});
                    InvalidateNode(r, DocumentPath(r, path).back());
                }
            },
            [&](const auto &a) { Apply(r, a); },
        },
        action
    );
}

void CaptureActiveSelection(state::Registry &r, state::Entity mesh_entity) {
    const auto *task = r.try_get<const SelectionEditing>(state::Document);
    if (!task || task->Mesh != mesh_entity) return;
    if (task->Port) CaptureUseSelection(r, task->Node, *task->Port, mesh_entity);
    else CaptureSelection(r, task->Node, mesh_entity);
}

state::Entity CopyGraph(state::Registry &r, state::Entity from, uint32_t drawn) {
    FinishSourceStates(r);
    const auto graph = r.get<const GeometryGraph>(from);
    const auto originals = NodesOf(r, from);
    const auto to = r.create();
    if (const auto *subsets = r.try_get<const MaterialSubsets>(from)) r.emplace<MaterialSubsets>(to, *subsets);
    r.emplace<GeometryGraph>(to);
    r.emplace<GraphNodes>(to);
    const auto copies = CopyInto(r, to, r, originals, Unlinked);
    // Remap only the outermost node of each copied occurrence.
    const auto copied = [&](NodePath path) {
        if (!path.empty()) path.front() = copies(path.front());
        return path;
    };
    for (const auto node : originals) {
        const auto copy = copies(node);
        if (const auto *result = r.try_get<const NodeResult>(node)) r.emplace<NodeResult>(copy, NodeResult{copied(result->Input), result->State, result->StoreId, result->Outputs, result->Room});
        if (const auto *placement = r.try_get<const BooleanPlacement>(node)) r.emplace<BooleanPlacement>(copy, BooleanPlacement{*placement});
        if (const auto *results = r.try_get<const Inner<NodeResult>>(node)) {
            Inner<NodeResult> kept;
            for (const auto &[path, result] : results->Values) kept.Values.emplace(path, NodeResult{copied(result.Input), result.State, result.StoreId, result.Outputs, result.Room});
            r.emplace<Inner<NodeResult>>(copy, std::move(kept));
        }
        if (const auto *placements = r.try_get<const Inner<BooleanPlacement>>(node)) r.emplace<Inner<BooleanPlacement>>(copy, Inner<BooleanPlacement>{*placements});
    }
    auto display = copied(DisplayedPath(graph));
    r.replace<GeometryGraph>(to, display.empty() ? state::Null : display.back(), graph.DisplayPort, display.empty() ? NodePath{} : NodePath{display.begin(), display.end() - 1});
    if (const auto *layout = r.try_get<const GraphLayout>(from)) {
        auto copied_layout = *layout;
        for (auto &cell : copied_layout.Cells) cell.Item = copies(cell.Item);
        std::ranges::sort(copied_layout.Cells, {}, [](const GraphCell &cell) { return std::pair{cell.Item, cell.Output}; });
        r.emplace<GraphLayout>(to, std::move(copied_layout));
    }
    auto selected = SelectedNodes(r, from);
    for (auto &node : selected) node = copies(node);
    Select(r, to, selected, copies(ActiveNodeOf(r, from)));
    r.emplace<EvaluatedMesh>(to, drawn, copied(r.get<const EvaluatedMesh>(from).Tip));
    return to;
}

namespace {
struct Displayed {
    SocketLink Link;
    state::Entity Graph{state::Null};
    NodePath Path;
    state::Entity Surface{state::Null};
    void Connect(state::Registry &r, state::Entity mesh, state::Entity node) const {
        if (Surface == state::Null) Apply(r, SetDisplay{mesh, node, {}, Path});
        else if (const auto port = ResultSocket(r, node)) Apply(r, action::nodes::Link{Graph, node, *port, Surface, 0u});
    }
};
state::Entity EditingSurface(const state::Registry &r, state::Entity mesh) {
    const auto node = TerminalSurface(r, mesh);
    return node != state::Null && (r.get<const SubdivisionSurface>(node).EditCage || r.get<const ShapeTarget>(state::Document).Mesh == mesh) ? node : state::Null;
}
Displayed DisplayedGeometry(state::Registry &r, state::Entity mesh_entity, bool cage = false) {
    const auto &geometry = r.get<const GeometryGraph>(mesh_entity);
    if (const auto surface = cage ? TerminalSurface(r, mesh_entity) : EditingSurface(r, mesh_entity); surface != state::Null) {
        const auto input = InputOf(r, surface, 0);
        if (input.FromNode == state::Null) Fail(r, "Connect a control mesh before editing the cage");
        return {input, r.get<const GraphNode>(surface).Graph, {}, surface};
    }
    if (const auto *plan = r.try_get<const CookPlan>(mesh_entity)) {
        const auto surface = TerminalSurface(*plan);
        if (surface != state::Null && r.get<const SubdivisionSurface>(surface).Levels == SubdivisionSurface::Auto)
            if (const auto level = SurfaceLevel(r, mesh_entity)) r.patch<SubdivisionSurface>(surface, [&](auto &p) { p.Levels = *level; });
    }
    const auto graph = GraphAlong(r, mesh_entity, geometry.DisplayPath);
    if (graph == state::Null) {
        Fail(r, "Make the built-in subgraph unique to append to its graph");
        return {};
    }
    const auto link = DisplayLink(r, geometry);
    if (link.FromNode != state::Null && Links(SocketOf(r, link.FromNode, link.FromSocket), Socket{TypeBit(DataType::Geometry), SocketDirection::In})) return {link, graph, geometry.DisplayPath};
    Fail(r, "Display a node with a geometry result to append to it");
    return {};
}
state::Entity DisplayedNode(const state::Registry &r, state::Entity mesh_entity) {
    if (const auto surface = EditingSurface(r, mesh_entity); surface != state::Null) return InputOf(r, surface, 0).FromNode;
    const auto &graph = r.get<const GeometryGraph>(mesh_entity);
    return graph.DisplayNode != state::Null && &RegistryAt(r, graph.DisplayPath) == &r ? graph.DisplayNode : state::Null;
}
} // namespace

void Apply(state::Registry &r, const AppendSubgraphNode &a) {
    for (const auto mesh_entity : mesh::SelectedEditMeshes(r)) {
        const auto set_values = [&](state::Entity use) {
            uint32_t next = 0u;
            for (const auto &port : InterfaceOf(r, use)->Ports) {
                if (!ReadsDefault(port) || next >= a.Values.size()) continue;
                Apply(r, Action{SetPortValue{use, port.Id, a.Values[next++]}});
            }
        };
        if (const auto staged = StagedResultNode(r, mesh_entity, KindOf<SubgraphNode>); staged != state::Null && r.get<const SubgraphNode>(staged).SubgraphId == a.SubgraphId) {
            set_values(staged);
            continue;
        }
        const auto displayed = DisplayedGeometry(r, mesh_entity);
        if (displayed.Link.FromNode == state::Null) return;
        Apply(r, Action{AddNode{displayed.Graph, std::visit(overloaded{
                                                                [](state::Entity subgraph) { return NodeSpec{UserSubgraphNode{subgraph}}; },
                                                                [](BuiltinSubgraphId builtin) { return NodeSpec{BuiltinSubgraphNode{builtin}}; },
                                                            },
                                                            a.SubgraphId)}});
        const auto use = ActiveNodeOf(r, displayed.Graph);
        if (use == state::Null || !r.all_of<SubgraphNode>(use)) return;
        const auto ports = InterfaceOf(r, use)->Ports;
        const auto first_port = [&](auto &&matches) { return std::ranges::find_if(ports, matches); };
        if (const auto p = first_port([](const auto &port) { return port.Direction == SocketDirection::In && port.Types == TypeBit(DataType::Geometry); }); p != ports.end()) {
            Apply(r, Action{Link{displayed.Graph, displayed.Link.FromNode, displayed.Link.FromSocket, use, p->Id}});
        }
        if (const auto p = first_port([](const auto &port) { return port.Direction == SocketDirection::In && port.Selection; }); p != ports.end()) CaptureUseSelection(r, use, p->Id, mesh_entity);
        r.emplace_or_replace<PublishSelection>(use);
        set_values(use);
        displayed.Connect(r, mesh_entity, use);
        r.emplace_or_replace<StagedNode>(use);
        r.remove<MeshActiveElement>(mesh_entity);
    }
}

state::Entity DisplayedGraph(state::Registry &r, state::Entity mesh_entity) { return DisplayedGeometry(r, mesh_entity).Graph; }

state::Entity AppendNode(state::Registry &r, state::Entity mesh_entity, uint16_t kind) {
    const auto displayed = DisplayedGeometry(r, mesh_entity, kind == KindOf<DefineShape>);
    if (displayed.Link.FromNode == state::Null) return state::Null;
    // AddNode rejects command-only kinds such as Skin.
    const auto entity = CreateNode(r, kind);
    AddToGraph(r, displayed.Graph, {entity, kind}, std::vector<SocketLink>(InputCount[kind]));
    Select(r, displayed.Graph, std::array{entity}, entity);
    if (std::ranges::contains(KindSockets(kind), true, &Socket::Selection)) CaptureSelection(r, entity, mesh_entity);
    Apply(r, Link{displayed.Graph, displayed.Link.FromNode, displayed.Link.FromSocket, entity, 0u});
    displayed.Connect(r, mesh_entity, entity);
    r.emplace<PublishSelection>(entity);
    return entity;
}

state::Entity StagedResultNode(const state::Registry &r, state::Entity mesh_entity, uint16_t kind) {
    const auto display = DisplayedNode(r, mesh_entity);
    return display != state::Null && r.get<const GraphNode>(display).Kind == kind && r.all_of<StagedNode>(display) ? display : state::Null;
}

void ForEachResultNode(const state::Registry &r, const std::function<void(state::Entity)> &fn) {
    for (const auto mesh_entity : mesh::SelectedEditMeshes(r)) {
        if (!r.all_of<GeometryGraph>(mesh_entity)) continue;
        if (const auto display = DisplayedNode(r, mesh_entity); display != state::Null) fn(display);
    }
}
} // namespace action::nodes
