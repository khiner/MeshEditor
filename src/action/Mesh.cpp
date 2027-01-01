#include "action/Mesh.h"
#include "ProcessEvents.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"

#include "TransformMath.h"
#include "graph/Cook.h"
#include "graph/Graph.h"
#include "mesh/EditVisibility.h"
#include "mesh/MeshPipelines.h"
#include "mesh/Neighborhood.h"
#include "mesh/PositionOperations.h"
#include "mesh/SelectedChains.h"
#include "metal/Dispatch.h"
#include "object/ObjectOps.h"
#include "render/GpuSceneState.h"
#include "render/MeshletBuildGpu.h"
#include "render/ObjectGeometry.h"
#include "scene/WorldTransform.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "state/Registry.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewportInteractionState.h"

namespace {
// Copy separated elements into new meshes and append a Delete node to each source.
void SeparateSelected(state::Registry &r, const ::selection::PrimaryEditObjectMap &primaries, action::mesh::SeparateMode mode) {
    using namespace graph;
    const auto &meshes = r.Resources.get<const MeshStore>();
    std::vector<MeshTopologyTask> copies;
    std::vector<state::Entity> copied;
    std::vector<std::pair<state::Entity, MeshTopologyTask>> removals;
    for (const auto &[entity, object] : primaries) {
        if (!HasMesh(r, entity)) continue;
        const auto id = *DrawnStoreId(r, entity);
        auto planned = SeparateGeometryTasks(r, Mesh{meshes, id}, EditorGeometrySelection(meshes, id), mode);
        if (planned.empty()) continue;
        removals.emplace_back(entity, std::move(planned.back()));
        planned.pop_back();
        for (auto &task : planned) {
            PublishStoreSelection(task);
            copies.push_back(std::move(task));
            copied.push_back(entity);
        }
    }
    if (removals.empty()) return;
    const auto results = ExecuteGeometryTopology(r, copies);
    std::vector<state::Entity> created;
    for (uint32_t i = 0u; i < results.size(); ++i) {
        if (!results[i].Changed) continue;
        const auto object = primaries.at(copied[i]);
        const MeshObjectCreateInfo create{
            .Name = std::string{NameStem(GetName(r, object))},
            .Transform = ToTransform(*WorldTransformOf(r, object)),
            .Select = MeshObjectCreateInfo::SelectBehavior::None,
        };
        created.push_back(::AddMesh(r, results[i].GeometryId, create).first);
    }
    for (const auto &[entity, removal] : removals) {
        const auto id = *DrawnStoreId(r, entity);
        auto removed = std::get<GeometrySelection>(removal.Selection);
        const bool wires = removal.Op == MeshTopologyOp::DeleteEdges;
        if (wires) {
            const auto edges = HandleList(Mesh{meshes, id}.edges());
            const auto facts = SelectedEdgeFacts(meshes, GetMeshPipelines(r), id, edges, {});
            for (uint32_t i = 0u; i < edges.size(); ++i) {
                if (std::ranges::binary_search(removed.Vertices, facts[i].From) && std::ranges::binary_search(removed.Vertices, facts[i].To)) removed.Edges.push_back(edges[i]);
            }
        }
        const auto node = action::nodes::AppendNode(r, entity, KindOf<action::mesh::Delete>);
        if (node == state::Null) return;
        r.replace<action::mesh::Delete>(node, wires ? action::mesh::DeleteMode::Loose : action::mesh::DeleteMode(uint32_t(removal.Op)));
        action::nodes::Apply(r, action::nodes::SetInlineSelection{node, std::make_unique<InlineSelection>(SelectionOf(removed, removal.SelectionElement))});
        r.remove<MeshActiveElement>(entity);
    }
    if (created.empty()) return;
    RequestRender(r);
    for (const auto e : created) r.emplace_or_replace<ClusterLodDemand>(e);
    mtl::ComputeChain chain{meshes.BufferContext()};
    UpdateAuthoredMorphShading(r, chain, created);
    chain.Submit();
}

void CombineSelected(state::Registry &r, const action::mesh::Boolean &boolean) {
    const auto active = FindActiveEntity(r);
    std::vector<state::Entity> others;
    for (const auto e : SelectedIn(r, true)) {
        if (e != active) others.push_back(e);
    }
    if (!VisibleInViewport(r, active) || others.size() != 1u || !r.all_of<ObjectGeometry>(active) || !r.all_of<ObjectGeometry>(others.front())) {
        return action::Fail(r, "A boolean combines the active object with one other selected object");
    }
    const auto first = r.get<const ObjectGeometry>(active).Entity, second = r.get<const ObjectGeometry>(others.front()).Entity;
    if (!HasMesh(r, first) || !DrawsMesh(r, second) || first == second) return action::Fail(r, "A boolean combines two different mesh objects");
    if (!graph::ObjectReferencesAcyclic(r, {}, others.front(), first)) return action::Fail(r, "Object references would create a geometry dependency cycle");
    const auto first_world = *WorldTransformOf(r, active), second_world = *WorldTransformOf(r, others.front());
    const auto to_first = Inverse(ToMatrix(first_world)) * ToMatrix(second_world);
    const auto rotation = ToMat3(to_first);
    if (!(Determinant(rotation) > 0.f)) return action::Fail(r, "A boolean cannot combine an object mirrored relative to the active one");
    bool valid = false;
    ReadPolygons(r, std::array{first, second}, [&](const SurfaceInputs &ids) {
        const auto &store = r.Resources.get<const MeshStore>();
        valid = bool(BooleanTask(Mesh{store, ids.at(first)}, Mesh{store, ids.at(second)}, boolean.Operation, rotation, vec3(to_first[3])));
    });
    if (!valid) return action::Fail(r, "A boolean combines closed surfaces");
    namespace nodes = action::nodes;
    const auto boolean_entity = nodes::AppendNode(r, first, graph::KindOf<graph::Boolean>);
    if (boolean_entity == state::Null) return;
    r.replace<graph::Boolean>(boolean_entity, boolean.Operation, active);
    const auto graph = graph::GraphOf(r, boolean_entity);
    nodes::Apply(r, nodes::AddNode{graph, nodes::KindNode{graph::KindOf<graph::ObjectInfo>}});
    const auto info = graph::ActiveNodeOf(r, graph);
    r.replace<graph::ObjectInfo>(info, others.front());
    nodes::Apply(r, nodes::Link{graph, info, 0u, boolean_entity, 1u});
    nodes::Apply(r, nodes::SelectItems{graph, boolean_entity, {boolean_entity}});
}

// Evaluate transformed position operators in the primary object's world space.
std::optional<Affine> PrimaryFrame(const state::Registry &r, state::Entity mesh_entity) {
    const auto &primaries = r.get<const EditPrimaries>(state::Document).Transformable;
    const auto primary = primaries.find(mesh_entity);
    if (primary == primaries.end()) return {};
    return *WorldTransformOf(r, primary->second);
}

// Resolve node parameters from the editor state or return none for unaffected meshes.
// An action that holds its node's parameters sets them on every mesh.
template<typename A>
    requires(graph::KindOf<A> < graph::KindCount)
A NodeOf(const state::Registry &, state::Entity, const A &a) { return a; }
// Average distances across selected vertices of all edited meshes in their respective local spaces.
// A single mesh computes its own mean.
std::optional<graph::ToSphere> NodeOf(const state::Registry &r, state::Entity mesh_entity, const action::mesh::ToSphere &a) {
    const auto center = EditSelectionCenter(r);
    const auto &primaries = r.get<const EditPrimaries>(state::Document).Transformable;
    const auto blended = action::mesh::SelectedEditMeshes(r) | std::views::filter([&](state::Entity e) { return primaries.contains(e); }) | std::ranges::to<std::vector>();
    float radius = 0.f;
    if (blended.size() > 1u) {
        const auto &meshes = r.Resources.get<const MeshStore>();
        double distance = 0.0;
        uint32_t count = 0u;
        for (const auto e : blended) {
            const auto id = *DrawnStoreId(r, e);
            const Mesh mesh{meshes, id};
            const auto &world = *WorldTransformOf(r, primaries.at(e));
            auto local = InverseTransformPoint(world, center);
            for (const auto &position : VertexPositions(meshes, id, EditorGeometrySelection(meshes, id).Vertices)) {
                distance += Length(position - local);
                ++count;
            }
        }
        radius = count ? float(distance / double(count)) : 0.f;
    }
    return PrimaryFrame(r, mesh_entity).transform([&](const Affine &frame) { return graph::ToSphere{a.Factor, center, radius, frame}; });
}
std::optional<graph::PushPull> NodeOf(const state::Registry &r, state::Entity mesh_entity, const action::mesh::PushPull &a) {
    return PrimaryFrame(r, mesh_entity).transform([&](const Affine &frame) { return graph::PushPull{a.Distance, EditSelectionCenter(r), frame}; });
}
std::optional<action::mesh::CycleCornerAttribute> NodeOf(const state::Registry &r, state::Entity mesh_entity, const action::mesh::CycleCornerAttribute &a) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto id = *DrawnStoreId(r, mesh_entity);
    return CycledAttributes(meshes, id, a.Attribute == action::mesh::CornerAttribute::Colors, a.UvMap).empty() ? std::nullopt : std::optional{a};
}
std::optional<graph::Shear> NodeOf(const state::Registry &r, state::Entity mesh_entity, const action::mesh::Shear &a) {
    const auto axis = uint32_t(a.Axis), ortho = uint32_t(a.AxisOrtho);
    if (axis > 2u || ortho > 2u || axis == ortho) return {};
    vec3 normal{}, direction{};
    normal[axis] = 1.f;
    direction[ortho] = 1.f;
    if (a.Local) {
        const auto active = PrimaryFrame(r, ViewportMesh(r));
        if (!active) return {};
        normal = Normalize(Transpose(Inverse(active->Linear)) * normal);
        direction = Normalize(active->Linear * direction);
    }
    return PrimaryFrame(r, mesh_entity).transform([&](const Affine &frame) { return graph::Shear{a.Angle, EditSelectionCenter(r), direction, normal, frame}; });
}
ViewCamera ActionCamera(const state::Registry &r) { return ViewCameraOf(r, FindActiveViewport(r)); }
std::optional<graph::Warp> NodeOf(const state::Registry &r, state::Entity mesh_entity, const action::mesh::Warp &a) {
    return PrimaryFrame(r, mesh_entity).transform([&](const Affine &frame) { return graph::Warp{a.Angle, a.OffsetAngle, a.Center, a.AutoRange, a.Min, a.Max, ActionCamera(r).Orientation, frame}; });
}
std::optional<graph::Bend> NodeOf(const state::Registry &r, state::Entity mesh_entity, const action::mesh::Bend &a) {
    return PrimaryFrame(r, mesh_entity).transform([&](const Affine &frame) { return graph::Bend{a.Angle, a.Radius, a.OffsetAngle, a.Center, a.Clamp, ActionCamera(r).Orientation, frame}; });
}
vec3 ActionDirection(const state::Registry &r, vec3 value, bool view_space) {
    return view_space ? ActionCamera(r).Orientation * value : value;
}
std::optional<graph::Extrude> NodeOf(const state::Registry &, state::Entity, const action::mesh::Extrude &a) {
    return graph::Extrude{.Mode = a.Mode, .Offset = a.Offset, .OffsetScale = a.OffsetScale, .AlongNormals = a.AlongNormals};
}
std::optional<graph::Extrude> NodeOf(const state::Registry &r, state::Entity, const action::mesh::Revolve &a) {
    const auto axis = ActionDirection(r, a.Axis, a.ViewSpace);
    return graph::Extrude{.Offset = axis, .OffsetScale = a.Offset, .AlongNormals = false, .Steps = a.Steps, .Angle = a.Angle, .Axis = axis, .Center = a.Center};
}
std::optional<graph::Bisect> NodeOf(const state::Registry &r, state::Entity, const action::mesh::Bisect &a) {
    return graph::Bisect{a.Point, ActionDirection(r, a.Normal, a.ViewSpace), a.ClearInner, a.ClearOuter};
}
std::optional<graph::VertexSlide> NodeOf(const state::Registry &r, state::Entity mesh_entity, const action::mesh::VertexSlide &a) {
    return PrimaryFrame(r, mesh_entity).transform([&](const Affine &frame) { return graph::VertexSlide{.Factor = a.Factor, .Direction = ActionDirection(r, a.Direction, a.ViewSpace), .Even = a.Even, .Flipped = a.Flipped, .Clamp = a.Clamp, .Frame = frame}; });
}
std::optional<graph::EdgeSlide> NodeOf(const state::Registry &r, state::Entity mesh_entity, const action::mesh::EdgeSlide &a) {
    return PrimaryFrame(r, mesh_entity).transform([&](const Affine &frame) { return graph::EdgeSlide{.Factor = a.Factor, .Direction = ActionDirection(r, a.Direction, a.ViewSpace), .Even = a.Even, .Flipped = a.Flipped, .Clamp = a.Clamp, .Frame = frame}; });
}
std::optional<graph::Flatten> NodeOf(const state::Registry &r, state::Entity mesh_entity, const action::mesh::Flatten &a) {
    const auto frame = PrimaryFrame(r, mesh_entity);
    if (!frame && a.Method == action::mesh::FlattenMethod::View) return {};
    return graph::Flatten{a.Method, a.Factor, a.Method == action::mesh::FlattenMethod::View ? ActionCamera(r).Forward() : vec3{0, 0, 1}, a.X, a.Y, a.Z, frame.value_or(Affine{})};
}
std::optional<graph::Knife> NodeOf(const state::Registry &r, state::Entity mesh_entity, const action::mesh::Knife &a) {
    const auto &primaries = r.get<const EditPrimaries>(state::Document).All;
    const auto primary = primaries.find(mesh_entity);
    const auto view = CurrentRenderView(r, FindActiveViewport(r));
    if (!(view.Extent.x > 0.f && view.Extent.y > 0.f) || primary == primaries.end()) return {};
    const auto &camera = view.Camera;
    return graph::Knife{a.Start, a.End, view.Extent, camera.Projection(view.Extent.x / view.Extent.y) * camera.View(), *WorldTransformOf(r, primary->second)};
}
} // namespace

namespace action::mesh {
bool Patches(const Action &action) {
    return std::visit(
        []<typename A>(const A &) {
            if constexpr (requires(const state::Registry &r, const A &a) { NodeOf(r, state::Null, a); }) return std::same_as<decltype(NodeOf(std::declval<const state::Registry &>(), state::Null, std::declval<const A &>())), A>;
            else return false;
        },
        action
    );
}

std::vector<state::Entity> SelectedEditMeshes(const state::Registry &r, std::optional<uint16_t> staged_kind) {
    std::vector<state::Entity> result;
    const auto element = r.get<const EditMode>(state::Document).Value;
    const auto &meshes = r.Resources.get<const MeshStore>();
    // Preserve selections on meshes outside the object selection.
    for (const auto e : r.get<const SelectionFlags>(state::Document).Meshes) {
        if (!r.all_of<MeshElementSelection>(e) || !HasMesh(r, e)) continue;
        const auto &summary = meshes.GetSelectionSummary(*DrawnStoreId(r, e));
        const bool selected = summary.Mode == element && summary.SelectedCount > 0;
        if (selected || (staged_kind && r.all_of<graph::GeometryGraph>(e) && nodes::StagedResultNode(r, e, *staged_kind) != state::Null)) result.push_back(e);
    }
    return result;
}

void Apply(state::Registry &r, const Action &action) {
    const auto visibility = [&](EditVisibilityOperation operation) {
        std::vector<uint32_t> ids;
        for (const auto &[entity, object] : r.get<const EditPrimaries>(state::Document).All) {
            if (HasMesh(r, entity)) ids.push_back(*DrawnStoreId(r, entity));
        }
        if (EditVisibility(r, ids, r.get<const EditMode>(state::Document).Value, operation)) {
            r.Resources.get<GpuSceneState>().EditSelectionDirty = true;
            for (const auto &[entity, object] : r.get<const EditPrimaries>(state::Document).All) {
                r.remove<MeshActiveElement>(entity);
                if (!HasMesh(r, entity)) continue;
                ReopenSourceState(r, entity);
                nodes::CaptureActiveSelection(r, entity);
            }
        }
    };
    std::visit(
        [&]<typename A>(const A &a) {
            if constexpr (requires { NodeOf(r, state::Null, a); }) {
                using N = decltype(std::optional{NodeOf(r, state::Null, a)})::value_type;
                for (const auto e : SelectedEditMeshes(r, graph::KindOf<N>)) {
                    auto parameters = std::optional{NodeOf(r, e, a)};
                    if (!parameters) continue;
                    // Update the initial node's parameters unless restoring the stage base removed it.
                    const auto staged = nodes::StagedResultNode(r, e, graph::KindOf<N>);
                    const auto node = staged != state::Null ? staged : nodes::AppendNode(r, e, graph::KindOf<N>);
                    if (node == state::Null) break;
                    if constexpr (requires { &N::Reference; }) parameters->Reference = r.get<const N>(node).Reference;
                    r.replace<N>(node, std::move(*parameters));
                    if (staged != state::Null) continue;
                    r.emplace<graph::StagedNode>(node);
                    r.remove<MeshActiveElement>(e);
                }
                if (Places(a)) r.emplace_or_replace<StartScreenTransform>(state::Document, TransformGizmo::TransformType::Translate);
            } else if constexpr (std::same_as<A, SelectStrands>) {
                SelectWholeStrands(r, SelectedEditMeshes(r));
            } else if constexpr (std::same_as<A, Boolean>) {
                CombineSelected(r, a);
            } else if constexpr (std::same_as<A, Hide>) {
                visibility(a.Unselected ? EditVisibilityOperation::HideUnselected : EditVisibilityOperation::HideSelected);
            } else if constexpr (std::same_as<A, Reveal>) {
                visibility(a.Select ? EditVisibilityOperation::RevealSelected : EditVisibilityOperation::Reveal);
            } else {
                static_assert(std::same_as<A, Separate>);
                SeparateSelected(r, r.get<const EditPrimaries>(state::Document).All, a.Mode);
            }
        },
        action
    );
}
} // namespace action::mesh
