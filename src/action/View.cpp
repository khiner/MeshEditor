#include "action/View.h"
#include "Camera.h"
#include "MoveTo.h"
#include "Panel.h"
#include "TransformMath.h"
#include "Variant.h"
#include "action/Bone.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "action/Object.h"
#include "animation/Clips.h"
#include "animation/Evaluate.h"
#include "animation/Keying.h"
#include "armature/ArmatureComponents.h"
#include "graph/AudioGraphs.h"
#include "graph/Graph.h"
#include "graph/ModelResults.h"
#include "graph/NodeEditor.h"
#include "graph/NodeTheme.h"
#include "image/ImageEncode.h"
#include "project/Assets.h"
#include "scene/Entity.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "selection/Selection.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionState.h"
#include "timeline/Timeline.h"
#include "timeline/TimelineTheme.h"
#include "ui/InterfaceTheme.h"
#include "viewport/FrameState.h"
#include "viewport/GizmoDrag.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportEvents.h"
#include "viewport/ViewportOps.h"
#include "viewport/ViewportScene.h"

using std::ranges::find;

namespace {
// Capture the selection pivot on the first drag update.
const StartPivot &StartPivotOf(state::Registry &r) {
    if (const auto *pivot = r.try_get<const StartPivot>(state::Document)) return *pivot;
    return r.emplace<StartPivot>(state::Document, TransformPivot(r));
}

// Gizmo deltas are absolute from the grab. Reset just the edited locals, sampling animation at the live frame.
void BeginLocalStep(state::Registry &r, state::Entity e, double seconds) {
    const double frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    auto *start = r.try_edit<StartLocal>(e);
    if (!start) {
        auto &s = r.emplace<StartLocal>(e);
        s.Rest = r.get<const Transform>(e);
        if (auto *stack = r.try_get<const TransformStack>(e)) s.Stack = *stack;
        if (auto *edit = r.try_get<const UnkeyedPose>(e)) s.Pending = *edit;
        s.Frame = frame;
        return;
    }
    if (start->Frame != frame) start->Pending.reset();
    r.replace_if_changed(e, start->Rest);
    const auto restore = [&]<typename T>(const std::optional<T> &value) {
        if (!value) r.remove<T>(e);
        else if (r.stores<T>(e)) r.patch<T>(e, [&](T &v) { v = *value; });
        else r.emplace<T>(e, *value);
    };
    restore(start->Stack);
    restore(start->Pending);
    if (auto *pose = r.try_edit<PosedLocal>(e)) {
        if (auto v = animation::EvaluatePose(&start->Rest, ChannelsOf(animation::ActiveClip(r, e)), seconds, r.try_get<const UnkeyedPose>(e))) pose->Value = *v;
    }
}

template<typename C> void PatchView(state::Registry &r, state::Entity viewport, auto &&fn) {
    if (r.all_of<C>(viewport)) r.patch<C>(viewport, fn);
}
// Leave camera view before patching to continue from the camera's pose.
void PatchCamera(state::Registry &r, state::Entity viewport, auto &&fn) {
    if (!r.all_of<ViewCameraState>(viewport)) return;
    const auto shown = ViewCameraOf(r, viewport);
    r.patch<ViewCameraState>(viewport, [&](ViewCameraState &s) {
        LeaveLookThrough(s, shown);
        fn(s.Active);
    });
}
void PatchCameraStopped(state::Registry &r, state::Entity viewport, auto &&fn) {
    PatchCamera(r, viewport, [&](ViewCamera &c) {
        fn(c);
        c.StopMoving();
    });
}
} // namespace

namespace graph {
NodeTarget ChildGraph(const state::Registry &r, state::Entity item) {
    if (item == state::Document || !r.valid(item)) return {};
    if (r.all_of<SubgraphNode, GraphNode>(item)) return {item, state::Null, true};
    if (const auto *instance = r.try_get<const Instance>(item)) return {instance->Primary().Subgraph};
    if (r.any_of<GraphNodes, Scene, ArmatureObject, SubgraphItems>(item)) return {item};
    if (const auto mesh = GetMeshEntity(r, item); r.all_of<GeometryGraph>(mesh)) return {mesh, item};
    return {};
}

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
    ++panel.Navigation;
}
} // namespace graph

namespace action::view {
void NavigateCanvas::Apply(vec2 &offset, float &zoom) const {
    offset += Pan;
    const auto next = std::clamp(zoom * Scale, .25f, 3.f);
    if (next != zoom) offset = Anchor - ((Anchor - offset) / zoom) * next;
    zoom = next;
    offset = {std::min(offset.x, 0.f), std::min(offset.y, 0.f)};
}

static void OpenGraph(const state::Registry &r, NodesPanel &panel, EnterGraph request) {
    using namespace graph;
    const auto item = request.Target;
    if (item != state::Null && !r.valid(item)) return;
    const auto &canvas = panel.Canvas;
    switch (request.Via) {
        case EnterGraph::Direct: return graph::EnterGraph(panel, item);
        case EnterGraph::Node: {
            const auto target = ChildGraph(r, item);
            if (target.Graph == state::Null) return;
            if (!target.Nested) return graph::EnterGraph(panel, target.Graph, target.Object);
            auto path = canvas.Path;
            path.push_back(item);
            return graph::EnterGraph(panel, canvas.Path.empty() ? GraphOf(r, item) : canvas.Root, canvas.Object, std::move(path));
        }
        case EnterGraph::Breadcrumb: {
            const auto root = canvas.Path.empty() ? EditorGraph(r, panel) : canvas.Root;
            const auto at = std::ranges::find(canvas.Path, item);
            if (at == canvas.Path.end() && item != root) return;
            const auto end = at == canvas.Path.end() ? canvas.Path.begin() : at + 1;
            return graph::EnterGraph(panel, root, r.all_of<Subgraph>(root) ? state::Null : canvas.Object, {canvas.Path.begin(), end});
        }
        case EnterGraph::Reveal:
            if (const auto owner = ItemGraph(r, item); EditorGraph(r, panel) != owner) graph::EnterGraph(panel, owner, r.all_of<BoneIndex>(item) ? FindArmatureObject(r, item) : state::Null);
            return;
    }
}

void Apply(state::Registry &r, const Action &action) {
    std::visit(
        overloaded{
            [&](const SetPanelVisible &a) {
                for (auto *panel : AllPanels(r.Resources.get<PanelsState>()))
                    if (panel->Name == a.Name) panel->Visible = a.Visible;
            },
            [&](SetViewportOpen a) { PatchView<ViewportPanel>(r, a.Viewport, [&](auto &panel) { panel.Open = a.Open; }); },
            [&](StopCameraMotion) {
                for (const auto [viewport, camera] : r.view<const ViewCameraState>().each())
                    if (camera.Active.IsAnimating()) r.patch<ViewCameraState>(viewport, [](auto &state) { state.Active.StopMoving(); });
            },
            [&](EnterGraph a) { OpenGraph(r, r.Resources.get<PanelsState>().Nodes, a); },
            [&](EnterAudioGraph) {
                if (const auto graph = graph::AudioGraphOf(r); graph != state::Null) graph::EnterGraph(r.Resources.get<PanelsState>().Nodes, graph);
            },
            [&](NavigateCanvas a) {
                auto &canvas = r.Resources.get<PanelsState>().Nodes.Canvas;
                a.Apply(canvas.Offset, canvas.Zoom);
            },
            [&](InspectNode a) { r.Resources.get<PanelsState>().Nodes.Canvas.Inspected = a.Node; },
            [&](MarkReportsRead a) {
                auto &reports = r.Resources.get<Reports>();
                reports.Read = std::clamp(a.Through, reports.Read, reports.Log.size());
            },
            [&](RecompileShaders) { r.Resources.get<FrameState>().RecompileShaders = true; },
            [&](AddViewDepth a) {
                const auto encode = [](const ViewportDepthMap &map) {
                    std::vector<std::byte> pixels(map.Nearness.size() * 4u, std::byte{255});
                    for (size_t i = 0u; i < pixels.size(); ++i) {
                        if (i % 4u != 3u) pixels[i] = std::byte{ChannelByte(map.Nearness[i / 4u], false)};
                    }
                    return EncodeImagePngRgba8(pixels, map.Extent.Width, map.Extent.Height, "View Depth");
                };
                const auto asset = ReadbackViewportDepth(r, a.Viewport).and_then(encode).and_then([&](const auto &png) { return r.Resources.get<project::Assets>().Store("View Depth.png", png); });
                if (asset) Post(object::AddImage{*asset});
                else Fail(r, std::format("The view's depth was not added: {}", asset.error()));
            },
            [&](const RequestViewImage &a) {
                const auto map = ReadbackViewportDepth(r, a.Viewport);
                if (!map) Fail(r, std::format("The image was not generated: {}", map.error()));
                else if (!graph::RequestViewImage(r, map->Nearness, map->Extent, a.Prompt, a.Seed)) Fail(r, "The image was not generated. Check the prompt and that the image model is installed.");
            },
            [&](const SetPropertySearch &a) { r.Resources.get<PanelsState>().Nodes.PropertySearch = a.Text; },
            [&](const PinObject &a) {
                if (a.Object == state::Null || r.all_of<ObjectKind>(a.Object)) r.edit<WorkspaceFocus>(state::Document).PinnedObject = a.Object;
            },
            [&](const FocusViewport &a) {
                if (r.all_of<ViewportScene>(a.Viewport)) r.edit<WorkspaceFocus>(state::Document).Viewport = a.Viewport;
            },
            [&](const SetInteractionMode &a) { ::SetInteractionMode(r, a.Mode); },
            [&](CycleInteractionMode) {
                const auto interaction_mode = r.get<const Interaction>(state::Document).Mode;
                constexpr auto &modes = field::EnumValues<InteractionMode>;
                auto it = find(modes, interaction_mode);
                for (size_t i = 0; i < modes.size(); ++i) {
                    if (++it == modes.end()) it = modes.begin();
                    if (::SetInteractionMode(r, *it)) break;
                }
            },
            [&](const SetEditMode &a) { r.emplace_or_replace<PendingSetEditMode>(state::Document, a.Mode); },
            [&](const EnterLookThroughCamera &a) {
                const auto e = a.Camera;
                if (!r.valid(e) || !r.all_of<CameraOptics>(e)) return;
                const auto wt = ToTransform(*WorldTransformOf(r, e));
                PatchView<ViewCameraState>(r, a.Viewport, [&](ViewCameraState &s) {
                    SetLookThrough(r, s, e);
                    s.Active.AnimateToLookThrough(wt.P, wt.R, 1.f);
                });
            },
            [&](const ExitLookThroughCamera &a) { PatchView<ViewCameraState>(r, a.Viewport, [](ViewCameraState &s) { ClearLookThrough(s); }); },
            [&](const SetLookThroughCamera &a) {
                const auto *world = WorldTransformOf(r, a.Entity);
                if (!world || !r.all_of<CameraOptics>(a.Entity)) return;
                PatchView<ViewCameraState>(r, a.Viewport, [&](ViewCameraState &s) {
                    SetLookThrough(r, s, a.Entity);
                    s.Output = a.Output;
                    s.Active = ViewCamera{world->P, RotationOf(*world), ViewLens(r.get<const CameraOptics>(a.Entity))};
                });
            },
            [&](const SetViewportScene &a) {
                if (r.all_of<Scene>(a.Scene) && r.all_of<ViewportScene>(a.Viewport)) r.replace<ViewportScene>(a.Viewport, a.Scene);
            },
            [&](const OrbitViewCamera &a) { PatchCamera(r, a.Viewport, [&](ViewCamera &c) { c.RotateBy(a.DeltaRad); }); },
            [&](const ZoomViewCamera &a) { PatchCamera(r, a.Viewport, [&](ViewCamera &c) { c.ZoomBy(a.Factor); }); },
            [&](const SetStudioEnvironment &a) { PatchView<StudioEnvironment>(r, a.Viewport, [&](StudioEnvironment &s) { s.Name = a.Name; }); },
            [&](AddViewport) {
                const auto viewport = r.create();
                r.emplace<ViewportScene>(viewport, FrameScene(r));
                EmplaceUniqueName(r, viewport, "Viewport");
            },
            [&](const RemoveViewport &a) {
                if (r.all_of<ViewportScene>(a.Viewport) && r.view<const ViewportScene>().size() > 1) r.destroy(a.Viewport);
            },
            [&](const ResetViewCamera &a) { PatchCameraStopped(r, a.Viewport, [](ViewCamera &c) { c = Defaults::ViewCamera; }); },
            [&](ResetViewportTheme) { r.emplace_or_replace<ViewportTheme>(state::Document, Defaults::ViewportTheme); },
            [&](ResetNodeTheme) { r.replace<graph::NodeTheme>(state::Document, graph::NodeTheme{}); },
            [&](ResetInterfaceTheme) { r.replace<InterfaceTheme>(state::Document, InterfaceTheme{}); },
            [&](ResetTimelineTheme) { r.replace<TimelineTheme>(state::Document, TimelineTheme{}); },
            [&](const ResetPbrLighting &a) {
                static constexpr PBRViewportLighting Defaults{false, false, 1.f, 0.f, 0.5f, 0.f, true};
                if (a.Rendered) PatchView<RenderedLighting>(r, a.Viewport, [](RenderedLighting &l) { l = {Defaults}; });
                else PatchView<MaterialPreviewLighting>(r, a.Viewport, [](MaterialPreviewLighting &l) { l = {Defaults}; });
            },
            [&](const SetWorkspaceLights &a) { PatchView<WorkspaceLights>(r, a.Viewport, [&](WorkspaceLights &l) { l = *a.Value; }); },
            [&](const SetViewCameraTarget &a) { PatchCameraStopped(r, a.Viewport, [&](ViewCamera &c) { c.Target = a.Target; }); },
            [&](const SetViewCameraLens &a) { PatchCameraStopped(r, a.Viewport, [&](ViewCamera &c) { c.Data = a.Data; }); },
            [&](const SetViewCameraTargetDirection &a) { PatchCamera(r, a.Viewport, [&](ViewCamera &c) { c.SetTargetDirection(a.Direction); }); },
            [&](const MoveOp &a) {
                r.patch<TransformStack>(a.Entity, [&](auto &stack) {
                    MoveTo(stack.Order.begin() + a.From, stack.Order.begin() + a.To);
                });
            },
            [&](const RenameOp &a) {
                const auto &s = r.get<const TransformStack>(a.Entity);
                if (a.Index >= s.Order.size()) return;
                const auto &op = s.At(s.Order[a.Index]);
                const auto &name = a.Name;
                if (s.Contains(op.Kind, name)) return;
                for (auto part : name | std::views::split(':')) {
                    if (part.empty() || std::isdigit(uint8_t(part.front()))) return;
                    if (!std::ranges::all_of(part, [](unsigned char c) { return std::isalnum(c) || c == '_'; })) return;
                }
                r.patch<TransformStack>(a.Entity, [&](auto &stack) { stack.At(s.Order[a.Index]).Suffix = name; });
            },
            [&](const EditOp &a) {
                const auto e = a.Entity;
                using enum EditOp::Command;
                if (a.What == Reset) {
                    if (r.all_of<ResetTransform>(e)) r.remove<ResetTransform>(e);
                    else r.emplace<ResetTransform>(e);
                    return;
                }
                if (a.What == Value) {
                    SetOpValue(r, e, a.Index, a.Data);
                    return;
                }
                auto &s = r.get_or_emplace<TransformStack>(e);
                const auto i = a.Index;
                auto &order = s.Order;
                if (a.What == Add || a.What == Pivot) {
                    if (a.What == Pivot) {
                        const bool translated = !order.empty() && s.At(order.front()).Kind == OpKind::Translate;
                        const auto index = s.Insert(translated ? 1 : 0, OpKind::Translate, "pivot");
                        order.push_back({index, true});
                    } else {
                        const bool pivot = !order.empty() && order.back().Inverse && s.At(order.back()).Kind == OpKind::Translate && s.Paired(order.back());
                        s.Insert(order.size() - pivot, a.Kind);
                    }
                } else if (i < order.size()) {
                    const auto ref = order[i];
                    auto &op = s.At(ref);
                    if (a.What == EulerOrder && HasEulerOrder(op.Kind) && HasEulerOrder(a.Kind)) {
                        if (!s.Contains(a.Kind, op.Suffix)) op.Kind = a.Kind;
                    } else if (a.What == Inverse) {
                        if (!s.Paired(ref)) order.push_back({ref.Index, !ref.Inverse});
                    } else if (a.What == Remove || a.What == RemovePair) {
                        if (a.What == RemovePair) std::erase_if(order, [&](auto o) { return o.Index == ref.Index; });
                        else order.erase(order.begin() + i);
                        if (!std::ranges::contains(order, ref.Index, &OpRef::Index)) {
                            ClearOpEdit(r, e, op.Id);
                            ::animation::RemoveTransformChannels(r, e, op.Id);
                            s.Values.erase(s.Values.begin() + ref.Index);
                            for (auto &o : order)
                                if (o.Index > ref.Index) --o.Index;
                        }
                    }
                }
                if (order.empty()) r.remove<TransformStack>(e);
                else r.patch<TransformStack>(e);
            },
            [&]<class A>(const A &a)
                requires(std::same_as<A, TransformSelection> || std::same_as<A, RotateSelection>)
            {
                const bool bone_edit_mode = IsBoneEditMode(r);
                const auto &root_selected = r.get<const TransformRoots>(state::Document).Roots;

                const auto &pivot = StartPivotOf(r);
                Transform td;
                if constexpr (std::same_as<A, TransformSelection>) td = a.Delta;
                else td.R = AngleAxis(a.Angle, a.Axis);
                const auto seconds = ::animation::CurrentSeconds(r);
                const auto basis = ToMat3(pivot.R), rotation = ToMat3(td.R);
                const auto linear = td.S == vec3{1} ? rotation : rotation * basis * ToAffine(Transform{.S = td.S}).Linear * Transpose(basis);
                const Affine motion{linear, td.P + pivot.P - linear * pivot.P};

                std::vector<std::pair<state::Entity, Transform>> locals;
                const auto make_local = [&](state::Entity e, const Transform &world, const Transform &pd) {
                    Transform local{.P = Conjugate(pd.R) * ((world.P - pd.P) / pd.S), .R = Conjugate(pd.R) * world.R, .S = r.all_of<ScaleLocked>(e) ? ComposedLocal(r, e)->S : world.S / pd.S};
                    locals.emplace_back(e, local);
                };
                const auto move_bone_point = [&](vec3 p) {
                    return td.P + pivot.P + Rotate(td.R, pivot.R * (Conjugate(pivot.R) * (p - pivot.P) * td.S));
                };
                for (const auto e : root_selected) {
                    if (!bone_edit_mode && !r.all_of<BoneDelta>(e)) {
                        if (r.Resources.get<FrameState>().GestureOpen) BeginLocalStep(r, e, seconds);
                        const auto parent = ParentWorld(r, e);
                        if (!Invertible(parent)) {
                            action::Fail(r, "Cannot solve a world transform under a collapsed parent. Edit the local operation directly.");
                            continue;
                        }
                        const auto inverse = Inverse(parent);
                        vec3 turn{};
                        if constexpr (std::same_as<A, RotateSelection>) {
                            turn = Normalize(inverse.Linear * a.Axis) * (Determinant(parent.Linear) < 0 ? -a.Angle : a.Angle);
                        }
                        auto delta = motion;
                        if (r.all_of<ScaleLocked>(e)) {
                            const auto x = TransformPoint(parent, LocalAffine(r, e)->P);
                            delta.Linear = rotation;
                            delta.P += (linear - delta.Linear) * x;
                        }
                        const auto correction = linear == mat3{1.f} ? Affine{mat3{1.f}, inverse.Linear * td.P} : inverse * delta * parent;
                        OffsetLocal(r, e, correction, seconds, turn);
                        continue;
                    }
                    // Capture the displayed bone and its unconstrained delta before committing the batch.
                    const auto *start = r.try_get<const StartBone>(e);
                    if (!start) start = &r.emplace<StartBone>(e, ToTransform(*WorldTransformOf(r, e)), ToTransform(ParentWorld(r, e)), r.get<const BoneDelta>(e).Value, r.get<const BoneDisplayScale>(e).Value);
                    const auto &ts_e = start->World;
                    const auto pd = bone_edit_mode ? ToTransform(ParentWorld(r, e)) : start->Parent;
                    if (bone_edit_mode) {
                        const auto &parts = r.get<const BoneSelection>(e);
                        if (!parts.Body && parts.Tip != parts.Root) {
                            const float bone_length = start->Length;
                            const auto start_head = ts_e.P;
                            const auto start_tail = start_head + Rotate(ts_e.R, vec3{0, bone_length, 0});
                            const auto new_head = parts.Tip ? start_head : move_bone_point(start_head);
                            const auto new_tail = parts.Root ? start_tail : move_bone_point(start_tail);
                            const auto dir = new_tail - new_head;
                            const auto new_length = Length(dir);
                            constexpr float eps = 1e-6f;
                            const auto new_world_rot = new_length > eps ? Rotation(Normalize(Rotate(ts_e.R, vec3{0, 1, 0})), dir / new_length) * ts_e.R : ts_e.R;
                            r.store<BoneDisplayScale>(e, std::max(new_length, eps));
                            make_local(e, {new_head, new_world_rot, ts_e.S}, pd);
                            continue;
                        }
                    }
                    const bool frozen = !bone_edit_mode && r.all_of<ScaleLocked>(e);
                    const auto position = frozen ? td.P + pivot.P + Rotate(td.R, ts_e.P - pivot.P) : move_bone_point(ts_e.P);
                    make_local(e, {position, Normalize(td.R * ts_e.R), bone_edit_mode || frozen ? ts_e.S : td.S * ts_e.S}, pd);
                }

                if (!locals.empty()) CommitEditedLocals(r, locals);
            },
            [&](const TransformElements &a) {
                const auto &pivot = StartPivotOf(r);
                const auto &primaries = r.get<const EditPrimaries>(state::Document).Transformable;
                if (a.Delta != Transform{}) {
                    for (const auto mesh_entity : mesh::SelectedEditMeshes(r)) {
                        const auto primary = primaries.find(mesh_entity);
                        if (primary == primaries.end()) continue;
                        if (const auto staged = nodes::StagedResultNode(r, mesh_entity, graph::KindOf<graph::Extrude>); staged != state::Null && a.Delta.R == quat{1.f, 0.f, 0.f, 0.f} && a.Delta.S == vec3{1.f}) {
                            const auto frame = *WorldTransformOf(r, primary->second);
                            r.patch<graph::Extrude>(staged, [&](auto &p) {
                                p.Offset = Inverse(frame.Linear) * a.Delta.P;
                                p.OffsetScale = 1.f;
                                p.AlongNormals = false;
                            });
                            continue;
                        }
                        if (const auto staged = nodes::StagedResultNode(r, mesh_entity, graph::KindOf<graph::TransformElements>); staged != state::Null) {
                            r.patch<graph::TransformElements>(staged, [&](auto &p) { p.Delta = a.Delta; });
                            continue;
                        }
                        const auto node = nodes::AppendNode(r, mesh_entity, graph::KindOf<graph::TransformElements>);
                        if (node == state::Null) return;
                        const auto &target = r.get<const ShapeTarget>(state::Document);
                        r.replace<graph::TransformElements>(node, a.Delta, pivot.P, *WorldTransformOf(r, primary->second), vec3{}, false, target.Mesh == mesh_entity ? target.Id : 0u);
                        r.emplace<graph::StagedNode>(node);
                    }
                }
                r.emplace_or_replace<PendingTransform>(state::Document, a.Delta.P);
            },
            [&](const SetActiveTool &a) {
                using Tool = SetActiveTool::Tool;
                using TT = TransformGizmo::Type;
                const auto type = a.Value == Tool::SelectBox || a.Value == Tool::SelectClick ? TT::None :
                    a.Value == Tool::Translate                                               ? TT::Translate :
                    a.Value == Tool::Rotate                                                  ? TT::Rotate :
                    a.Value == Tool::Scale                                                   ? TT::Scale :
                                                                                               TT::Universal;
                r.patch<TransformGizmoState>(state::Document, [&](auto &s) { s.Config.Type = type; });
                if (a.Value == Tool::SelectBox || a.Value == Tool::SelectClick) {
                    const auto g = a.Value == Tool::SelectBox ? SelectionGesture::Box : SelectionGesture::Click;
                    r.patch<BoxSelectState>(state::Document, [&](auto &b) { b.Gesture = g; });
                }
            },
            [&](const LatchTransform &a) {
                // Phase::Cancel has already restored the gesture base.
                r.emplace_or_replace<StartScreenTransform>(state::Document, a.Value);
            },
            [&](const SetViewportShading &a) {
                PatchView<ViewportDisplay>(r, a.Viewport, [&](ViewportDisplay &d) {
                    d.ViewportShading = a.Mode;
                    if (a.Mode != ViewportShadingMode::Wireframe) d.FillMode = a.Mode;
                });
            },
            [&](const ToggleXRay &a) {
                PatchView<ViewportDisplay>(r, a.Viewport, [](ViewportDisplay &d) {
                    if (d.ViewportShading == ViewportShadingMode::Wireframe) d.XRayWireframe = !d.XRayWireframe;
                    else d.XRaySolid = !d.XRaySolid;
                });
            },
            },
            action
    );
}
} // namespace action::view
