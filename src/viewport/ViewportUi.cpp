#include "viewport/ViewportUi.h"

#include "Camera.h"
#include "FileDialog.h"
#include "Panel.h"
#include "TransformMath.h"
#include "action/Animation.h"
#include "action/Audio.h"
#include "action/Bone.h"
#include "action/Io.h"
#include "action/Object.h"
#include "action/Scene.h"
#include "action/Selection.h"
#include "action/Timeline.h"
#include "action/View.h"
#include "audio/AudioSystem.h"
#include "audio/SoundVertices.h"
#include "gizmo/GizmoInteraction.h"
#include "gizmo/TransformGizmo.h"
#include "graph/Graph.h"
#include "mesh/MeshPipelines.h"
#include "mesh/MeshStore.h"
#include "mesh/Neighborhood.h"
#include "mesh/SelectedChains.h"
#include "project/Project.h"
#include "render/HdriRefs.h"
#include "render/ObjectGeometry.h"
#include "scene/Instance.h"
#include "scene/SceneControlsUi.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "ui/ChoiceCombo.h"
#include "ui/CtrlShortcut.h"
#include "ui/DashedLine.h"
#include "ui/FieldEdit.h"
#include "ui/InterfaceTheme.h"
#include "ui/InterfaceUi.h"
#include "viewport/FrameState.h"
#include "viewport/InteractionComponents.h"
#include "viewport/RenderExtent.h"
#include "viewport/ScreenSpace.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportIcons.h"
#include "viewport/ViewportOps.h"
#include "viewport/VolumeRender.h"

#include "gizmo/OrientationGizmo.h"

using numeric::Min;

using namespace ImGui;
using EyeAction = action::scene::SetViewportVisibility;

rect ViewportImageRect(const state::Registry &r, state::Entity viewport) {
    const auto extent = r.get<const ViewportPanel>(viewport).Extent;
    const vec2 full{float(extent.x), float(extent.y)};
    auto size = full;
    if (const auto output = OutputOf(r, viewport); output.Exact) {
        const float aspect = AspectRatio(LookThroughLens(r, viewport, output));
        size = {std::min(full.x, full.y * aspect), std::min(full.y, full.x / aspect)};
    }
    return {std::bit_cast<vec2>(GetCursorScreenPos()) + (full - size) * .5f, size};
}

namespace {
// The image rectangle already accounts for non-square output pixels.
ViewCamera DisplayCamera(const state::Registry &r, state::Entity viewport) {
    auto camera = ViewCameraOf(r, viewport);
    camera.PixelAspect = 1;
    return camera;
}
constexpr vec2 ToVec2(ImVec2 v) { return std::bit_cast<vec2>(v); }
constexpr float WheelOrbitRadPerUnit{0.05f}, WheelZoomStep{1.04f};

std::optional<std::pair<vec2, vec2>> ComputeBoxSelect(vec2 start, vec2 end, rect image) {
    static constexpr float DragThresholdSq{2 * 2};
    if (Distance2(start, end) <= DragThresholdSq) return {};
    const auto [window_pos, logical_size] = image;
    const auto local_min = Max(Min(start, end) - window_pos, vec2{0});
    const auto local_max = Min(Max(start, end) - window_pos, logical_size);
    if (local_min.x > local_max.x || local_min.y > local_max.y) return {};
    return std::pair{local_min / logical_size, local_max / logical_size};
}

void WrapMousePos(const ImRect &wrap_rect, vec2 &accumulated_wrap_mouse_delta) {
    const auto &g = *GImGui;
    // Require two interior frames before another cursor wrap in case the OS fails to move the pointer.
    static uint32_t wrap_guard[2]{};
    ImVec2 mouse_delta{0, 0};
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (g.IO.MousePos[axis] >= wrap_rect.Max[axis] || g.IO.MousePos[axis] <= wrap_rect.Min[axis]) {
            if (wrap_guard[axis]) continue;
            if (g.IO.MousePos[axis] >= wrap_rect.Max[axis]) mouse_delta[axis] = -wrap_rect.GetSize()[axis] + 1;
            else mouse_delta[axis] = wrap_rect.GetSize()[axis] - 1;
            wrap_guard[axis] = 2;
        } else if (wrap_guard[axis]) {
            wrap_guard[axis]--;
        }
    }
    if (mouse_delta != ImVec2{0, 0}) {
        accumulated_wrap_mouse_delta -= ToVec2(mouse_delta);
        TeleportMousePos(g.IO.MousePos + mouse_delta);
    }
}

bool IsSingleClicked(ImGuiMouseButton button) {
    static bool EscapePressed = false;
    if (IsMouseClicked(button)) EscapePressed = false;
    if (IsKeyPressed(ImGuiKey_Escape, false)) EscapePressed = true;
    if (IsMouseReleased(button)) {
        const bool was_escape_pressed = EscapePressed;
        EscapePressed = false;
        if (was_escape_pressed) return false;
    }
    return IsMouseReleased(button) && !IsMouseDragPastThreshold(button);
}

void EmitViewNav(const state::Registry &r, auto &&nav) {
    if (r.Resources.get<const FrameState>().BoxDrag) return;
    action::Emit(std::forward<decltype(nav)>(nav));
}

// A world point's screen position in logical pixels.
vec2 ScreenPx(const mat4 &vp, const rect &viewport_rect, vec3 p) {
    const auto cs = vp * vec4{p, 1.f};
    return viewport_rect.pos + NdcToUv(vec2{cs.x, cs.y} / cs.w) * viewport_rect.size;
}

vec2 ToViewFraction(const state::Registry &r, vec2 screen_px) {
    const auto image = ViewportImageRect(r, FindActiveViewport(r));
    return Clamp((screen_px - image.pos) / Max(image.size, vec2{1}), vec2{0}, vec2{1});
}
vec2 ToRenderPx(const state::Registry &r, vec2 screen_px) {
    const auto viewport = FindActiveViewport(r);
    const auto image = ViewportImageRect(r, viewport);
    const auto extent = RenderExtentPx(r, viewport);
    return (screen_px - image.pos) * vec2{float(extent.x), float(extent.y)} / Max(image.size, vec2{1});
}

void BeginMeshDrag(state::Registry &r, FrameState &frame, MeshOperatorDrag::Op op) {
    const auto viewport_rect = ViewportImageRect(r, FindActiveViewport(r));
    const auto camera = DisplayCamera(r, FindActiveViewport(r));
    const auto vp = camera.Projection(viewport_rect.size.x / viewport_rect.size.y) * camera.View();
    const auto center = EditSelectionCenter(r);
    const auto center_px = ScreenPx(vp, viewport_rect, center);
    // World units per logical pixel at the center, measured along camera right.
    const float pixels = Length(ScreenPx(vp, viewport_rect, center + camera.Basis()[0]) - center_px);
    frame.MeshDrag = MeshOperatorDrag{.Value = op, .StartPx = ToVec2(GetMousePos()), .CenterPx = center_px, .WorldPerPx = pixels > 0.f ? 1.f / pixels : 0.f};
}

action::nodes::AppendSubgraphNode LoopSlide(float factor, vec3 positive, uint32_t reference) {
    return {graph::BuiltinSubgraphId::LoopCutAndSlide, {Words(1u), Words(factor), Words(positive), Words(reference)}};
}
// Return the selected vertex inserted at the picked edge midpoint or InvalidOffset before evaluating the cut.
uint32_t CutVertex(const state::Registry &r, const MeshOperatorDrag &drag) {
    const auto mesh = GetMesh(r, drag.MeshEntity);
    const auto vertices = mesh.VertexValues();
    // Allow rounding at the midpoint and require no original vertex there.
    float nearest = 1e-6f * Dot(drag.Positive, drag.Positive);
    uint32_t found = InvalidOffset;
    r.Resources.get<const MeshStore>().GetSelectedElements(mesh.GetStoreId(), Element::Vertex).ForEach([&](uint32_t vertex) {
        const auto offset = vertices[vertex].Position - drag.Center;
        if (const float distance = Dot(offset, offset); distance <= nearest) {
            nearest = distance;
            found = vertex;
        }
    });
    return found;
}
void BeginLoopSlide(state::Registry &r, FrameState &frame, ElementHit hit) {
    const auto &primaries = r.get<const EditPrimaries>(state::Document).All;
    const auto primary = primaries.find(hit.MeshEntity);
    if (primary == primaries.end()) return;
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &pipelines = GetMeshPipelines(r);
    const auto id = GetMesh(r, hit.MeshEntity).GetStoreId();
    const std::array edge{hit.Handle};
    const auto ends = SelectedEdgeFacts(meshes, pipelines, id, edge, {}).front();
    const auto ends_at = VertexPositions(meshes, id, std::array{ends.From, ends.To});
    const auto from = ends_at[0], to = ends_at[1];
    const auto viewport_rect = ViewportImageRect(r, FindActiveViewport(r));
    const auto camera = DisplayCamera(r, FindActiveViewport(r));
    const auto vp = camera.Projection(viewport_rect.size.x / viewport_rect.size.y) * camera.View();
    const auto &world = *WorldTransformOf(r, primary->second);
    const auto rail = .5f * (ScreenPx(vp, viewport_rect, TransformPoint(world, to)) - ScreenPx(vp, viewport_rect, TransformPoint(world, from)));
    if (action::Begin(action::Phase::Stage)) {
        if (r.get<const EditMode>(state::Document).Value != Element::Edge) action::AddToGesture(action::view::SetEditMode{.Mode = Element::Edge});
        action::AddToGesture(action::selection::ApplyEditElementClick{false, hit});
        action::AddToGesture(LoopSlide(0.f, to - from, InvalidOffset));
    }
    frame.MeshDrag = MeshOperatorDrag{.Value = MeshOperatorDrag::Op::LoopSlide, .StartPx = ToVec2(GetMousePos()), .RailPx = rail, .Positive = to - from, .Center = .5f * (from + to), .MeshEntity = hit.MeshEntity, .Staged = 0.f};
}

void UpdateMeshDrag(state::Registry &r, FrameState &frame) {
    using Op = MeshOperatorDrag::Op;
    auto &drag = *frame.MeshDrag;
    const auto mouse = ToVec2(GetMousePos());
    const bool knife = drag.Value == Op::Knife;
    drag.WheelAccum += knife ? 0.f : std::exchange(frame.PreciseWheelDelta, vec2{0}).y;
    const int steps = int(drag.WheelAccum) + IsKeyPressed(ImGuiKey_Equal, true) - IsKeyPressed(ImGuiKey_Minus, true);
    drag.WheelAccum -= float(int(drag.WheelAccum));
    const auto segments = uint32_t(std::clamp(int64_t(drag.Segments) + steps, int64_t{1}, int64_t{UINT32_MAX}));
    bool changed = std::exchange(drag.Segments, segments) != segments;
    if (drag.Value == Op::Inset && IsKeyPressed(ImGuiKey_I, false)) {
        drag.Individual = !drag.Individual;
        changed = true;
    }
    if (IsKeyPressed(ImGuiKey_Escape, false) || IsMouseClicked(ImGuiMouseButton_Right)) {
        if (drag.Value == Op::LoopSlide) {
            action::Emit(LoopSlide(0.f, drag.Positive, drag.Reference), action::Phase::Stage);
            action::Commit();
        } else if (drag.Staged) {
            action::Cancel();
        }
        frame.MeshDrag.reset();
        return;
    }
    // Finish modal operations on release before picking unused edges.
    if (IsMouseReleased(ImGuiMouseButton_Left)) {
        if (drag.Staged) action::Commit();
        frame.MeshDrag.reset();
        return;
    }
    if (knife) {
        const auto end = ToRenderPx(r, mouse), start = ToRenderPx(r, drag.StartPx);
        const float length = Length(end - start);
        if (length <= 0.f || drag.Staged == length) return;
        action::Emit(action::mesh::Knife{.Start = start, .End = end}, action::Phase::Stage);
        drag.Staged = length;
        return;
    }
    if (drag.Value == Op::LoopSlide) {
        // Wait for cut evaluation to orient slide sides at the new vertex on the picked edge.
        if (drag.Reference == InvalidOffset) drag.Reference = CutVertex(r, drag);
        if (drag.Reference == InvalidOffset) return;
        const float length = Dot(drag.RailPx, drag.RailPx);
        const float factor = length > 0.f ? std::clamp(Dot(mouse - drag.StartPx, drag.RailPx) / length, -1.f, 1.f) : 0.f;
        if (drag.Staged == factor) return;
        action::Emit(LoopSlide(factor, drag.Positive, drag.Reference), action::Phase::Stage);
        drag.Staged = factor;
        return;
    }
    const float travel = Length(mouse - drag.CenterPx) - Length(drag.StartPx - drag.CenterPx);
    const float value = std::max((drag.Value == Op::Inset ? -travel : travel) * drag.WorldPerPx, 0.f);
    if ((value <= 0.f && !drag.Staged) || (drag.Staged == value && !changed)) return;
    if (drag.Value == Op::Inset) {
        action::Emit(action::mesh::Inset{.Thickness = value, .Depth = 0.f, .Individual = drag.Individual, .Even = true}, action::Phase::Stage);
    } else {
        action::Emit(action::mesh::Bevel{.Width = value, .Segments = drag.Segments, .Vertices = drag.Value == Op::BevelVertices}, action::Phase::Stage);
    }
    drag.Staged = value;
}

PointView ActivePoints(const state::Registry &r) {
    const auto entity = ViewportMesh(r);
    if (entity == state::Null) return {};
    const auto &store = r.Resources.get<const MeshStore>();
    const auto id = DrawnStoreId(r, entity);
    return id ? store.Points(*id) : PointView{};
}

void DrawMeshOperatorMenus(state::Registry &r, std::optional<ImVec2> anchor) {
    using namespace action::mesh;
    const auto op = [](const char *label, auto a, action::Phase phase = action::Phase::Record) {
        if (MenuItem(label)) action::Emit(std::move(a), phase);
    };
    const auto submenu = [](const char *label, auto items) {
        if (!BeginMenu(label)) return;
        items();
        EndMenu();
    };
    const auto merge_items = [&] {
        for (size_t i = 0; i < field::EnumCount<MergeMode>; ++i) op(field::EnumLabels<MergeMode>[i], Merge { field::EnumValues<MergeMode>[i] });
    };
    const auto separate_items = [&] {
        op("Selection", Separate{});
        op("By Loose Parts", Separate{SeparateMode::LooseParts});
        op("By Material", Separate{SeparateMode::Material});
    };
    const auto points = ActivePoints(r);
    const auto delete_items = [&] {
        if (points) {
            op(points->Curves ? "Delete Controls" : "Delete Points", action::mesh::Delete{});
            return;
        }
        for (size_t i = 0; i < 5; ++i) op(field::EnumLabels<DeleteMode>[i], action::mesh::Delete { field::EnumValues<DeleteMode>[i] });
        Separator();
        op("Dissolve Vertices", Dissolve{DissolveMode::Vertices});
        op("Dissolve Edges", Dissolve{DissolveMode::Edges});
        op("Dissolve Faces", Dissolve{DissolveMode::Faces});
        op("Limited Dissolve", Dissolve{DissolveMode::Limited});
        Separator();
        op("Edge Collapse", Merge{MergeMode::Collapse});
        op("Edge Loops", Dissolve{DissolveMode::Edges});
    };
    const auto vertex_items = [&] {
        if (points) {
            if (points->Curves) {
                op("Select Whole Strands", SelectStrands{});
                op("Reverse Strands", ReverseCurves{});
                if (points->Basis == PointBasis::Linear || points->Basis == PointBasis::Bezier) op("Split Spans", SubdivideCurve{});
                if (points->Basis == PointBasis::Hermite) op("Set Tangent", SetCurveTangent{});
            }
            if (points->Basis != PointBasis::Gaussians) op("Set Radius", SetRadius{});
            op("Duplicate", action::mesh::Duplicate{}, action::Phase::Stage);
            delete_items();
            return;
        }
        op("Extrude Vertices", Extrude{ExtrudeMode::Vertices}, action::Phase::Stage);
        op("Smooth Vertices", SmoothVertices{});
        op("Curve Between Selected", CurveBetweenSelected{});
        op("To Circle", Circularize{});
        op("Flatten", Flatten{});
        op("Randomize", Randomize{});
        op("Vertex Slide", VertexSlide{.ViewSpace = true});
        op("To Sphere", ToSphere{});
        op("Push/Pull", PushPull{});
        op("Shear", Shear{});
        op("Warp", Warp{});
        op("Bend", Bend{});
        op("Shrink/Fatten", ShrinkFatten{});
        op("Bevel Vertices", Bevel{.Vertices = true});
        op("New Edge/Face from Vertices", Fill{});
        op("Connect Vertex Path", ConnectVertices{});
        op("Rip Vertices", EdgeSplit{.SelectCopies = true}, action::Phase::Stage);
        Separator();
        submenu("Merge Vertices", merge_items);
        submenu("Separate", separate_items);
        op("Dissolve Vertices", Dissolve{DissolveMode::Vertices});
        Separator();
        op("Mark Sharp", action::object::SetSelectedSharp{Element::Vertex, true});
        op("Clear Sharp", action::object::SetSelectedSharp{Element::Vertex, false});
    };
    const auto edge_items = [&] {
        op("Edge Slide", EdgeSlide{.ViewSpace = true});
        op("Space Evenly", SpaceEvenly{});
        op("Relax Edge Loops", RelaxEdgeLoops{});
        op("Curve Between Selected", CurveBetweenSelected{});
        op("To Circle", Circularize{});
        op("Flatten", Flatten{});
        op("Extrude Edges", Extrude{ExtrudeMode::Edges}, action::Phase::Stage);
        op("Bevel Edges", Bevel{});
        op("Bridge Edge Loops", BridgeEdgeLoops{});
        op("Loop Cut", action::nodes::AppendSubgraphNode{graph::BuiltinSubgraphId::LoopCut});
        op("Loop Cut and Slide", action::nodes::AppendSubgraphNode{graph::BuiltinSubgraphId::LoopCutAndSlide});
        op("Subdivide", Subdivide{});
        op("Un-Subdivide", Unsubdivide{});
        op("Simplify", Simplify{});
        Separator();
        op("Rotate Edge", EdgeRotate{});
        op("Edge Split", EdgeSplit{});
        op("Rip", EdgeSplit{.SelectCopies = true}, action::Phase::Stage);
        op("Dissolve Edges", Dissolve{DissolveMode::Edges});
        Separator();
        op("Mark Sharp", action::object::SetSelectedSharp{Element::Edge, true});
        op("Clear Sharp", action::object::SetSelectedSharp{Element::Edge, false});
    };
    const auto face_items = [&] {
        op("Extrude Faces", Extrude{ExtrudeMode::Region}, action::Phase::Stage);
        op("Extrude Individual Faces", Extrude{ExtrudeMode::FacesIndividual}, action::Phase::Stage);
        op("Inset Faces", Inset{});
        op("Poke Faces", Poke{});
        op("Make Planar Faces", MakePlanarFaces{});
        op("To Circle", Circularize{});
        op("Flatten", Flatten{});
        op("Shrink/Fatten", ShrinkFatten{});
        op("Split Non-Planar Faces", SplitFaces{SplitTarget::Planar});
        op("Split Concave Faces", SplitFaces{SplitTarget::Convex});
        op("Triangulate Faces", SplitFaces{});
        op("Beautify Faces", BeautifyFaces{});
        op("Tris to Quads", TrisToQuads{});
        op("Solidify Faces", Solidify{});
        op("Wireframe", Wireframe{});
        Separator();
        op("Rotate UVs", CycleCornerAttribute{});
        op("Reverse UVs", CycleCornerAttribute{.Cycle = CornerCycle::Reverse});
        op("Rotate Colors", CycleCornerAttribute{.Attribute = CornerAttribute::Colors});
        op("Reverse Colors", CycleCornerAttribute{.Attribute = CornerAttribute::Colors, .Cycle = CornerCycle::Reverse});
        Separator();
        op("Fill", Fill{});
        op("Grid Fill", GridFill{});
        op("Fill Holes", action::nodes::AppendSubgraphNode{graph::BuiltinSubgraphId::FillHoles});
        Separator();
        op("Flip Normals", FlipNormals{});
        op("Recalculate Outside", RecalculateNormals{});
        op("Dissolve Faces", Dissolve{DissolveMode::Faces});
        Separator();
        op("Shade Smooth", action::object::SetSelectedSharp{Element::Face, false});
        op("Shade Flat", action::object::SetSelectedSharp{Element::Face, true});
    };
    const auto cleanup_items = [&] {
        op("Delete Loose", action::mesh::Delete{DeleteMode::Loose});
        op("Degenerate Dissolve", Dissolve{DissolveMode::Degenerate});
        op("Limited Dissolve", Dissolve{DissolveMode::Limited});
        op("Merge by Distance", Merge{MergeMode::ByDistance});
        op("Fill Holes", action::nodes::AppendSubgraphNode{graph::BuiltinSubgraphId::FillHoles});
    };
    const auto mesh_items = [&] {
        if (points) {
            vertex_items();
            Separator();
            op("Hide Selected", action::mesh::Hide{});
            op("Reveal", action::mesh::Reveal{});
            return;
        }
        const auto center = EditSelectionCenter(r);
        op("Duplicate", action::mesh::Duplicate{}, action::Phase::Stage);
        op("Extrude Region", Extrude{}, action::Phase::Stage);
        op("Split", Split{});
        submenu("Separate", separate_items);
        Separator();
        op("Bisect", Bisect{.Point = center, .ViewSpace = true});
        op("Symmetrize", action::nodes::AppendSubgraphNode{graph::BuiltinSubgraphId::Symmetrize});
        op("Snap to Symmetry", SnapSymmetry{});
        Separator();
        op("Hide Selected", action::mesh::Hide{});
        op("Hide Unselected", action::mesh::Hide{true});
        op("Reveal", action::mesh::Reveal{});
        op("Revolve", Revolve{.Center = center, .ViewSpace = true});
        op("Convex Hull", ConvexHull{});
        Separator();
        submenu("Vertex", vertex_items);
        submenu("Edge", edge_items);
        submenu("Face", face_items);
        submenu("Merge", merge_items);
        submenu("Clean Up", cleanup_items);
        submenu("Delete", delete_items);
    };
    PushStyleVar(ImGuiStyleVar_WindowPadding, {8, 8});
    const auto popup = [&](const char *id, const char *title, auto items) {
        if (!BeginPopup(id)) return;
        TextDisabled("%s", title);
        Separator();
        items();
        EndPopup();
    };
    const auto header_menu = [&](const char *id, auto items) {
        if (anchor) SetNextWindowPos(*anchor);
        if (!BeginPopup(id)) return;
        items();
        EndPopup();
    };
    popup("##MeshDelete", "Delete", delete_items);
    popup("##MeshMerge", "Merge", merge_items);
    popup("##MeshVertex", "Vertex", vertex_items);
    popup("##MeshEdge", "Edge", edge_items);
    popup("##MeshFace", "Face", face_items);
    popup("##MeshContext", "Mesh", mesh_items);
    header_menu("##HeaderVertex", vertex_items);
    header_menu("##HeaderEdge", edge_items);
    header_menu("##HeaderFace", face_items);
    PopStyleVar();
}

graph::NodePath OccurrenceOf(const graph::OperationHandle &handle) {
    auto occurrence = handle.Path;
    occurrence.push_back(handle.Node);
    return occurrence;
}
const graph::OperationHandle *ActiveOperation(const state::Registry &r) {
    const auto *handle = r.try_get<const graph::OperationHandle>(state::Document);
    if (!handle) return nullptr;
    const auto outer = handle->Path.empty() ? handle->Node : handle->Path.front();
    const auto *node = r.try_get<const graph::GraphNode>(outer);
    const auto *object = r.try_get<const ObjectGeometry>(handle->Object);
    return node && object && object->Entity == node->Graph && VisibleInViewport(r, handle->Object) && graph::CookedOf<graph::NodeHandle>(r, OccurrenceOf(*handle)) ? handle : nullptr;
}

bool DrawOperationHandle(state::Registry &r, FrameState &frame, const ViewCamera &camera, rect viewport_rect) {
    using H = graph::HandleParameter;
    const auto *handle = ActiveOperation(r);
    if (!handle) {
        frame.OperationStart.reset();
        return false;
    }
    const auto node = handle->Node;
    const auto &support = *graph::CookedOf<graph::NodeHandle>(r, OccurrenceOf(*handle));
    const auto world = *WorldTransformOf(r, handle->Object);
    auto center = TransformPoint(world, support.Center);
    const auto saved_cursor = GetCursorScreenPos();
    PushID("OperationHandle");
    const bool transform = handle->Parameter == H::Transform || handle->Parameter == H::ExtrudeOffset;
    if (!transform) {
        const auto vp = camera.Projection(viewport_rect.size.x / viewport_rect.size.y) * camera.View();
        const auto at = ScreenPx(vp, viewport_rect, center);
        SetCursorScreenPos(ImVec2{at.x + 12.f, at.y + 12.f});
        SetNextItemWidth(130.f);
        const auto scalar = [&]<auto Member>(const char *label) {
            using C = field::Owner<Member>;
            auto value = r.get<const C>(node).*Member;
            ui::Gesture(DragFloat(label, &value, .01f), [&] { return action::UpdateOf<Member>(node, value); });
        };
        if (handle->Parameter == H::ExtrudeScale) scalar.operator()<&graph::Extrude::OffsetScale>("Offset Scale");
        if (handle->Parameter == H::BevelWidth) scalar.operator()<&action::mesh::Bevel::Width>("Width");
        if (handle->Parameter == H::InsetThickness) scalar.operator()<&action::mesh::Inset::Thickness>("Thickness");
        if (handle->Parameter == H::InsetDepth) scalar.operator()<&action::mesh::Inset::Depth>("Depth");
        frame.OverlayControlsHovered |= IsItemHovered() || IsItemActive();
    } else {
        Transform value;
        auto handle_world = world;
        if (handle->Parameter == H::Transform) {
            const auto &p = r.get<const graph::TransformElements>(node);
            value = p.Delta;
            handle_world = world * Inverse(p.Frame);
            const auto before = TransformPoint(p.Frame, support.Center);
            const auto after = p.Pivot + p.Delta.P + p.Delta.R * ((before - p.Pivot) * p.Delta.S);
            center = TransformPoint(handle_world, after);
        } else {
            const auto &p = r.get<const graph::Extrude>(node);
            value.P = (p.AlongNormals ? support.Normal : p.Offset) * p.OffsetScale;
            center = TransformPoint(world, support.Center + value.P);
        }
        auto &gizmo = r.edit<GizmoInteraction>(state::Document);
        const bool was_using = gizmo.IsUsing();
        if (!was_using || !frame.OperationStart || frame.OperationStart->Node != node) frame.OperationStart = FrameState::OperationDrag{node, value};
        const auto &settings = r.get<const TransformGizmoState>(state::Document);
        auto config = settings.Config;
        config.Type = handle->Parameter == H::Transform ? TransformGizmo::Type::Universal : TransformGizmo::Type::Translate;
        const bool mirrored = Determinant(handle_world.Linear) < 0;
        const GizmoTransform placement{{.P = center, .R = RotationOf(handle_world), .S = {mirrored ? -1.f : 1.f, 1, 1}}, settings.Mode};
        const auto interaction = TransformGizmo::Interact(gizmo, placement, config, camera, viewport_rect, ToVec2(GetMousePos()) + frame.AccumulatedWrapMouseDelta);
        if (gizmo.Cancelled) {
            gizmo.Cancelled = false;
            frame.OperationStart.reset();
            action::Cancel();
        } else if (interaction) {
            const auto &delta = interaction->Delta;
            auto changed = frame.OperationStart->Value;
            changed.P += InverseTransformDir(handle_world, delta.P);
            auto rotation = Conjugate(placement.R) * delta.R * placement.R;
            // Reflecting X reverses rotations about Y and Z.
            if (mirrored) rotation = {rotation.w, rotation.x, -rotation.y, -rotation.z};
            changed.R = Normalize(rotation * changed.R);
            changed.S *= delta.S;
            if (handle->Parameter == H::ExtrudeOffset) action::Emit(action::nodes::SetExtrudeOffset{node, changed.P}, action::Phase::Stage);
            else if (gizmo.Current->Type == TransformGizmo::TransformType::Translate) action::Emit(action::UpdateOf<&graph::TransformElements::Delta, &Transform::P>(node, changed.P), action::Phase::Stage);
            else if (gizmo.Current->Type == TransformGizmo::TransformType::Rotate) action::Emit(action::UpdateOf<&graph::TransformElements::Delta, &Transform::R>(node, changed.R), action::Phase::Stage);
            else action::Emit(action::UpdateOf<&graph::TransformElements::Delta, &Transform::S>(node, changed.S), action::Phase::Stage);
        } else if (was_using) {
            frame.OperationStart.reset();
            action::Commit();
        }
        gizmo.RenderTransform = placement;
        if (interaction) gizmo.RenderTransform->P = interaction->Start.P + interaction->Delta.P;
    }
    PopID();
    SetCursorScreenPos(saved_cursor);
    return true;
}

TransformGizmo::Type EffectiveGizmoType(const state::Registry &r) {
    using enum TransformGizmo::Type;
    if (const auto *handle = ActiveOperation(r)) {
        return handle->Parameter == graph::HandleParameter::Transform ? Universal : handle->Parameter == graph::HandleParameter::ExtrudeOffset ? Translate :
                                                                                                                                                 None;
    }
    const auto type = r.get<const TransformGizmoState>(state::Document).Config.Type;
    const auto &flags = r.get<const SelectionFlags>(state::Document);
    if (!flags.Transformable) return None;
    return !flags.Scalable && type == Scale ? Translate : type;
}
} // namespace

void Interact(state::Registry &r, FrameState &frame) {
    if (IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) {
        frame.PreciseWheelDelta = {0, 0};
        frame.Magnification = 0.f;
        return;
    }

    static ImVec2 PrevClickPos{-FLT_MAX, -FLT_MAX}, CurrentClickPos{-FLT_MAX, -FLT_MAX};
    if (GetIO().MouseClicked[0]) {
        PrevClickPos = CurrentClickPos;
        CurrentClickPos = GetIO().MouseClickedPos[0];
    }

    const auto viewport = FindActiveViewport(r);
    const auto logical_extent = r.get<const ViewportPanel>(viewport).Extent;
    if (logical_extent.x == 0 || logical_extent.y == 0) return;

    if (frame.MeshDrag) {
        if (frame.MeshDrag->Staged && !project::Session(r).HasStaged()) frame.MeshDrag.reset();
        else return UpdateMeshDrag(r, frame);
    }

    const auto interaction_mode = r.get<const Interaction>(state::Document).Mode;
    const auto active_entity = FindActiveEntity(r);
    const auto &flags = r.get<const SelectionFlags>(state::Document);
    constexpr auto VKey = ImGuiInputFlags_RouteGlobal;
    const bool nodes_hovered = r.Resources.get<const PanelsState>().Nodes.Hovered;
    const auto key = [&](ImGuiKeyChord chord, ImGuiInputFlags route = VKey) { return !nodes_hovered && Shortcut(chord, route); };
    const auto ctrl_key = [&](ImGuiKeyChord chord, ImGuiInputFlags route = VKey) { return !nodes_hovered && CtrlShortcut(chord, route); };
    const bool selection_task = r.all_of<graph::SelectionEditing>(state::Document);
    const auto finish_key = [&](ImGuiKey key) { return frame.BoxDrag ? IsKeyPressed(key, false) : Shortcut(key, VKey); };
    const auto latch_transform = [&] {
        using TransformGizmo::TransformType;
        if (!flags.HasTransformTarget) return false;
        if (key(ImGuiKey_G) && flags.Transformable) action::Emit(action::view::LatchTransform{TransformType::Translate}, action::Phase::Cancel);
        else if (key(ImGuiKey_R) && flags.Transformable) action::Emit(action::view::LatchTransform{TransformType::Rotate}, action::Phase::Cancel);
        else if (key(ImGuiKey_S) && flags.Scalable) action::Emit(action::view::LatchTransform{TransformType::Scale}, action::Phase::Cancel);
        else return false;
        return true;
    };
    if (selection_task && (finish_key(ImGuiKey_Escape) || finish_key(ImGuiKey_Enter))) {
        if (IsKeyPressed(ImGuiKey_Escape)) action::Cancel();
        else action::Emit(action::nodes::FinishSelection{});
        frame.BoxDrag.reset();
        if (IsMouseDown(ImGuiMouseButton_Left)) SetKeyOwner(ImGuiKey_MouseLeft, GetID("EditSelection"), ImGuiInputFlags_LockUntilRelease);
        return;
    }
    if (!r.get<const GizmoInteraction>(state::Document).IsUsing()) {
        if (interaction_mode == InteractionMode::Edit) {
            if (key(ImGuiKey_1)) action::Emit(action::view::SetEditMode{Element::Vertex});
            else if (key(ImGuiKey_2)) action::Emit(action::view::SetEditMode{Element::Edge});
            else if (key(ImGuiKey_3)) action::Emit(action::view::SetEditMode{Element::Face});
        }
        if (key(ImGuiKey_A)) action::Emit(action::selection::SelectAll{});
        if (key(ImGuiMod_Alt | ImGuiKey_A)) action::Emit(action::selection::DeselectAll{});
    }
    if (selection_task) {
        if (key(ImGuiMod_Alt | ImGuiKey_Z)) action::Emit(action::view::ToggleXRay{viewport});
    } else if (r.get<const GizmoInteraction>(state::Document).IsUsing()) {
        latch_transform();
    } else {
        if (interaction_mode != InteractionMode::Edit) {
            if (key(ImGuiKey_I)) action::Emit(action::animation::InsertKey{{.Target = action::OnSelected{}}});
            else if (key(ImGuiMod_Alt | ImGuiKey_I)) action::Emit(action::animation::DeleteKey{{.Target = action::OnSelected{}}});
        }
        if (key(ImGuiKey_Space)) action::Emit(action::timeline::TogglePlay{r.get<const TimelinePlayback>(state::Document).CurrentFrame});
        else if (ctrl_key(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Space)) action::Emit(action::timeline::TogglePlay{r.get<const TimelinePlayback>(state::Document).CurrentFrame, /*Reverse=*/true});
        else if (key(ImGuiKey_Z)) {
            const auto current = r.get<const ViewportDisplay>(viewport).ViewportShading;
            const auto next = current == ViewportShadingMode::Solid ? ViewportShadingMode::MaterialPreview :
                current == ViewportShadingMode::MaterialPreview     ? ViewportShadingMode::Rendered :
                                                                      ViewportShadingMode::Solid;
            action::Emit(action::view::SetViewportShading{.Viewport = viewport, .Mode = next});
        } else if (key(ImGuiMod_Shift | ImGuiKey_Z)) {
            const auto &settings = r.get<const ViewportDisplay>(viewport);
            action::Emit(action::view::SetViewportShading{.Viewport = viewport, .Mode = settings.ViewportShading == ViewportShadingMode::Wireframe ? settings.FillMode : ViewportShadingMode::Wireframe});
        } else if (key(ImGuiMod_Alt | ImGuiKey_Z)) {
            action::Emit(action::view::ToggleXRay{viewport});
        }
        // Keep the default RouteFocused for Tab to preserve widget navigation in panels.
        const bool tab_no_mods = key(ImGuiKey_Tab, ImGuiInputFlags_None);
        const bool tab_ctrl = ctrl_key(ImGuiMod_Ctrl | ImGuiKey_Tab, ImGuiInputFlags_None);
        if (tab_no_mods || tab_ctrl) {
            const bool is_armature = FindArmatureObject(r, active_entity) != state::Null;
            if (is_armature && tab_ctrl) {
                action::Emit(action::view::SetInteractionMode{.Mode = interaction_mode == InteractionMode::Pose ? InteractionMode::Object : InteractionMode::Pose});
            } else if (is_armature) {
                action::Emit(action::view::SetInteractionMode{.Mode = interaction_mode == InteractionMode::Edit ? InteractionMode::Object : InteractionMode::Edit});
            } else if (tab_no_mods) {
                action::Emit(action::view::CycleInteractionMode{});
            }
        }
        const bool bone_edit = interaction_mode == InteractionMode::Edit && FindArmatureObject(r, active_entity) != state::Null;
        const bool mesh_edit = interaction_mode == InteractionMode::Edit && !bone_edit;
        if (mesh_edit && !flags.Meshes.empty()) {
            namespace mesh = action::mesh;
            using Op = MeshOperatorDrag::Op;
            using mesh::DissolveMode;
            const auto element = r.get<const EditMode>(state::Document).Value;
            if (ctrl_key(ImGuiMod_Ctrl | ImGuiKey_X)) {
                action::Emit(mesh::Dissolve{element == Element::Face ? DissolveMode::Faces : element == Element::Edge ? DissolveMode::Edges :
                                                                                                                        DissolveMode::Vertices});
            } else if (key(ImGuiKey_X) || key(ImGuiKey_Delete) || key(ImGuiKey_Backspace)) {
                OpenPopup("##MeshDelete");
            } else if (key(ImGuiKey_E)) {
                action::Emit(mesh::Extrude{element == Element::Edge ? mesh::ExtrudeMode::Edges : mesh::ExtrudeMode::Region}, action::Phase::Stage);
            } else if (key(ImGuiMod_Shift | ImGuiKey_D)) {
                action::Emit(mesh::Duplicate{}, action::Phase::Stage);
            } else if (key(ImGuiKey_H)) {
                action::Emit(mesh::Hide{});
            } else if (key(ImGuiMod_Shift | ImGuiKey_H)) {
                action::Emit(mesh::Hide{true});
            } else if (key(ImGuiMod_Alt | ImGuiKey_H)) {
                action::Emit(mesh::Reveal{});
            } else if (key(ImGuiKey_Y)) {
                action::Emit(mesh::Split{});
            } else if (key(ImGuiKey_P)) {
                action::Emit(mesh::Separate{});
            } else if (key(ImGuiKey_M)) {
                OpenPopup("##MeshMerge");
            } else if (ctrl_key(ImGuiMod_Ctrl | ImGuiKey_T)) {
                action::Emit(mesh::SplitFaces{});
            } else if (key(ImGuiMod_Alt | ImGuiKey_J)) {
                action::Emit(mesh::TrisToQuads{});
            } else if (key(ImGuiKey_F)) {
                action::Emit(mesh::Fill{});
            } else if (key(ImGuiKey_V)) {
                action::Emit(mesh::EdgeSplit{.SelectCopies = true}, action::Phase::Stage);
            } else if (ctrl_key(ImGuiMod_Ctrl | ImGuiKey_V)) {
                OpenPopup("##MeshVertex");
            } else if (ctrl_key(ImGuiMod_Ctrl | ImGuiKey_E)) {
                OpenPopup("##MeshEdge");
            } else if (ctrl_key(ImGuiMod_Ctrl | ImGuiKey_F)) {
                OpenPopup("##MeshFace");
            } else if (!IsWindowHovered()) {
            } else if (key(ImGuiKey_I)) {
                BeginMeshDrag(r, frame, Op::Inset);
            } else if (ctrl_key(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_B)) {
                BeginMeshDrag(r, frame, Op::BevelVertices);
            } else if (ctrl_key(ImGuiMod_Ctrl | ImGuiKey_B)) {
                BeginMeshDrag(r, frame, Op::BevelEdges);
            } else if (key(ImGuiKey_K)) {
                BeginMeshDrag(r, frame, Op::Knife);
            }
        }
        if (bone_edit && VisibleInViewport(r, active_entity)) {
            if (key(ImGuiMod_Shift | ImGuiKey_A)) {
                action::Emit(action::bone::Add{});
            } else if (key(ImGuiKey_E)) {
                action::Emit(action::bone::Extrude{}, action::Phase::Stage);
            } else if (key(ImGuiKey_X) || key(ImGuiKey_Delete) || key(ImGuiKey_Backspace)) {
                Delete(r);
            } else if (key(ImGuiMod_Shift | ImGuiKey_D)) {
                Duplicate(r);
            }
        }
        if (ctrl_key(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_E)) {
            action::Emit(action::object::AddEmpty{std::make_unique<ObjectCreateInfo>(ObjectCreateInfo{.Select = MeshObjectCreateInfo::SelectBehavior::Exclusive})});
        } else if (ctrl_key(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_A)) {
            action::Emit(action::object::AddArmature{std::make_unique<ObjectCreateInfo>(ObjectCreateInfo{.Select = MeshObjectCreateInfo::SelectBehavior::Exclusive})});
        } else if (ctrl_key(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_C)) {
            action::Emit(action::object::AddCamera{.Info = std::make_unique<ObjectCreateInfo>(ObjectCreateInfo{.Select = MeshObjectCreateInfo::SelectBehavior::Exclusive})});
        } else if (ctrl_key(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_L)) {
            action::Emit(action::object::AddLight{std::make_unique<ObjectCreateInfo>(ObjectCreateInfo{.Select = MeshObjectCreateInfo::SelectBehavior::Exclusive})});
        }
        const bool selected = !flags.Visible.empty();
        const bool objectMode = interaction_mode == InteractionMode::Object && !GetIO().WantTextInput && !frame.BoxDrag && !selection_task && !r.get<const GizmoInteraction>(state::Document).IsUsing();
        const bool objectSelection = objectMode && (HasSelectedIn(r) || HasSelectedPlacements(r));
        if (objectSelection && key(ImGuiKey_M)) RequestCollectionPicker(r);
        else if (objectMode && key(ImGuiMod_Alt | ImGuiKey_H)) action::Emit(EyeAction{EyeAction::RevealObjects});
        else if (objectSelection && key(ImGuiKey_H)) action::Emit(EyeAction{EyeAction::HideSelected});
        else if (objectSelection && key(ImGuiMod_Shift | ImGuiKey_H)) action::Emit(EyeAction{EyeAction::HideUnselected});
        else if (selected && (interaction_mode != InteractionMode::Pose || flags.HasTransformTarget)) {
            if (interaction_mode == InteractionMode::Object && key(ImGuiMod_Shift | ImGuiKey_D)) Duplicate(r);
            else if (interaction_mode == InteractionMode::Object && key(ImGuiMod_Alt | ImGuiKey_D)) action::Emit(action::object::DuplicateLinked{.VisibleOnly = true}, action::Phase::Stage);
            else if (interaction_mode == InteractionMode::Object && CanDelete(r) && (key(ImGuiKey_Delete) || key(ImGuiKey_Backspace))) Delete(r);
            else if (interaction_mode == InteractionMode::Pose && key(ImGuiMod_Alt | ImGuiKey_G)) action::Emit(action::bone::ClearSelectedTransforms{.Position = true});
            else if (interaction_mode == InteractionMode::Pose && key(ImGuiMod_Alt | ImGuiKey_R)) action::Emit(action::bone::ClearSelectedTransforms{.Rotation = true});
            else if (interaction_mode == InteractionMode::Pose && key(ImGuiMod_Alt | ImGuiKey_S)) action::Emit(action::bone::ClearSelectedTransforms{.Scale = true});
            else if (latch_transform()) {
            } else if (interaction_mode == InteractionMode::Object && ctrl_key(ImGuiMod_Ctrl | ImGuiKey_P)) {
                action::Emit(action::object::ParentToActive{});
            } else if (interaction_mode == InteractionMode::Object && key(ImGuiMod_Alt | ImGuiKey_P)) {
                action::Emit(action::object::ClearParent{});
            }
        }
    }

    const bool active_transform = r.get<const GizmoInteraction>(state::Document).IsUsing();
    if (active_transform) {
        SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        WrapMousePos(GetCurrentWindowRead()->InnerClipRect, frame.AccumulatedWrapMouseDelta);
    } else {
        frame.AccumulatedWrapMouseDelta = {0, 0};
    }
    if (active_transform) return;

    if (!IsWindowHovered() && !frame.BoxDrag) return;

    const auto &io = GetIO();
    if (const vec2 wheel = std::exchange(frame.PreciseWheelDelta, vec2{0}); wheel != vec2{0, 0}) {
        if (io.KeyCtrl || io.KeySuper) EmitViewNav(r, action::view::ZoomViewCamera{.Viewport = viewport, .Factor = std::pow(WheelZoomStep, -wheel.y)});
        else EmitViewNav(r, action::view::OrbitViewCamera{.Viewport = viewport, .DeltaRad = wheel * WheelOrbitRadPerUnit});
    }
    if (const float magnification = std::exchange(frame.Magnification, 0.f); magnification != 0.f) {
        EmitViewNav(r, action::view::ZoomViewCamera{.Viewport = viewport, .Factor = 1.f / (1.f + magnification)});
    }
    if (OrientationGizmo::IsActive() || frame.OverlayControlsHovered) return;

    const auto render_extent = RenderExtentPx(r, viewport);
    // Camera advancement follows input and action execution.
    const auto selection_view = r.get<const Viewport>(viewport).FrameView;
    const auto edit_mode = r.get<const EditMode>(state::Document).Value;
    const auto arm_obj_entity = FindArmatureObject(r, active_entity);
    const bool active_is_armature = arm_obj_entity != state::Null && !selection_task;
    const bool bone_mode = interaction_mode == InteractionMode::Pose || (interaction_mode == InteractionMode::Edit && active_is_armature);
    if (r.get<const BoxSelectState>(state::Document).Gesture == SelectionGesture::Box && interaction_mode != InteractionMode::Excite) {
        if (IsMouseClicked(ImGuiMouseButton_Left)) {
            frame.BoxDrag = BoxSelectDrag{ToVec2(GetMousePos()), ToVec2(GetMousePos()), IsKeyDown(ImGuiMod_Shift), {}};
        } else if (IsMouseDown(ImGuiMouseButton_Left) && frame.BoxDrag) {
            frame.BoxDrag->End = ToVec2(GetMousePos());
            if (const auto box = ComputeBoxSelect(frame.BoxDrag->Start, frame.BoxDrag->End, ViewportImageRect(r, viewport));
                box && frame.BoxDrag->Emitted != std::pair{*box, selection_view}) {
                frame.BoxDrag->Emitted = {*box, selection_view};
                action::Emit(action::selection::ApplyBoxSelect{.Box = *box, .Additive = frame.BoxDrag->Additive}, action::Phase::Stage);
            }
        } else if (!IsMouseDown(ImGuiMouseButton_Left) && frame.BoxDrag) {
            frame.BoxDrag.reset();
            action::Commit();
        }
        if (frame.BoxDrag) return;
    }

    const auto mouse_pos_render = ToRenderPx(r, ToVec2(GetMousePos()));
    if (ExactOutput(r, viewport) && (mouse_pos_render.x < 0 || mouse_pos_render.y < 0 || mouse_pos_render.x >= render_extent.x || mouse_pos_render.y >= render_extent.y)) return;
    const float max_x = float(std::max(render_extent.x, 1u) - 1u);
    const float max_y = float(std::max(render_extent.y, 1u) - 1u);
    // ImGui's origin and the picking pass's pixel rows both start at the top left.
    const uvec2 mouse_px{Clamp(mouse_pos_render.x, 0.0f, max_x), Clamp(mouse_pos_render.y, 0.0f, max_y)};
    const auto mouse = ToViewFraction(r, ToVec2(GetMousePos()));
    const auto pick_px = SelectionPixel(selection_view.Extent, mouse);
    if (io.KeyShift && io.KeyAlt && IsMouseClicked(ImGuiMouseButton_Left)) {
        if (auto e = LookThroughCamera(r, viewport); e != state::Null && !state::IsDerived(e)) {
            PrepareSelectionViewport(r, viewport);
            if (auto depth = PickFocus(r, viewport, pick_px)) {
                action::Emit(action::UpdateOf<&CameraOptics::FocusDistance>(e, *depth));
                if (r.get<const CameraOptics>(e).FocusTarget != state::Null) action::Emit(action::UpdateOf<&CameraOptics::FocusTarget>(e, state::Null));
            }
            return;
        }
    }

    if (interaction_mode == InteractionMode::Excite) {
        if (IsMouseClicked(ImGuiMouseButton_Left)) {
            if (const auto hits = RunObjectPick(r, viewport, mouse_px); !hits.empty()) {
                if (const auto hit_entity = hits.front(); r.all_of<SoundVertices>(hit_entity)) {
                    if (const auto vertex = RunSoundVerticesVertexPick(r, viewport, hit_entity, mouse_px)) {
                        const auto at = PlacedAtOf(r, hit_entity);
                        action::Emit(at ? action::audio::ApplyExciteImpact{at->Owner, *vertex, at->Node, at->Placement, StrikeSeconds(r)} : action::audio::ApplyExciteImpact{hit_entity, *vertex, InvalidOffset, 0, StrikeSeconds(r)});
                    }
                }
            }
        } else if (!IsMouseDown(ImGuiMouseButton_Left)) {
            action::Emit(action::audio::ClearExciteImpacts{});
        }
        return;
    }
    if (interaction_mode == InteractionMode::Edit && !active_is_armature && !selection_task && ctrl_key(ImGuiMod_Ctrl | ImGuiKey_R)) {
        if (const auto hit = RunEditElementPick(r, viewport, Element::Edge, pick_px)) BeginLoopSlide(r, frame, *hit);
        return;
    }
    if (interaction_mode == InteractionMode::Edit && !active_is_armature && !selection_task && IsMouseClicked(ImGuiMouseButton_Right)) OpenPopup("##MeshContext");
    if (!IsSingleClicked(ImGuiMouseButton_Left)) return;
    if (interaction_mode == InteractionMode::Edit && edit_mode == Element::None && !active_is_armature) return;

    if (interaction_mode == InteractionMode::Edit && !active_is_armature) {
        const bool toggle = IsKeyDown(ImGuiMod_Shift) || IsKeyDown(ImGuiMod_Ctrl) || IsKeyDown(ImGuiMod_Super);
        action::Emit(action::selection::ApplyEditElementClick{toggle, RunEditElementPick(r, viewport, edit_mode, pick_px)});
    } else if (interaction_mode == InteractionMode::Object || bone_mode) {
        const bool shift = IsKeyDown(ImGuiMod_Shift);
        action::Emit(action::selection::Pick{shift, PickObject(r, viewport, pick_px, ImLengthSqr(CurrentClickPos - PrevClickPos) <= 16)});
    }
}

void InteractOverlay(state::Registry &r, FrameState &frame, state::Entity viewport, bool active) {
    const auto &icons = r.Resources.get<const ViewportIcons>();
    const auto viewport_rect = ViewportImageRect(r, viewport);
    const bool active_transform = r.get<const GizmoInteraction>(state::Document).IsUsing();
    static constexpr float OrientationGizmoSize{84};
    const auto &interface_theme = r.get<const InterfaceTheme>(state::Document);
    const float rounding = interface_theme.IconButtonRounding;
    const auto tool_button_size = std::bit_cast<ImVec2>(interface_theme.ToolButtonSize), header_button_size = std::bit_cast<ImVec2>(interface_theme.HeaderButtonSize);
    const float overlay_corner_gap = GetTextLineHeightWithSpacing() / 2.f;
    // Guard through release because IsSingleClicked fires on release.
    if (active && !IsMouseDown(ImGuiMouseButton_Left)) frame.OverlayControlsHovered = false;
    const bool any_popup_open = IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
    const float header_padding = overlay_corner_gap * 0.5f;
    const auto header_min = GetWindowPos() + GetWindowContentRegionMin();
    const ImVec2 header_max{GetWindowPos().x + GetWindowContentRegionMax().x, header_min.y + header_button_size.y + overlay_corner_gap};
    const float below_header = header_max.y + overlay_corner_gap;
    const auto scope = ScopeOf(r);
    GetWindowDrawList()->AddRectFilled(header_min, header_max, IM_COL32(0x30, 0x30, 0x30, 0xb3));
    if (IsWindowHovered() && IsMouseHoveringRect(header_min, header_max)) frame.OverlayControlsHovered = true;
    std::optional<ImVec2> menu_anchor;

    const auto saved_cursor = GetCursorScreenPos();
    PushItemFlag(ImGuiItemFlags_Disabled, active_transform);
    {
        using enum TransformGizmo::Type;
        using Tool = action::view::SetActiveTool::Tool;
        const auto &flags = r.get<const SelectionFlags>(state::Document);
        const auto transform_type = EffectiveGizmoType(r);
        const auto gesture = r.get<const BoxSelectState>(state::Document).Gesture;
        static constexpr float gap{4};

        const auto mode_icon = [&](InteractionMode mode) {
            const auto &m = icons.Mode;
            if (mode == InteractionMode::Object) return &m.Object;
            if (mode == InteractionMode::Edit) return &m.Edit;
            return mode == InteractionMode::Pose ? &m.Pose : &m.Excite;
        };
        const auto mode_label = [](InteractionMode mode) { return std::string{field::EnumLabel(mode)} + " Mode"; };
        const float h = header_button_size.y, mode_padding = h * (1 - ui::IconScale) * .5f;
        const auto mode_width = [&](InteractionMode mode) { return h + mode_padding + CalcTextSize(mode_label(mode).c_str()).x; };
        const auto draw_mode = [&](ImVec2 min, InteractionMode mode) {
            mode_icon(mode)->DrawIcon(min + ImVec2{h, h} * .5f, h * ui::IconScale);
            GetWindowDrawList()->AddText({min.x + h, min.y + (h - GetFontSize()) * .5f}, GetColorU32(ImGuiCol_Text), mode_label(mode).c_str());
        };
        SetCursorScreenPos(header_min + ImVec2{overlay_corner_gap, header_padding});
        ui::BeginIconButtonGroup(ImGuiAxis_X, header_button_size, 2, rounding);
        bool open_modes = ui::IconButton("##InteractionMode", nullptr, IsPopupOpen("##InteractionModes"), true, mode_width(scope.Mode));
        const auto mode_min = GetItemRectMin(), mode_max = GetItemRectMax();
        draw_mode(mode_min, scope.Mode);
        open_modes |= ui::IconButton("##InteractionModeArrow", nullptr, IsPopupOpen("##InteractionModes"), true, header_button_size.y * 0.55f);
        ui::DropdownArrow();
        ui::EndIconButtonGroup();
        const float mode_right = GetItemRectMax().x;
        if (IsItemHovered()) frame.OverlayControlsHovered = true;
        if (open_modes) OpenPopup("##InteractionModes");
        SetNextWindowPos({mode_min.x, mode_max.y + 2.f});
        PushStyleVar(ImGuiStyleVar_WindowPadding, {8, 8});
        if (BeginPopup("##InteractionModes")) {
            frame.OverlayControlsHovered = true;
            constexpr auto &modes = field::EnumValues<InteractionMode>;
            const float row_width = std::ranges::max(modes | std::views::transform(mode_width));
            for (const auto mode : modes) {
                if (!CanEnterInteractionMode(r, mode)) continue;
                ui::ScopedID modeID{int(mode)};
                if (Selectable("##Mode", mode == scope.Mode, 0, {row_width, header_button_size.y}) && mode != scope.Mode) action::Emit(action::view::SetInteractionMode{.Mode = mode});
                draw_mode(GetItemRectMin(), mode);
            }
            EndPopup();
        }
        PopStyleVar();

        float menu_x = mode_right + gap * 2.f;
        const auto header_menu = [&](const char *name, auto items) {
            SetCursorScreenPos({menu_x, mode_min.y});
            PushStyleColor(ImGuiCol_Button, 0);
            if (Button(name, {0, header_button_size.y})) OpenPopup(name);
            PopStyleColor();
            menu_x = GetItemRectMax().x;
            SetNextWindowPos({GetItemRectMin().x, header_max.y});
            PushStyleVar(ImGuiStyleVar_WindowPadding, {8, 8});
            if (BeginPopup(name)) {
                frame.OverlayControlsHovered = true;
                items();
                EndPopup();
            }
            PopStyleVar();
        };
        if (scope.Mode == InteractionMode::Object) {
            header_menu("Add", [] {
                if (BeginMenu("Mesh")) {
                    for (const auto &[label, parameters] : primitive::Presets) {
                        if (MenuItem(label)) action::Emit(action::object::AddMeshPrimitive{parameters, std::make_unique<MeshObjectCreateInfo>()});
                    }
                    EndMenu();
                }
                Separator();
                if (MenuItem("Empty")) action::Emit(action::object::AddEmpty{std::make_unique<ObjectCreateInfo>()});
                if (MenuItem("Sound")) action::Emit(action::object::AddEmpty{.Info = std::make_unique<ObjectCreateInfo>(), .Sound = true});
                if (MenuItem("Armature")) action::Emit(action::object::AddArmature{std::make_unique<ObjectCreateInfo>()});
                if (MenuItem("Camera")) action::Emit(action::object::AddCamera{.Info = std::make_unique<ObjectCreateInfo>()});
                if (BeginMenu("Light")) {
                    DrawLightMenu(std::make_unique<ObjectCreateInfo>());
                    EndMenu();
                }
                if (BeginMenu("Volume")) {
                    if (MenuItem("Volume Box")) action::Emit(action::object::AddVolumeBox{std::make_unique<MeshObjectCreateInfo>()});
                    if (MenuItem("Import OpenVDB")) FileDialog::ShowOpen("vdb", [](const std::filesystem::path &path) { action::Emit(action::io::Load{.Path = path}); });
                    EndMenu();
                }
            });
            header_menu("Object", [&] { DrawObjectMenu(r); });
        }
        if (scope.Mode == InteractionMode::Pose) {
            header_menu("Pose", [&] {
                if (!BeginMenu("Clear Transform", !r.view<const BoneSelection>().empty())) return;
                if (MenuItem("All")) action::Emit(action::bone::ClearSelectedTransforms{.Position = true, .Rotation = true, .Scale = true});
                if (MenuItem("Position")) action::Emit(action::bone::ClearSelectedTransforms{.Position = true});
                if (MenuItem("Rotation")) action::Emit(action::bone::ClearSelectedTransforms{.Rotation = true});
                if (MenuItem("Scale")) action::Emit(action::bone::ClearSelectedTransforms{.Scale = true});
                EndMenu();
            });
        }
        if (scope.MeshEdit) {
            const auto edit_mode = r.get<const EditMode>(state::Document).Value;
            const auto element_button = [&](const char *id, const SvgResource *icon, Element element) {
                if (ui::IconButton(id, icon, edit_mode == element)) action::Emit(action::view::SetEditMode{.Mode = element});
            };
            SetCursorScreenPos({mode_right + gap, mode_min.y});
            const auto points = ActivePoints(r);
            ui::BeginIconButtonGroup(ImGuiAxis_X, header_button_size, points ? 1 : 3, rounding);
            element_button("##Vertex", &icons.Element.Vertex, Element::Vertex);
            if (!points) element_button("##Edge", &icons.Element.Edge, Element::Edge);
            if (!points) element_button("##Face", &icons.Element.Face, Element::Face);
            ui::EndIconButtonGroup();
            if (IsItemHovered()) frame.OverlayControlsHovered = true;
            if (!r.all_of<graph::SelectionEditing>(state::Document)) {
                SetCursorScreenPos({GetItemRectMax().x + gap * 2.f, mode_min.y});
                PushStyleColor(ImGuiCol_Button, 0);
                for (const auto &[name, id] : {std::pair{"Vertex", "##HeaderVertex"}, std::pair{"Edge", "##HeaderEdge"}, std::pair{"Face", "##HeaderFace"}}) {
                    if (points && std::string_view{name} != "Vertex") continue;
                    if (Button(points ? (points->Curves ? "Curve" : "Point") : name, {0, header_button_size.y})) {
                        OpenPopup(id);
                        menu_anchor = ImVec2{GetItemRectMin().x, header_max.y};
                    }
                    SameLine(0, 0);
                }
                PopStyleColor();
            }
        }

        SetCursorScreenPos({mode_min.x, below_header});
        ui::BeginIconButtonGroup(ImGuiAxis_Y, tool_button_size, 2, rounding);
        if (ui::IconButton("##SelectBox", &icons.Transform.SelectBox, transform_type == None && gesture == SelectionGesture::Box)) action::Emit(action::view::SetActiveTool{Tool::SelectBox});
        if (ui::IconButton("##SelectClick", &icons.Transform.Select, transform_type == None && gesture == SelectionGesture::Click)) action::Emit(action::view::SetActiveTool{Tool::SelectClick});
        ui::EndIconButtonGroup();
        if (IsItemHovered()) frame.OverlayControlsHovered = true;

        SetCursorScreenPos({GetItemRectMin().x, GetItemRectMax().y + gap});
        ui::BeginIconButtonGroup(ImGuiAxis_Y, tool_button_size, 4, rounding);
        if (ui::IconButton("##Translate", &icons.Transform.Move, transform_type == Translate, flags.Transformable)) action::Emit(action::view::SetActiveTool{Tool::Translate});
        if (ui::IconButton("##Rotate", &icons.Transform.Rotate, transform_type == Rotate, flags.Transformable)) action::Emit(action::view::SetActiveTool{Tool::Rotate});
        if (ui::IconButton("##Scale", &icons.Transform.Scale, transform_type == Scale, flags.Scalable)) action::Emit(action::view::SetActiveTool{Tool::Scale});
        if (ui::IconButton("##Universal", &icons.Transform.Universal, transform_type == Universal, flags.Transformable)) action::Emit(action::view::SetActiveTool{Tool::Universal});
        ui::EndIconButtonGroup();
        if (IsItemHovered()) frame.OverlayControlsHovered = true;
    }

    const auto &settings = r.get<const ViewportDisplay>(viewport);

    const float shading_arrow_w = header_button_size.y * 0.55f;
    const float shading_group_width = header_button_size.x * 4.f + shading_arrow_w + ui::IconButtonSeam * 4.f;
    const auto buttons_gap = 6.f;
    const ImVec2 shading_start{header_max.x - shading_group_width - overlay_corner_gap, header_min.y + header_padding};

    {
        const auto shading_button = [&](const char *id, const SvgResource *icon, ViewportShadingMode mode) {
            if (ui::IconButton(id, icon, settings.ViewportShading == mode)) action::Emit(action::view::SetViewportShading{.Viewport = viewport, .Mode = mode});
        };
        SetCursorScreenPos(shading_start);
        ui::BeginIconButtonGroup(ImGuiAxis_X, header_button_size, 5, rounding);
        shading_button("##Wireframe", &icons.Shading.Wireframe, ViewportShadingMode::Wireframe);
        shading_button("##Solid", &icons.Shading.Solid, ViewportShadingMode::Solid);
        shading_button("##MaterialPreview", &icons.Shading.MaterialPreview, ViewportShadingMode::MaterialPreview);
        shading_button("##Rendered", &icons.Shading.Rendered, ViewportShadingMode::Rendered);
        if (ui::IconButton("##ShadingArrow", nullptr, IsPopupOpen("##ShadingDropdown"), true, shading_arrow_w)) OpenPopup("##ShadingDropdown");
        ui::DropdownArrow();
        ui::EndIconButtonGroup();
        if (IsItemHovered()) frame.OverlayControlsHovered = true;
        {
            SetNextWindowPos(shading_start + ImVec2{shading_group_width, header_button_size.y + 2.f}, ImGuiCond_Always, {1.f, 0.f});
            PushStyleVar(ImGuiStyleVar_WindowPadding, {8, 8});
            if (BeginPopup("##ShadingDropdown")) {
                frame.OverlayControlsHovered = true;
                TextUnformatted("Viewport shading");
                Separator();
                const auto current_mode = settings.ViewportShading;

                const auto render_pbr_controls = [&]<typename T>(const char *id) {
                    ui::ScopedID popoverID{id};
                    const auto &lighting = r.get<const T>(viewport).Value;
                    if (Button("Reset")) action::Emit(action::view::ResetPbrLighting{.Viewport = viewport, .Rendered = std::same_as<T, RenderedLighting>});
                    auto edit = ui::Edit{r, viewport}.template Sub<&T::Value>();
                    ui::DrawFields<PBRViewportLighting, &PBRViewportLighting::BackgroundBlur>(edit);
                    if (!lighting.UseSceneWorld) {
                        edit.template Draw<&PBRViewportLighting::BackgroundBlur>();
                        const auto hdris = GetHdriRefs(r, r.get<const StudioEnvironment>(viewport).Name);
                        ui::ChoiceCombo("Environment", hdris.Names[hdris.ActiveIndex], hdris.Names, std::identity{}, [&](const std::string &name) { action::Emit(action::view::SetStudioEnvironment{viewport, name}); });
                    }
                };

                if (WorkbenchShading(current_mode)) {
                    const bool wireframe = current_mode == ViewportShadingMode::Wireframe;
                    ui::Edit edit{r, viewport};
                    if (!wireframe) edit.Draw<&ViewportDisplay::BackfaceCulling>();
                    if (wireframe) edit.Draw<&ViewportDisplay::XRayWireframe>("##XRay");
                    else edit.Draw<&ViewportDisplay::XRaySolid>("##XRay");
                    SameLine();
                    PushStyleVar(ImGuiStyleVar_Alpha, GetStyle().Alpha * (XRayFlag(settings) ? 1.f : 0.5f));
                    if (wireframe) edit.Draw<&ViewportDisplay::XRayAlphaWireframe>("X-ray");
                    else edit.Draw<&ViewportDisplay::XRayAlpha>("X-ray");
                    PopStyleVar();
                }

                if (current_mode == ViewportShadingMode::MaterialPreview) {
                    SeparatorText("Material Preview lighting");
                    render_pbr_controls.template operator()<MaterialPreviewLighting>("MatPreviewLighting");
                } else if (current_mode == ViewportShadingMode::Rendered) {
                    SeparatorText("Rendered lighting");
                    render_pbr_controls.template operator()<RenderedLighting>("RenderedLighting");
                } else if (current_mode == ViewportShadingMode::Solid) {
                    SeparatorText("Solid lighting");
                    auto lights = r.get<const WorkspaceLights>(viewport);
                    bool changed = false;
                    if (Button("Reset##Lighting")) {
                        lights = Defaults::WorkspaceLights;
                        changed = true;
                    }
                    bool use_specular = lights.UseSpecular != 0;
                    if (Checkbox("Specular highlights", &use_specular)) {
                        lights.UseSpecular = use_specular ? 1 : 0;
                        changed = true;
                    }
                    // Light colors are stored in linear space and edit as sRGB.
                    static const auto linear_color_edit = [](const char *label, vec3 &linear) -> bool {
                        if (auto srgb = Pow(linear, vec3{1.f / 2.2f}); ColorEdit3(label, &srgb[0])) {
                            linear = Pow(srgb, vec3{2.2f});
                            return true;
                        }
                        return false;
                    };
                    changed |= linear_color_edit("Ambient color", lights.AmbientColor);
                    static const char *const light_names[]{"Light 1", "Light 2", "Light 3", "Light 4"};
                    for (int i = 0; i < 4; i++) {
                        auto &light = lights.Lights[i];
                        if (CollapsingHeader(light_names[i])) {
                            ui::ScopedID itemID{i};
                            if (SliderFloat3("Direction", &light.Direction[0], -1, 1)) {
                                const float len = sqrtf(light.Direction[0] * light.Direction[0] + light.Direction[1] * light.Direction[1] + light.Direction[2] * light.Direction[2]);
                                if (len > 0.0001f) {
                                    light.Direction[0] /= len;
                                    light.Direction[1] /= len;
                                    light.Direction[2] /= len;
                                }
                                changed = true;
                            }
                            changed |= linear_color_edit("Diffuse color", light.DiffuseColor);
                            changed |= linear_color_edit("Specular color", light.SpecularColor);
                            changed |= SliderFloat("Wrap", &light.Wrap, 0, 1);
                        }
                    }
                    if (changed) action::Emit(action::view::SetWorkspaceLights{viewport, std::make_unique<WorkspaceLights>(lights)});
                }

                if (!WorkbenchShading(current_mode)) {
                    SeparatorText("Debug");
                    struct DebugChannelEntry {
                        DebugChannel Value;
                        const char *Label;
                    };
                    struct DebugChannelGroup {
                        const char *Label; // Null for no header, as on the leading None entry
                        std::initializer_list<DebugChannelEntry> Entries;
                    };
                    static const DebugChannelGroup groups[]{
                        {nullptr, {{DebugChannel::None, "None"}}},
                        {"Generic", {
                                        {DebugChannel::UvCoords0, "Texture Coordinates 0"},
                                        {DebugChannel::UvCoords1, "Texture Coordinates 1"},
                                        {DebugChannel::NormalTexture, "Normal Texture"},
                                        {DebugChannel::NormalGeometry, "Geometry Normal"},
                                        {DebugChannel::Tangent, "Geometry Tangent"},
                                        {DebugChannel::Bitangent, "Geometry Bitangent"},
                                        {DebugChannel::TangentW, "Geometry Tangent W"},
                                        {DebugChannel::NormalShading, "Shading Normal"},
                                        {DebugChannel::Alpha, "Alpha"},
                                        {DebugChannel::Occlusion, "Occlusion"},
                                        {DebugChannel::Emissive, "Emissive"},
                                    }},
                        {"Metallic-Roughness", {
                                                   {DebugChannel::BaseColor, "Base Color"},
                                                   {DebugChannel::Metallic, "Metallic"},
                                                   {DebugChannel::Roughness, "Roughness"},
                                               }},
                        {"Clearcoat", {
                                          {DebugChannel::ClearcoatFactor, "Clearcoat Strength"},
                                          {DebugChannel::ClearcoatRoughness, "Clearcoat Roughness"},
                                          {DebugChannel::ClearcoatNormal, "Clearcoat Normal"},
                                      }},
                        {"Sheen", {
                                      {DebugChannel::SheenColor, "Sheen Color"},
                                      {DebugChannel::SheenRoughness, "Sheen Roughness"},
                                  }},
                        {"Specular", {
                                         {DebugChannel::SpecularFactor, "Specular Strength"},
                                         {DebugChannel::SpecularColor, "Specular Color"},
                                     }},
                        {"Transmission", {
                                             {DebugChannel::TransmissionFactor, "Transmission Strength"},
                                             {DebugChannel::VolumeThickness, "Volume Thickness"},
                                         }},
                        {"Diffuse Transmission", {
                                                     {DebugChannel::DiffuseTransmissionFactor, "Diffuse Transmission Strength"},
                                                     {DebugChannel::DiffuseTransmissionColor, "Diffuse Transmission Color"},
                                                 }},
                        {"Iridescence", {
                                            {DebugChannel::IridescenceFactor, "Iridescence Strength"},
                                            {DebugChannel::IridescenceThickness, "Iridescence Thickness"},
                                        }},
                        {"Anisotropy", {
                                           {DebugChannel::AnisotropyStrength, "Anisotropic Strength"},
                                           {DebugChannel::AnisotropyDirection, "Anisotropic Direction"},
                                       }},
                    };
                    const auto label_for = [&](DebugChannel ch) {
                        for (const auto &group : groups) {
                            for (const auto &entry : group.Entries) {
                                if (entry.Value == ch) return entry.Label;
                            }
                        }
                        return "None";
                    };
                    if (BeginCombo("Channel", label_for(settings.DebugChannel))) {
                        for (const auto &group : groups) {
                            if (group.Label) SeparatorText(group.Label);
                            for (const auto &entry : group.Entries) {
                                const bool selected = entry.Value == settings.DebugChannel;
                                if (Selectable(entry.Label, selected) && !selected) {
                                    action::Emit(action::UpdateOf<&ViewportDisplay::DebugChannel>(viewport, entry.Value));
                                }
                                if (selected) SetItemDefaultFocus();
                            }
                        }
                        EndCombo();
                    }
                }

                EndPopup();
            }
            PopStyleVar();
        }
    }

    {
        const bool applies = WorkbenchShading(settings.ViewportShading) || r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit;
        SetCursorScreenPos(shading_start - ImVec2{buttons_gap + header_button_size.x, 0.f});
        ui::BeginIconButtonGroup(ImGuiAxis_X, header_button_size, 1, rounding);
        if (!applies) PushStyleVar(ImGuiStyleVar_Alpha, GetStyle().Alpha * 0.5f);
        if (ui::IconButton("##XRay", &icons.XRay, XRayFlag(settings))) action::Emit(action::view::ToggleXRay{viewport});
        if (!applies) PopStyleVar();
        ui::EndIconButtonGroup();
        if (IsItemHovered()) frame.OverlayControlsHovered = true;
    }

    {
        const float overlay_group_width = header_button_size.x + ui::IconButtonSeam + shading_arrow_w;
        const auto group_start = shading_start - ImVec2{2.f * buttons_gap + header_button_size.x + overlay_group_width, 0.f};
        SetCursorScreenPos(group_start);
        ui::BeginIconButtonGroup(ImGuiAxis_X, header_button_size, 2, rounding);
        if (ui::IconButton("##Overlays", &icons.Overlay, settings.ShowOverlays)) action::Emit(action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, !settings.ShowOverlays));
        if (ui::IconButton("##OverlayArrow", nullptr, IsPopupOpen("##OverlayDropdown"), true, shading_arrow_w)) OpenPopup("##OverlayDropdown");
        ui::DropdownArrow();
        ui::EndIconButtonGroup();
        if (IsItemHovered()) frame.OverlayControlsHovered = true;
        {
            SetNextWindowPos(group_start + ImVec2{overlay_group_width, header_button_size.y + 2.f}, ImGuiCond_Always, {1.f, 0.f});
            PushStyleVar(ImGuiStyleVar_WindowPadding, {8, 8});
            if (BeginPopup("##OverlayDropdown")) {
                frame.OverlayControlsHovered = true;
                TextUnformatted("Viewport overlays");
                Separator();
                ui::Edit edit{r, viewport};
                ui::DrawFields<ViewportOverlays>(edit.Sub<&ViewportDisplay::Overlays>());
                if (!r.get<const SelectionFlags>(state::Document).Visible.empty()) {
                    edit.Section<&ViewportDisplay::Selection>();
                    ui::DrawFields<SelectionOverlays>(edit.Sub<&ViewportDisplay::Selection>());
                }
                if (UsesOfVolumes(r).Grids) {
                    edit.Section<&ViewportDisplay::Volumes>();
                    auto volumes = edit.Sub<&ViewportDisplay::Volumes>();
                    volumes.Draw<&VolumeDisplay::Boxes>();
                    if (settings.ViewportShading == ViewportShadingMode::Solid) {
                        volumes.Draw<&VolumeDisplay::Density>();
                        volumes.Draw<&VolumeDisplay::Slice>();
                        if (settings.Volumes.Slice) {
                            volumes.Draw<&VolumeDisplay::SliceAxis>();
                            volumes.Draw<&VolumeDisplay::SlicePosition>();
                        }
                    }
                }
                EndPopup();
            }
            PopStyleVar();
        }
    }

    PopItemFlag();
    SetCursorScreenPos(saved_cursor);

    const auto *task = r.try_get<const graph::SelectionEditing>(state::Document);
    if (active && scope.MeshEdit && !task) DrawMeshOperatorMenus(r, menu_anchor);
    // Align capital tops below the header with the same inset used beside the tool buttons.
    const float text_indent = tool_button_size.x + overlay_corner_gap * 2.f;
    SetCursorScreenPos({header_min.x, std::round(below_header - GetFontBaked()->FindGlyph('H')->Y0)});
    Indent(text_indent);
    if (task) {
        AlignTextToFramePadding();
        if (task->Port) Text("Edit selection: %s", graph::PortOf(r, task->Node, *task->Port)->Name.c_str());
        else graph::VisitKind(r.get<const graph::GraphNode>(task->Node).Kind, []<typename K> { Text("Edit selection: %s", field::TypeLabel<K>.c_str()); });
        SameLine();
        if (Button("Done (Enter)")) action::Emit(action::nodes::FinishSelection{});
        SameLine();
        if (Button("Cancel (Esc)")) action::Cancel();
        if (IsAnyItemHovered()) frame.OverlayControlsHovered = true;
        TextUnformatted("Input geometry | 1 Vertices  2 Edges  3 Faces");
    }
    if (const auto &display = r.get<const ViewportDisplay>(viewport); scope.MeshEdit && display.ShowOverlays && display.Overlays.Statistics) {
        const auto mesh = ViewportMesh(r);
        const auto *summary = mesh != state::Null ? GetElementSelectionSummary(r, mesh, r.get<const EditMode>(state::Document).Value) : nullptr;
        if (mesh != state::Null) Text("%u selected", summary ? summary->SelectedCount : 0u);
    }
    Unindent(text_indent);
    SetCursorScreenPos(saved_cursor);
    const auto camera = DisplayCamera(r, viewport);
    {
        const vec2 pos{header_max.x - OrientationGizmoSize - overlay_corner_gap, below_header};
        const auto axes = colors::MakeAxes(r.get<const ViewportTheme>(state::Document).AxisColors);
        if (active) {
            const auto interaction = OrientationGizmo::Interact(pos, OrientationGizmoSize, camera, !active_transform && !any_popup_open);
            const auto &ctx = OrientationGizmo::Ctx;
            OrientationGizmo::Render(ctx.View, axes, ctx.Hovered || ctx.DragEndPos, ctx.HoveredAxis);
            if (interaction) {
                std::visit(
                    overloaded{
                        [&](OrientationGizmo::RotateBy rot) { EmitViewNav(r, action::view::OrbitViewCamera{viewport, rot.Delta}); },
                        [&](OrientationGizmo::AlignTo a) { EmitViewNav(r, action::view::SetViewCameraTargetDirection{viewport, a.Direction}); },
                    },
                    *interaction
                );
            }
        } else {
            OrientationGizmo::Render(OrientationGizmo::LayoutOf(pos, OrientationGizmoSize, camera), axes);
        }
    }
    if (!active) return;
    const auto mode_scope = ScopeOf(r);

    r.edit<GizmoInteraction>(state::Document).RenderTransform.reset();
    if (!task && !DrawOperationHandle(r, frame, camera, viewport_rect) && r.get<const SelectionFlags>(state::Document).HasTransformTarget) {
        const auto gizmo_active_entity = mode_scope.Bone ? FindActiveBone(r) : FindActiveEntity(r);
        const auto active_scale = VisibleInViewport(r, gizmo_active_entity) ? AxisScale(*WorldTransformOf(r, gizmo_active_entity)) : vec3{1};
        const auto *start_pivot = r.try_get<const StartPivot>(state::Document);
        auto pivot = start_pivot ? *start_pivot : TransformPivot(r);
        if (mode_scope.MeshEdit) {
            if (const auto *pending = r.try_get<const PendingTransform>(state::Document)) pivot.P += pending->Translation;
        }

        const auto &gizmo_state = r.get<const TransformGizmoState>(state::Document);
        auto gizmo_config = gizmo_state.Config;
        gizmo_config.Type = EffectiveGizmoType(r);
        auto &gizmo = r.edit<GizmoInteraction>(state::Document);
        const auto gizmo_transform = GizmoTransform{{.P = pivot.P, .R = pivot.R, .S = active_scale}, gizmo_state.Mode};
        const auto *start_screen = r.try_get<const StartScreenTransform>(state::Document);
        const bool was_using = gizmo.IsUsing();
        auto interact_result = TransformGizmo::Interact(
            gizmo,
            gizmo_transform,
            gizmo_config, camera, viewport_rect, ToVec2(GetMousePos()) + frame.AccumulatedWrapMouseDelta,
            start_screen ? std::optional{start_screen->Value} : std::nullopt
        );
        if (gizmo.Cancelled) {
            gizmo.Cancelled = false;
            action::Cancel();
        } else if (interact_result) {
            const auto &td = interact_result->Delta;
            if (mode_scope.MeshEdit) {
                action::Emit(action::view::TransformElements{td}, action::Phase::Stage);
            } else {
                if (interact_result->Axis != vec3{}) action::Emit(action::view::RotateSelection{interact_result->Axis, interact_result->Angle}, action::Phase::Stage);
                else action::Emit(action::view::TransformSelection{td}, action::Phase::Stage);
            }
        } else if (was_using || start_pivot) {
            action::Commit();
        }

        gizmo.RenderTransform = gizmo_transform;
        if (interact_result) gizmo.RenderTransform->P = interact_result->Start.P + interact_result->Delta.P;
    }

    // Consume the operator Apply flag directly in the overlay.
    r.remove<StartScreenTransform>(state::Document);
}

void DrawOverlay(state::Registry &r, FrameState &frame, state::Entity viewport, bool active) {
    const auto viewport_rect = ViewportImageRect(r, viewport);
    const auto camera = DisplayCamera(r, viewport);

    {
        const auto axes = colors::MakeAxes(r.get<const ViewportTheme>(state::Document).AxisColors);
        const auto &gizmo = r.get<const GizmoInteraction>(state::Document);
        const auto type = EffectiveGizmoType(r);
        if (active) {
            TransformGizmo::Render(gizmo, type, camera, viewport_rect, axes);
        } else {
            auto idle = gizmo;
            idle.Current.reset();
            idle.Start.reset();
            TransformGizmo::Render(idle, type, camera, viewport_rect, axes);
        }
    }
    if (active) {
        if (frame.MeshDrag && frame.MeshDrag->Value != MeshOperatorDrag::Op::Knife && frame.MeshDrag->Value != MeshOperatorDrag::Op::LoopSlide) DrawDashedGuide(*GetWindowDrawList(), std::bit_cast<ImVec2>(frame.MeshDrag->CenterPx), GetMousePos());

        if (frame.BoxDrag) {
            auto &dl = *GetWindowDrawList();
            const auto box_min = Min(frame.BoxDrag->Start, frame.BoxDrag->End);
            const auto box_max = Max(frame.BoxDrag->Start, frame.BoxDrag->End);
            dl.AddRectFilled(std::bit_cast<ImVec2>(box_min), std::bit_cast<ImVec2>(box_max), IM_COL32(255, 255, 255, 30));

            static constexpr auto outline_color{IM_COL32(255, 255, 255, 200)};
            DrawDashedLine(dl, {box_min.x, box_min.y}, {box_max.x, box_min.y}, outline_color);
            DrawDashedLine(dl, {box_min.x, box_max.y}, {box_max.x, box_max.y}, outline_color);
            DrawDashedLine(dl, {box_min.x, box_min.y}, {box_min.x, box_max.y}, outline_color);
            DrawDashedLine(dl, {box_max.x, box_min.y}, {box_max.x, box_max.y}, outline_color);
        }
    }

    if (const auto output = OutputOf(r, viewport); output.Fields.Camera != state::Null && !output.Exact && !camera.IsAnimating()) {
        const float cam_aspect = AspectRatio(LookThroughLens(r, viewport, output));
        const auto frame_size = vec2{viewport_rect.size.y * cam_aspect, viewport_rect.size.y} * LookThroughFrameRatio(cam_aspect, viewport_rect.size.x / viewport_rect.size.y);
        const vec2 vp_center = viewport_rect.pos + viewport_rect.size * 0.5f;
        const vec2 fmin = vp_center - frame_size * 0.5f, fmax = vp_center + frame_size * 0.5f;
        const auto vmin = viewport_rect.pos, vmax = viewport_rect.pos + viewport_rect.size;

        auto &dl = *GetWindowDrawList();
        static constexpr auto dim = IM_COL32(0, 0, 0, 100);
        const auto iv = [](vec2 v) { return std::bit_cast<ImVec2>(v); };
        dl.AddRectFilled(iv(vmin), iv({vmax.x, fmin.y}), dim);
        dl.AddRectFilled(iv({vmin.x, fmax.y}), iv(vmax), dim);
        dl.AddRectFilled(iv({vmin.x, fmin.y}), iv({fmin.x, fmax.y}), dim);
        dl.AddRectFilled(iv({fmax.x, fmin.y}), iv({vmax.x, fmax.y}), dim);
    }
}
