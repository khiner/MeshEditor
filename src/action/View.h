#pragma once

#include "CameraTypes.h"
#include "action/Emit.h"
#include "gizmo/TransformGizmoTypes.h"
#include "gpu/Element.h"
#include "gpu/WorkspaceLights.h"
#include "scene/TransformStack.h"
#include "viewport/ViewportDisplay.h"

namespace action::view {
struct SetInteractionMode {
    InteractionMode Mode;
};
struct CycleInteractionMode {};
struct SetEditMode {
    Element Mode;
};
struct EnterLookThroughCamera {
    state::Entity Viewport, Camera;
};
struct ExitLookThroughCamera {
    state::Entity Viewport;
};
struct SetLookThroughCamera {
    state::Entity Viewport;
    state::Entity Entity;
    OutputChoice Output{};
};
struct SetViewportScene {
    state::Entity Viewport;
    state::Entity Scene;
};
struct SetViewportShading {
    state::Entity Viewport;
    ViewportShadingMode Mode;
};
// Limit X-ray toggling to the current shading family.
struct ToggleXRay {
    state::Entity Viewport;
};
struct OrbitViewCamera {
    state::Entity Viewport;
    vec2 DeltaRad;
};
struct ZoomViewCamera {
    state::Entity Viewport;
    float Factor;
};
struct ResetViewCamera {
    state::Entity Viewport;
};
struct ResetViewportTheme {};
struct ResetNodeTheme {};
struct ResetInterfaceTheme {};
struct ResetTimelineTheme {};
struct ResetPbrLighting {
    state::Entity Viewport;
    bool Rendered;
};
// Share solid-mode lights to limit the action variant size.
struct SetWorkspaceLights {
    state::Entity Viewport;
    std::unique_ptr<WorkspaceLights> Value;
};
struct SetViewCameraTarget {
    state::Entity Viewport;
    vec3 Target;
};
struct SetViewCameraLens {
    state::Entity Viewport;
    CameraLens Data;
};
struct SetViewCameraTargetDirection {
    state::Entity Viewport;
    vec3 Direction;
};
struct EditOp {
    enum Command : uint8_t { Add,
                             Pivot,
                             Value,
                             Remove,
                             RemovePair,
                             Inverse,
                             Reset,
                             EulerOrder };
    state::Entity Entity;
    uint32_t Index{};
    Command What;
    OpKind Kind{};
    std::vector<double> Data{};
};
struct MoveOp {
    state::Entity Entity;
    uint32_t From, To;
};
struct RenameOp {
    state::Entity Entity;
    uint32_t Index;
    std::string Name;
};
struct TransformSelection {
    Transform Delta;
};
struct RotateSelection {
    vec3 Axis;
    float Angle;
};
// Apply staged element motion around the selection pivot on commit.
struct TransformElements {
    Transform Delta;
};

// Select tools clear the transform type, while transform tools retain the hidden selection gesture.
struct SetActiveTool {
    enum class Tool : uint8_t {
        SelectBox,
        SelectClick,
        Translate,
        Rotate,
        Scale,
        Universal
    };
    Tool Value;
};

// Restore the starting state of active drags and set the next transform type without recording the change.
struct LatchTransform {
    TransformGizmo::TransformType Value;
};

// Identify studio lighting by HDRI name for stability across directory scans.
struct SetStudioEnvironment {
    state::Entity Viewport;
    std::string Name;
};

struct SetPanelVisible {
    std::string Name;
    bool Visible;
};
struct SetViewportOpen {
    state::Entity Viewport;
    bool Open;
};
struct StopCameraMotion {};
struct EnterGraph {
    state::Entity Target;
    enum Mode : uint8_t { Direct,
                          Node,
                          Breadcrumb,
                          Reveal } Via{Direct};
};
struct EnterAudioGraph {};
struct NavigateCanvas {
    numeric::vec2 Pan{}, Anchor{};
    float Scale{1};
    void Apply(numeric::vec2 &offset, float &zoom) const;
};
struct InspectNode {
    state::Entity Node;
};
struct MarkReportsRead {
    size_t Through;
};
struct RecompileShaders {};
struct SetPropertySearch {
    std::string Text;
};
struct PinObject {
    state::Entity Object;
};
struct FocusViewport {
    state::Entity Viewport;
};
struct AddViewport {};
// Preserve the last viewport.
struct RemoveViewport {
    state::Entity Viewport;
};
// Add an image of how near each surface in the view is.
struct AddViewDepth {
    state::Entity Viewport;
};
struct RequestViewImage {
    state::Entity Viewport;
    std::string Prompt;
    uint32_t Seed;
};

using Action = std::variant<
    SetInteractionMode, CycleInteractionMode, SetEditMode,
    EnterLookThroughCamera, ExitLookThroughCamera, SetLookThroughCamera, SetViewportScene,
    SetViewportShading, ToggleXRay, OrbitViewCamera, ZoomViewCamera,
    ResetViewCamera, ResetViewportTheme, ResetNodeTheme, ResetInterfaceTheme, ResetTimelineTheme, ResetPbrLighting, SetWorkspaceLights,
    SetViewCameraTarget, SetViewCameraLens, SetViewCameraTargetDirection,
    EditOp, MoveOp, RenameOp, RotateSelection, TransformSelection, TransformElements, SetActiveTool, LatchTransform,
    SetStudioEnvironment, SetPropertySearch, PinObject, FocusViewport, AddViewport, RemoveViewport,
    SetPanelVisible, SetViewportOpen, StopCameraMotion, EnterGraph, EnterAudioGraph, NavigateCanvas, InspectNode, MarkReportsRead, RecompileShaders, AddViewDepth, RequestViewImage>;

void Apply(state::Registry &, const Action &);
} // namespace action::view
namespace action {
void Append(Destination, view::Action);
}
