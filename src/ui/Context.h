#pragma once

#include "action/Nodes.h"
#include "action/Scene.h"
#include "audio/AudioSamples.h"
#include "gizmo/GizmoInteraction.h"
#include "ml/Models.h"
#include "ui/ChoiceCombo.h"
#include "viewport/RenderView.h"
#include "viewport/ViewportInteractionState.h"

#include <set>

namespace ui {
using numeric::vec2, numeric::vec3;

// Restage the mesh operation on each mouse change.
// Measure loop slide from StartPx along RailPx in rail lengths.
struct MeshOperatorDrag {
    enum class Op : uint8_t { Inset,
                              BevelEdges,
                              BevelVertices,
                              Knife,
                              LoopSlide };
    Op Value{Op::Inset};
    vec2 StartPx{}, CenterPx{};
    float WorldPerPx{1.f};
    vec2 RailPx{}; // The picked edge's half from its center to its positive end in logical pixels
    vec3 Positive{}; // The picked edge's mesh-local direction toward its positive end
    vec3 Center{}; // The picked edge's mesh-local midpoint, where the cut inserts the new loop's reference vertex
    state::Entity MeshEntity{state::Null};
    uint32_t Reference{InvalidOffset}; // The new loop's vertex at Center, found once the cut has cooked
    uint32_t Segments{1};
    bool Individual{false};
    float WheelAccum{0.f};
    std::optional<float> Staged;
};

struct BoxSelectDrag {
    vec2 Start, End;
    bool Additive; // Shift was held at mouse-down.
    std::optional<std::pair<std::pair<vec2, vec2>, RenderView>> Emitted; // The box and view last staged.
};

enum class NodeDrag : uint8_t { None,
                                Pan,
                                Move,
                                Grab,
                                Wire,
                                Box };
struct NodeInput {
    uint64_t Navigation{};
    NodeDrag Drag{NodeDrag::None};
    numeric::vec2 Press{};
    numeric::uvec2 MoveStart{}; // Node cell at the start of the move
    numeric::uvec2 AddAt{}; // Add menu cell and starting position for the new node
    uint32_t ContextNode{UINT32_MAX};
    uint16_t ContextSocket{UINT16_MAX};
    uint32_t DragNode{UINT32_MAX}; // Node index for the active move, grab, or wire gesture
    uint32_t GrabAfter{}; // Start dragging the new active node after the count exceeds this value
    std::optional<action::nodes::Link> LinkingAdd; // Apply next frame with the new node at the null endpoint
    state::Entity LinkingActive{state::Null}; // Active node before insertion, replaced by the new node
    uint32_t Expanded{UINT32_MAX};
    uint32_t PickNode{UINT32_MAX}; // Node with selectable sockets for the current wire
    uint32_t DetachNode{UINT32_MAX}; // Original destination of the dragged link
    uint16_t DetachSlot{};
    bool PickTray{false}; // Limit the picker to tray sockets
    uint16_t DragSocket{};
    bool Moved{false}; // The first move step passed the drag threshold.
    bool Hovered{false}; // Enable canvas shortcuts while the pointer is over the canvas
    bool Linking{false}; // Limit Add to compatible sockets and connect the dropped wire to the selected socket
};

struct PointerInput {
    uint64_t Revision{};
    void Sync(uint64_t revision) {
        if (Revision != revision) *this = {.Revision = revision};
    }
    GizmoInteraction Gizmo;
    OrientationGizmo::Context Orientation;
    ImVec2 PreviousClick{-FLT_MAX, -FLT_MAX}, CurrentClick{-FLT_MAX, -FLT_MAX};
    bool EscapePressed{};
    uint32_t WrapGuard[2]{};
    struct OperationDrag {
        state::Entity Node{state::Null};
        Transform Value;
    };
    std::optional<OperationDrag> OperationStart;
    vec2 AccumulatedWrapMouseDelta{0, 0};
    vec2 PreciseWheelDelta{0, 0};
    bool PreciseScrolling{false};
    float Magnification{0}; // The trackpad pinch's summed magnification
    std::optional<BoxSelectDrag> BoxDrag;
    std::optional<MeshOperatorDrag> MeshDrag;
    bool OverlayControlsHovered{false};
};

struct CollectionDraft {
    state::Entity Scene{state::Null};
    uint64_t Epoch{};
    struct Assignment {
        action::scene::AssignCollection Target;
        std::map<state::Entity, std::string> Eligibility;
        PickerSearch Search;
        bool Open{true}, Focus{true};
    };
    std::optional<Assignment> Picker;
    bool RenameRequested{}, ScrollToFocus{};
    std::optional<int> Editing;
    std::string Name;
    struct ExpressionDraft {
        CollectionKey Key;
        std::string Pattern, Error;
        std::optional<std::vector<state::Entity>> Matches;
        void ClearPreview() {
            Matches.reset();
            Error.clear();
        }
    } Expression;
    action::scene::AssignCollection Drag;
    size_t DragCount{};
    std::string DragLabel;
    bool DragTarget{}, FromTree{}, DragValid{};
};

// Each ImGui context owns its unfinished edits and gestures, including during offscreen validation.
struct Context {
    static Context &Current() {
        auto *contextState = static_cast<Context *>(ImGui::GetIO().UserData);
        IM_ASSERT(contextState);
        return *contextState;
    }

    struct VariantSetDraft {
        std::string Name, First;
    } SceneSet, MaterialSet;
    struct VariantDraft {
        std::string Name, Added;
    } Variant;
    struct ShapeDraft {
        std::string Name;
        float Weight{};
    } Shape;
    struct MotionInput {
        std::string Prompt;
        float Seconds{4.f};
        int Seed{};
    } Motion;
    struct FaceInput {
        ml::FaceStyle Style;
        SampleClip Clip;
    } Face;
    ml::VideoMotion VideoMotion;
    struct ViewImageInput {
        std::string Prompt;
        int Seed{};
    } ViewImage;
    struct WaveDrag {
        enum class Hit { None,
                         Start,
                         End,
                         Move,
                         Select };
        ClipRange Range;
        uint64_t Frame{};
        Hit Handle{};
    } Wave;
    struct SampleDrag {
        ImGuiID Editing{};
        std::vector<uint32_t> Targets;
    } Samples;
    NodeInput Nodes;
    PointerInput Pointer;
    std::optional<uint32_t> CollapsedHistoryNode;
    int CurveHandle{};
    struct ClipGesture {
        state::Entity Owner{state::Null};
        uint64_t Epoch{};
        size_t Set{};
        double Low{}, High{};
        std::optional<std::array<double, 2>> Point;
    } Clips;
    CollectionDraft Collections;
    PickerSearch NodeSearch;
    action::nodes::CacheChange Cache;
    std::string TargetFilter;
    std::set<std::string> SampleAssetsFilter;
    struct ClipSource {
        std::string Name, Prim, File, Pattern;
        std::vector<int> Frames;
        int First{}, Last{}, Stride{1};
        bool Sequence{};
    } ClipDraft;
};

inline ImGuiContext *CreateContext(Context &contextState, ImFontAtlas *fonts = nullptr) {
    auto *context = ImGui::CreateContext(fonts);
    ImGui::SetCurrentContext(context);
    auto &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.UserData = &contextState;
    return context;
}
} // namespace ui
