#pragma once

#include "action/Nodes.h"
#include "animation/AnimationData.h"
#include "viewport/ViewportSchema.h"

struct TabSelection {
    uint32_t Bar{}, Tab{};
    bool operator==(const TabSelection &) const = default;
};

struct PanelState {
    struct StorageValue {
        uint32_t Key{}, Value{};
        bool operator==(const StorageValue &) const = default;
    };
    uint32_t Window{};
    float X{}, Y{};
    std::vector<StorageValue> Storage;
    bool operator==(const PanelState &) const = default;
};

struct PendingPanelState {
    PanelState Value;
    bool StorageApplied{false}, ScrollApplied{false};
};

struct PanelVisibility {
    bool SceneControls{true};
    bool Timeline{true};
    bool Style{true};
    bool Info{true};
    bool Properties{true};
    bool ImGuiDemo{false}, ImSpinnerDemo{false}, ImPlotDemo{false};
    bool Debug{false};
    bool History{true};
    bool Nodes{true};
};

struct Panel {
    const char *Name;
    bool PanelVisibility::*Flag;
    bool Visible{true};
};

struct HistoryRow {
    uint32_t Node;
    uint32_t Depth; // Only later branches add indentation.
    uint32_t Rails{}; // Ancestor forks with another branch below this row.
};
struct HistoryPanel : Panel {
    bool ValidateRequested{false};
    uint64_t TreeRevision{UINT64_MAX};
    std::vector<HistoryRow> Rows{};
    std::vector<std::optional<uint32_t>> RowByNode{};
    std::optional<uint32_t> EditorNode; // Node with saved editor state
    bool EditorOpen{true};
};

struct GraphCanvas {
    state::Entity Graph{state::Null};
    numeric::vec2 Offset{};
    float Zoom{1};
};
struct NodeCanvas {
    numeric::vec2 Offset{}; // <= 0
    float Zoom{1};
    state::Entity Root{state::Null};
    state::Entity Object{state::Null};
    std::vector<state::Entity> Path; // Subgraph nodes from Root to the displayed page, outermost first
    state::Entity Inspected{state::Null}; // Node with read-only properties on a built-in subgraph page
    std::vector<GraphCanvas> Locations;
};
// Return the last subgraph node in the path or Root for an empty path.
inline state::Entity PageGraph(const NodeCanvas &canvas) { return canvas.Path.empty() ? canvas.Root : canvas.Path.back(); }
enum class NodeDrag : uint8_t { None,
                                Pan,
                                Move,
                                Grab,
                                Wire,
                                Box };
namespace graph {
struct UseCounts;
struct NodePage;
} // namespace graph
struct NodesPanel : Panel {
    action::nodes::CacheChange CacheDraft{};
    std::shared_ptr<graph::NodePage> Page; // Page and layout retained across frames
    NodeCanvas Canvas{};
    uint64_t Epoch{};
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
    bool EnteringAudio{false}; // Enter the audio graph's page once the graph the Audio button added exists
    bool Linking{false}; // Limit Add to compatible sockets and connect the dropped wire to the selected socket
    std::string Search;
    int SearchHighlight{}; // Enter adds this search result
    std::optional<state::Entity> Followed; // Last active node, empty before the first frame
    std::string PropertySearch;
    state::Entity UsersOf{state::Null}; // Item whose users appear in Properties
    uint64_t UsersRevision{UINT64_MAX};
    std::vector<graph::SceneReference> Users;
    uint64_t UsesRevision{UINT64_MAX};
    std::shared_ptr<graph::UseCounts> Uses; // Subgraph nodes per referenced subgraph
    std::array<char, 512> NameEdit{};
    uint32_t NameEditId{}; // Active name field ID or zero
    // Retain textures through the last ImGui frame that drew them in Properties.
    struct ShownImage {
        std::vector<std::shared_ptr<const void>> Hold;
        int Frame{};
    };
    ShownImage NodeImage;
};

struct PanelsState {
    Panel
        SceneControls{"Scene controls", &PanelVisibility::SceneControls},
        Timeline{"Timeline", &PanelVisibility::Timeline},
        Style{"Style", &PanelVisibility::Style},
        Info{"Info", &PanelVisibility::Info},
        Properties{"Properties", &PanelVisibility::Properties},
        ImGuiDemo{"Dear ImGui Demo", &PanelVisibility::ImGuiDemo, false},
        ImSpinnerDemo{"ImSpinner Demo", &PanelVisibility::ImSpinnerDemo, false},
        ImPlotDemo{"ImPlot Demo", &PanelVisibility::ImPlotDemo, false},
        Debug{"Debug", &PanelVisibility::Debug, false};
    HistoryPanel History{{"History", &PanelVisibility::History}};
    NodesPanel Nodes{{"Nodes", &PanelVisibility::Nodes}};
    std::string TargetFilter;
    struct CurveView {
        state::Entity Owner{state::Null};
        ChannelTarget Target{};
        size_t Selected{};
        int Handle{};
        double Bottom{}, Top{}, Start{}, Duration{};
        std::weak_ptr<const usd::CurveData> Source;
        std::vector<usd::Knot> Knots;
        std::vector<double> Samples;
    } Curve;
    struct ClipView {
        state::Entity Owner{state::Null};
        size_t Set{}, Index{};
        bool Timing{}, Fit{};
        std::optional<std::array<double, 2>> Drag;
        double Low{}, High{};
    } Clips;
    struct ClipSource {
        std::string Name, Prim, File, Pattern;
        std::vector<int> Frames;
        int First{}, Last{}, Stride{1};
        bool Sequence{};
    } ClipDraft;
    std::string PendingIni;
    std::vector<TabSelection> PendingTabs;
    std::vector<PendingPanelState> PendingPanels;
    bool LayoutLoaded{false};
    bool IniApplied{false}; // Layout loaded at the end of the previous frame
};
inline void Reset(PanelsState &panels, state::Registry &) {
    panels.Nodes.PropertySearch.clear();
}

// Use Panels menu order.
template<typename Panels> auto AllPanels(Panels &panels) {
    using P = std::conditional_t<std::is_const_v<Panels>, const Panel *, Panel *>;
    return std::to_array<P>({&panels.History, &panels.Nodes, &panels.Info, &panels.Style, &panels.Debug, &panels.ImGuiDemo, &panels.ImSpinnerDemo, &panels.ImPlotDemo, &panels.SceneControls, &panels.Properties, &panels.Timeline});
}

inline PanelVisibility GetPanelVisibility(const PanelsState &panels) {
    PanelVisibility visibility;
    for (const auto *panel : AllPanels(panels)) visibility.*panel->Flag = panel->Visible;
    return visibility;
}

inline void SetPanelVisibility(PanelsState &panels, const PanelVisibility &visibility) {
    for (auto *panel : AllPanels(panels)) panel->Visible = visibility.*panel->Flag;
}
