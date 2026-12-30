#pragma once

#include "animation/AnimationData.h"
#include "graph/ItemGraph.h"
#include "numeric/vec2.h"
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
    uint64_t TreeRevision{UINT64_MAX};
    std::vector<HistoryRow> Rows{};
    std::vector<std::optional<uint32_t>> RowByNode{};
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
namespace graph {
struct UseCounts;
struct NodePage;
} // namespace graph
struct NodesPanel : Panel {
    std::shared_ptr<graph::NodePage> Page; // Page and layout retained across frames
    NodeCanvas Canvas{};
    uint64_t Epoch{};
    uint64_t Navigation{};
    std::optional<state::Entity> Followed; // Last active node, empty before the first frame
    std::string PropertySearch;
    state::Entity UsersOf{state::Null}; // Item whose users appear in Properties
    uint64_t UsersRevision{UINT64_MAX};
    std::vector<graph::SceneReference> Users;
    uint64_t UsesRevision{UINT64_MAX};
    std::shared_ptr<graph::UseCounts> Uses; // Subgraph nodes per referenced subgraph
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
    struct CurveView {
        state::Entity Owner{state::Null};
        ChannelTarget Target{};
        size_t Selected{};
        double Bottom{}, Top{}, Start{}, Duration{};
        std::weak_ptr<const usd::CurveData> Source;
        std::vector<usd::Knot> Knots;
        std::vector<double> Samples;
    } Curve;
    struct ClipView {
        state::Entity Owner{state::Null};
        size_t Set{}, Index{};
        bool Timing{}, Fit{};
    } Clips;
    std::string PendingIni;
    std::vector<TabSelection> PendingTabs;
    std::vector<PendingPanelState> PendingPanels;
    bool LayoutLoaded{false};
    bool IniApplied{false}; // Layout loaded at the end of the previous frame
};
inline void Reset(PanelsState &panels, state::Registry &) {
    panels.Nodes.PropertySearch.clear();
    panels.Curve = {};
    panels.Clips = {};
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
