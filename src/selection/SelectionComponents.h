#pragma once

#include "graph/InlineSelection.h"
#include "selection/Selection.h"

#include <map>
#include <set>

constexpr uint32_t ElementStateSelected{1u << 0}, ElementStateActive{1u << 1};

struct MeshElementSelection {};

// Store selected placement indices and the active index or InvalidOffset on the object.
// Placement selection leaves the object unselected.
struct PlacementSelection {
    std::set<uint32_t> Placements;
    uint32_t Active{InvalidOffset};
};

struct ElementRange {
    state::Entity MeshEntity;
    uint32_t Count;
};

// Capture the initial additive box selection on the first update and discard it at gesture end.
struct AdditiveBoxSelectBaseline {
    std::vector<state::Entity> SelectedEntities;
    std::map<state::Entity, std::set<uint32_t>> Placements;
    std::vector<std::pair<state::Entity, BoneSelection>> BoneSelections;
    bool ElementSelectionCaptured{};
};

// The mesh's element selection to restore when Excite mode, which uses its storage, ends.
struct ExciteSelectionBaseline {
    graph::InlineSelection Selection;
};

// Object/bone box-select awaiting GPU resolution against current scene state.
struct PendingBoxSelect {
    std::pair<vec2, vec2> Box;
    bool Additive;
    state::Entity Viewport;
};

enum class SelectionGesture : uint8_t {
    Click,
    Box,
};

struct BoxSelectState {
    SelectionGesture Gesture{SelectionGesture::Box};
};
