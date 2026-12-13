#pragma once

#include "armature/BoneId.h"
#include "selection/Selection.h"

#include <map>
#include <set>

constexpr uint32_t ElementStateSelected{1u << 0}, ElementStateActive{1u << 1};

struct MeshElementSelection {};

// Persistent on an object whose geometry's graph places instances: the selected placements by index, and the active one or InvalidOffset.
// A selected placement leaves the object itself unselected.
struct PlacementSelection {
    std::set<uint32_t> Placements;
    uint32_t Active{InvalidOffset};
};

struct ElementRange {
    state::Entity MeshEntity;
    uint32_t Count;
};

// The selection an additive box drag started from, recorded by the drag's first update and removed when its gesture ends.
struct AdditiveBoxSelectBaseline {
    std::vector<state::Entity> SelectedEntities;
    std::map<state::Entity, std::set<uint32_t>> Placements;
    std::vector<std::pair<state::Entity, BoneSelection>> BoneSelections;
    bool ElementSelectionCaptured{};
};

// Excite uses edit-selection storage temporarily and restores this authoritative edit domain on return to Edit mode.
struct ExciteSelectionBaseline {
    Element Mode{Element::None};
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
