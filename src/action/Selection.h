#pragma once

#include "action/Emit.h"
#include "selection/Selection.h"
#include "state/Entity.h"

#include <span>
#include <vector>

namespace action::selection {
// An action with a placement acts on that placement of the graph of the geometry the object draws, in place of the object.
struct Select {
    state::Entity Entity;
    uint32_t Placement{InvalidOffset};
};
struct ToggleSelected {
    state::Entity Entity;
    uint32_t Placement{InvalidOffset};
};
// `Part`/`Additive` describe an optional sub-part merged after the selection state is established.
struct SelectBone {
    state::Entity Entity;
    std::optional<BoneSel> Part{};
    bool Additive{false};
};
struct ExtendActive {
    state::Entity Entity;
    uint32_t Placement{InvalidOffset};
};
struct ExtendBoneActive {
    state::Entity Entity;
    std::optional<BoneSel> Part{};
    bool Additive{false};
};
struct DeselectAll {};
struct SelectAll {};

// Positions are fractions of the viewport raster extent.
struct ApplyBoxSelect {
    std::pair<vec2, vec2> Box;
    bool Additive;
};
struct Pick {
    bool Shift;
    std::optional<SelectionHit> Hit;
};
struct ApplyEditElementClick {
    bool Toggle;
    std::optional<ElementHit> Hit;
};
struct ApplyTreeSelection {
    enum class ClearKind : uint8_t { None,
                                     BonesOnly,
                                     All };
    std::vector<state::Entity> Entities;
    uint32_t SelectCount{};
    state::Entity NavToActive{state::Null};
    ClearKind Clear{ClearKind::None};

    auto ToSelect() const { return std::span{Entities}.first(SelectCount); }
    auto ToDeselect() const { return std::span{Entities}.subspan(SelectCount); }
    void Add(state::Entity e, bool selected) {
        if (selected) Entities.insert(Entities.begin() + SelectCount++, e);
        else Entities.push_back(e);
    }
};

// The selection that replaces the current one with the nodes, bones through their bone tags, and makes `active` the active one, or keeps the active one for null.
ApplyTreeSelection SelectNodes(const state::Registry &, std::vector<state::Entity> nodes, state::Entity active);

using Action = std::variant<
    Select, ToggleSelected, SelectBone, ExtendActive, ExtendBoneActive,
    DeselectAll, SelectAll,
    ApplyBoxSelect, Pick, ApplyEditElementClick, ApplyTreeSelection>;

void Apply(state::Registry &, const Action &);
} // namespace action::selection
namespace action {
void Append(Destination, selection::Action);
}
