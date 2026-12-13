#pragma once

#include "action/Action.h"
#include "project/Project.h"

namespace project {
struct EditDraft {
    uint32_t Node;
    uint64_t Revision; // The history revision the actions were decoded at.
    std::vector<action::Action> RecordedActions;
};

// Include the component and field for field writes.
std::string Label(const action::Action &);
// Finish any open gesture and commit the action separately.
// Return the current node if nothing was recorded.
std::optional<uint32_t> Do(Project &, action::Action, std::string label = {});
// Refresh the draft when the node or history changes.
EditDraft &DraftOf(Project &, uint32_t node);
} // namespace project
