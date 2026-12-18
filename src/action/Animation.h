#pragma once

#include "action/Core.h"
#include "action/Emit.h"
#include "animation/AnimationData.h"

namespace action::animation {
// Target bones in Pose mode and objects otherwise.
// Omitting the target inserts transform keys or deletes keys across all channels.
struct KeyScope {
    Target Target{OnActive{}};
    std::optional<ChannelTarget> Channel{};
};
struct InsertKey {
    KeyScope Keys;
};
struct DeleteKey {
    KeyScope Keys;
};
struct SetWeight {
    state::Entity Object;
    uint32_t Index;
    float Value;
};
struct EditShape {
    state::Entity Mesh;
    uint32_t Id{}, Parent{};
    std::unique_ptr<std::string> Name;
    float Weight{1};
    bool Remove{};
};
struct SculptShape {
    state::Entity Mesh;
    uint32_t Id;
};
struct RecordChanged {};
struct AddAnimation {
    std::string Name;
};
struct RenameAnimation {
    uint32_t Index;
    std::string Name;
};
// Activate at the start frame, end at the last key and restore fields unique to the previous animation to rest.
struct SelectAnimation {
    uint32_t Index;
};

using Action = std::variant<InsertKey, DeleteKey, RecordChanged, AddAnimation, RenameAnimation, SelectAnimation, SetWeight, EditShape, SculptShape>;

void Apply(state::Registry &, const Action &);
} // namespace action::animation
namespace action {
void Append(Destination, animation::Action);
}
