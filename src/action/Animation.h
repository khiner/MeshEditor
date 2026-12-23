#pragma once

#include "action/Core.h"
#include "animation/AnimationData.h"
#include "usd/ClipSet.h"

#include <filesystem>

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
    std::optional<double> Seconds;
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
struct CurveEdit {
    state::Entity Owner;
    ChannelTarget Target;
    std::optional<uint32_t> Index;
    std::optional<usd::Knot> Knot;
    std::optional<usd::CurveSettings> Settings;
};
struct EditCurve {
    std::unique_ptr<CurveEdit> Edit;
};
struct EditValueClips {
    state::Entity Owner;
    usd::ClipSets Sets;
    bool Reload{};
};
void Apply(state::Registry &, const EditValueClips &);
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

// Path is a glTF binary file with one animation on the joints of the armature's skin at SkinSlot, and Name defaults to "Motion".
struct ApplyMotion {
    state::Entity Armature;
    uint32_t SkinSlot;
    std::filesystem::path Path;
    std::unique_ptr<std::string> Name;
};

using Action = std::variant<InsertKey, DeleteKey, RecordChanged, AddAnimation, RenameAnimation, SelectAnimation, SetWeight, EditShape, SculptShape, EditCurve, EditValueClips, ApplyMotion>;

void Apply(state::Registry &, const Action &);
} // namespace action::animation
namespace action {
void Append(Destination, animation::Action);
}
