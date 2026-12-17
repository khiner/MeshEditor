#pragma once

#include "action/Core.h"
#include "action/Emit.h"

#include <filesystem>
#include <string>
#include <variant>
#include <vector>

enum class BindingPurpose : uint8_t;

namespace action::scene {
// Limit scenes to MaxScenes.
struct Add {
    std::string Name;
};
// Preserve the last scene and objects shared with other scenes.
struct Remove {
    state::Entity Scene;
};
struct LinkSelected {
    state::Entity Scene;
    Target Target{OnSelected{}};
};
// Preserve membership in at least one scene per selected root.
struct UnlinkSelected {
    state::Entity Scene;
    Target Target{OnSelected{}};
};

struct EditLightLink {
    state::Entity Owner;
    bool Casters;
    enum Op : uint8_t { Root,
                        Set,
                        Selection,
                        Remove } Operation;
    bool Include;
    std::vector<state::Entity> Route;
};
struct SetEnvironmentImage {
    state::Entity Scene;
    std::filesystem::path Path;
    bool Profile{};
};
struct SetEnvironmentColorSpace {
    state::Entity Scene;
    std::string ColorSpace;
};

struct NewVariant {
    std::string Set, Variant;
    state::Entity Subgraph{state::Null}; // Material choices have no subgraph.
};
struct DefineVariant {
    state::Entity Owner;
    std::unique_ptr<NewVariant> Name;
};
// Use an empty prim for editable material and instance sets. An empty variant clears the selection when supported.
struct VariantName {
    std::string Prim, Set, Variant;
};
struct SelectVariant {
    state::Entity Owner;
    std::unique_ptr<VariantName> Name;
};
struct VariantEdit {
    std::string Prim, Set, Variant;
    std::string Rename{}; // Empty to remove.
    std::string Replacement{}; // Select before removing the current variant.
};
struct EditVariant {
    state::Entity Owner;
    std::unique_ptr<VariantEdit> Edit;
};
struct BindVariantMaterial {
    state::Entity Owner, Object;
    std::unique_ptr<std::string> Set{std::make_unique<std::string>()}; // Empty for base bindings.
    uint32_t Slot;
    BindingPurpose Purpose;
    std::optional<state::Entity> Material;
};

using Action = std::variant<Add, Remove, LinkSelected, UnlinkSelected, EditLightLink, SetEnvironmentImage, SetEnvironmentColorSpace, DefineVariant, SelectVariant, BindVariantMaterial, EditVariant>;

void Apply(state::Registry &, const Action &);
} // namespace action::scene
namespace action {
void Append(Destination, scene::Action);
}
