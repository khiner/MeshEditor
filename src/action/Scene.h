#pragma once

#include "action/Core.h"
#include "action/Emit.h"

#include <filesystem>
#include <string>
#include <variant>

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

struct SetEnvironmentImage {
    state::Entity Scene;
    std::filesystem::path Path;
};
struct SetEnvironmentColorSpace {
    state::Entity Scene;
    std::string ColorSpace;
};

struct MaterialVariantName {
    std::string Set, Variant;
};
struct DefineMaterialVariant {
    state::Entity Owner;
    std::unique_ptr<MaterialVariantName> Name;
    bool Remove{};
};
// Use an empty prim for owner material variants and an empty variant for none.
struct VariantName {
    std::string Prim, Set, Variant;
};
struct SelectVariant {
    state::Entity Owner;
    std::unique_ptr<VariantName> Name;
};
struct BindVariantMaterial {
    state::Entity Owner, Object;
    std::unique_ptr<std::string> Set{std::make_unique<std::string>()}; // Empty for base bindings.
    uint32_t Slot;
    BindingPurpose Purpose;
    std::optional<state::Entity> Material;
};

using Action = std::variant<Add, Remove, LinkSelected, UnlinkSelected, SetEnvironmentImage, SetEnvironmentColorSpace, DefineMaterialVariant, SelectVariant, BindVariantMaterial>;

void Apply(state::Registry &, const Action &);
} // namespace action::scene
namespace action {
void Append(Destination, scene::Action);
}
