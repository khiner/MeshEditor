#pragma once

#include "action/Core.h"
#include "action/Emit.h"

#include <filesystem>
#include <string>
#include <variant>

enum class BindingPurpose : uint8_t;

namespace action::scene {
// Creates an empty scene, unless the document holds MaxScenes.
struct Add {
    std::string Name;
};
// Removes the scene and the objects in no other scene, unless it is the only scene.
struct Remove {
    state::Entity Scene;
};
// Adds the scene to the scenes of each selected node's root.
struct LinkSelected {
    state::Entity Scene;
    Target Target{OnSelected{}};
};
// Removes the scene from the scenes of each selected node's root that is in another scene.
struct UnlinkSelected {
    state::Entity Scene;
    Target Target{OnSelected{}};
};

// Lights the scene with a new image node of the equirectangular image file.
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
// A variant of a set, or none for an empty variant: a material variant set of the owner for an empty prim, and else a set of the prim the owner keeps.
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
