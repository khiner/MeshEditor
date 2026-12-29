#pragma once

#include "scene/SceneSchema.h"
#include "state/Entity.h"

#include <algorithm>
#include <ranges>
#include <span>
#include <vector>

struct Name {
    std::string Value;
};

void InitEntityNames(state::Registry &);
void DeinitEntityNames(state::Registry &);
void ReserveEntityNames(state::Registry &, size_t additional);

// On conflict choose a suffix above every live number for this prefix.
Name &EmplaceUniqueName(state::Registry &, state::Entity, std::string_view prefix);
std::string UniqueName(std::string_view prefix, std::span<const std::string_view> names);
// Remove one trailing `_<digits>` suffix before renumbering.
std::string_view NameStem(std::string_view);

// Require at least one scene per document and allow empty scenes.
struct Scene {};
// Reserve one bit per scene in the physics scene word.
inline constexpr uint32_t MaxScenes = 64;
// Require nonempty scene membership on roots and inherit it throughout each subtree.
struct SceneMembership {
    std::vector<state::Entity> Scenes;
};

// Fall back to the lowest-index scene or null.
state::Entity ResolveScene(const state::Registry &, state::Entity scene);
// Use the lowest-index scene without frame inputs.
state::Entity FrameScene(const state::Registry &);

// Allow any number of selected entities and at most one independent active entity.
// Keep the active entity until explicit replacement.
struct Selected {};
struct Active {};

// Remember the most recently selected element after deselection.
struct MeshActiveElement {
    uint32_t Handle;
};
// The vertex that audio strikes, last picked as an element, by a strike or in the audio panel.
struct MeshActiveVertex {
    uint32_t Handle;
};

// In Object mode select and draw the origin on Parent for sub-elements such as bones.
struct SubElementOf {
    state::Entity Parent;
};

struct ScaleLocked {}; // Allow only translation and rotation

enum class ObjectType : uint8_t {
    Empty,
    Mesh,
    Armature,
    Camera,
    Light,
};

struct ObjectKind {
    ObjectType Value{ObjectType::Empty};
};

// Add unparented objects to the frame's scene by default.
void EmplaceObject(state::Registry &, state::Entity, ObjectType, state::Entity scene = state::Null);

// Sort for deterministic traversal because edits and snapshot restoration can change storage order.
template<typename Compare = std::ranges::less>
std::vector<state::Entity> SortedEntities(std::ranges::input_range auto &&entities, Compare compare = {}) {
    auto sorted = entities | std::ranges::to<std::vector<state::Entity>>();
    std::ranges::sort(sorted, compare);
    return sorted;
}

// Require entity index order.
inline bool ContainsInIndexOrder(std::span<const state::Entity> entities, state::Entity e) {
    const auto it = std::ranges::lower_bound(entities, state::Index(e), {}, state::Index);
    return it != entities.end() && *it == e;
}

std::string IdString(state::Entity);
std::string GetName(const state::Registry &, state::Entity); // Fall back to hexadecimal ID

// Include objects in any scene and document items.
state::Entity FindActiveNode(const state::Registry &);
// Return state::Null for active entities outside the scene.
state::Entity FindActiveEntity(const state::Registry &, state::Entity scene);
state::Entity FindActiveEntity(const state::Registry &);

// Return null for objects without drawn geometry.
state::Entity GetMeshEntity(const state::Registry &, state::Entity);
state::Entity GetActiveMeshEntity(const state::Registry &);
state::Entity FindMeshEntity(const state::Registry &, state::Entity); // Fall back to the entity itself without ObjectGeometry
