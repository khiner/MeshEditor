#pragma once

#include "gpu/Element.h"
#include "selection/BoneSelection.h"

#include "state/Entity.h"

#include <span>
#include <variant>
#include <vector>

using numeric::vec3;

struct StartPivot;

// The selected nodes in the frame's scene, in entity index order.
std::vector<state::Entity> SelectedIn(const state::Registry &, bool visibleOnly = false);
bool HasSelectedIn(const state::Registry &, bool visibleOnly = false);
std::vector<state::Entity> SelectedInstancers(const state::Registry &);
bool HasSelectedPlacements(const state::Registry &);
bool VisibleInViewport(const state::Registry &, state::Entity);
// Use a visible selected mesh when the active object is hidden.
state::Entity ViewportMesh(const state::Registry &);
// The meshes that the selected objects of every scene draw, in entity index order, or only the mesh whose selection is under edit.
// The scenes share the document's modes.
std::vector<state::Entity> EditedMeshes(const state::Registry &);

bool IsBoneEditMode(const state::Registry &);
bool CanDuplicate(const state::Registry &, bool visibleOnly = true);
bool CanDuplicateLinked(const state::Registry &);
bool CanDelete(const state::Registry &);
// The edited meshes of the acting scene with elements of the domain to select, by default the document's element mode.
std::vector<state::Entity> SelectableMeshes(const state::Registry &, std::optional<Element> = {});

// Returns the containing armature, or null if the entity is unrelated to an armature.
state::Entity FindArmatureObject(const state::Registry &, state::Entity);
// Return Null when no bone is active.
state::Entity FindActiveBone(const state::Registry &);

// The mean world position of the selected vertices of each mesh's transformable primary object.
vec3 EditSelectionCenter(const state::Registry &);
// Use the selection center and the active target's rotation for scaling and rotation.
StartPivot TransformPivot(const state::Registry &);

// Clear object and placement selections and select e exclusively, preserving Active for Null.
void Select(state::Registry &, state::Entity);
// Select e exclusively or clear BoneSelection while preserving BoneActive for Null.
void SelectBone(state::Registry &, state::Entity);

struct ObjectKind;
struct BoneIndex;
struct ObjectHit {
    state::EntityRef<ObjectKind> Entity;
    bool operator==(const ObjectHit &) const = default;
};
struct BoneHit {
    state::EntityRef<BoneIndex> Entity;
    BoneSel Part{BoneSel::Body};
    bool operator==(const BoneHit &) const = default;
};
struct PlacementHit {
    state::EntityRef<ObjectKind> Entity;
    uint32_t Placement{};
    bool operator==(const PlacementHit &) const = default;
};
using SelectionHit = std::variant<ObjectHit, BoneHit, PlacementHit>;
inline state::Entity HitEntity(const SelectionHit &hit) {
    return std::visit([](const auto &h) { return h.Entity.Value; }, hit);
}
inline std::optional<BoneSel> HitPart(const SelectionHit &hit) {
    if (const auto *bone = std::get_if<BoneHit>(&hit)) return bone->Part;
    return {};
}

struct ElementHit {
    state::Entity MeshEntity{state::Null};
    uint32_t Handle{};
};

// Combine bone parts and object sub-elements by target.
// Resolve Instance slots to the owning object and graph placements to their placement indices.
std::vector<SelectionHit> ResolveHits(state::Registry &, std::span<const state::Entity> raw, bool bone_mode, bool merge_parts = false);

namespace selection {
using PrimaryEditObjectMap = std::unordered_map<state::Entity, state::Entity>;
} // namespace selection
