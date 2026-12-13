#pragma once
#include "state/Entity.h"
#include <optional>
#include <span>
#include <vector>

struct AABB;
struct ColliderShape;

// Include explicit mesh references and objects displaying the mesh.
struct MeshColliderList {
    std::vector<state::Entity> Colliders;
};
// Use the previous mesh to remove destroyed colliders.
struct ColliderListedUnder {
    state::Entity MeshEntity;
};

void RegisterMeshColliderHandlers(state::Registry &);
std::span<const state::Entity> MeshCollidersOf(const state::Registry &, state::Entity mesh_entity);
// Update mesh membership on collider creation, change or removal.
void UpdateMeshColliders(state::Registry &);
// Fit automatic dimensions to nonempty vertex bounds.
std::optional<ColliderShape> DeriveColliderShape(const state::Registry &, state::Entity collider, std::optional<AABB> vertex_bounds);
void RederiveColliders(state::Registry &, std::span<const state::Entity>);
