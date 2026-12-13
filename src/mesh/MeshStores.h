#pragma once
#include "state/Entity.h"

#include <vector>

struct MeshEntities {
    std::vector<state::Entity> ByStore;
};
inline void Reset(MeshEntities &entities, state::Registry &) { entities.ByStore.clear(); }

void RegisterMeshStoreHandlers(state::Registry &);
// Return the evaluating or owning mesh entity or null.
state::Entity MeshEntityOf(const state::Registry &, uint32_t store_id);
