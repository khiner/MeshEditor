#pragma once

#include "selection/Selection.h"
#include <unordered_set>
struct GpuBuffers;
namespace state {
struct IndexSet;
}
namespace mtl {
struct ComputeChain;
} // namespace mtl

struct SyncResult {
    std::vector<state::Entity> NewlyInserted; // The document entities whose render instances took a slot, sorted
    std::vector<state::Entity> NewMeshEntities;
    std::vector<state::Entity> NewExtrasEntities;
    std::vector<state::Entity> Made; // The objects whose new blocks took slots, sorted
    bool SlotsChanged{false};
};

// Moves the mesh's contribution to the flag totals to its record's flags, visible instance count and meshlet work.
void RetallyMesh(state::Registry &, state::Entity mesh_entity);
// Refresh meshlet work and rebind instances to current render records or none for missing records.
// Recompute mesh layout and display fields after the update.
void RepointMeshInstances(state::Registry &, std::span<const state::Entity>);
// Build level-zero meshlets for meshes and procedural bones in one batch in input order.
// Submit for counts and publication and defer LOD attribute refresh to the next submit.
void BuildMeshlets(state::Registry &, mtl::ComputeChain &, std::span<const state::Entity> mesh_entities, std::span<const state::Entity> bone_entities);
// Return whether refreshed material requirements differ from primitive LOD attributes.
bool RefreshMaterialReads(state::Registry &);
// Derive document texture features and active lobes per shown scene from visible instances.
void SyncInstanceMaterials(state::Registry &);
void SyncDisplacement(state::Registry &, bool bindings_changed, bool patterns_changed, bool time_changed, bool moved);
void DeriveMaterialFeatures(state::Registry &);
// Refreshes primitive dependencies and records the refit of coarse groups those changes invalidate.
void RefreshClusterLodAttributes(state::Registry &, mtl::ComputeChain &, std::span<const state::Entity>);
// Build missing hierarchies for face meshes with unpinned instances and return whether any were added.
// The primitives' refreshed LOD attributes record on the chain.
bool BuildDemandedClusterLods(state::Registry &, mtl::ComputeChain &);
// Map shaded cage previews to their primary edit objects. Their picks require original face IDs.
selection::PrimaryEditObjectMap SurfacePreviews(const state::Registry &);
// Return whether shown scenes changed and initialize new SceneBuffers with zero states.
bool SyncShownScenes(state::Registry &);
struct SceneBuffers;
const SceneBuffers &ViewBuffers(const state::Registry &, state::Entity viewport);
// Derives a RenderInstance for the ObjectGeometry of each document entity in RenderChanges::InstanceVisibility.
void DeriveRenderInstances(state::Registry &);
// Allocate slots for new document instances and drawing nodes in new blocks and compact released slots.
// Mark affected buffers for layout and rebuild draw order after slot changes.
SyncResult SyncModelsBuffers(state::Registry &);
// Write marked document owners and their placements, or every slot on a rescope.
// Queue affected armatures for the bone pass and return the union of changed bits.
uint8_t WriteSlotStates(state::Registry &, const state::IndexSet &owners, bool all, std::unordered_set<state::Entity> &armatures);
// Wait for live consumers before resizing, retain required transmission targets and rebind changed samplers.
// Returns whether a target changed.
bool SyncViewportRenderResources(state::Registry &, state::Entity viewport, numeric::uvec2 render_extent);
// Test Hidden and, for placed entities, PlacedHidden on the owner and placement sources at every depth.
// Parent visibility is local to each object's scene.
bool PlacedHidden(const state::Registry &, state::Entity);
// Include the visibility held at the start and end of the shot.
bool VisibleDuring(const state::Registry &, state::Entity, double start, double end);
// Combine authored visibility, scene membership and workspace filters.
bool HiddenIn(const state::Registry &, state::Entity, state::Entity scene);
// Return Selected and Active bits for the object or its placement according to SelectionOwner.
uint8_t SelectionBits(const state::Registry &, std::pair<state::Entity, uint32_t> owner);
// Combine selection and visibility in each shown scene from first and return the union of changed bits.
uint8_t WriteInstanceState(const state::Registry &, state::Entity, uint32_t first, std::span<const uint8_t> selection);
// Use screen-space outlines only for selected face meshes.
bool IsSilhouetteEligible(const state::Registry &, state::Entity mesh_entity);
