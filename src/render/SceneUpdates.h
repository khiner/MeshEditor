#pragma once

#include "gpu/PbrFeature.h"
#include "selection/Selection.h"
struct GpuBuffers;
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
// Include authored tangents when present and interpret debug_channels as one bit per visible DebugChannel.
uint32_t MaterialAttributes(const state::Registry &, uint32_t material, uint32_t debug_channels, bool authored_tangents);
// Return whether refreshed material requirements differ from primitive LOD attributes.
bool RefreshMaterialLodAttributes(state::Registry &);
// Derive document texture features and active lobes per shown scene from visible instances.
void SyncInstanceMaterials(state::Registry &);
void SyncDisplacement(state::Registry &, bool bindings_changed, bool patterns_changed, bool time_changed, bool moved);
void DeriveMaterialFeatures(state::Registry &);
// Refreshes primitive dependencies and records the refit of coarse groups those changes invalidate.
void RefreshClusterLodAttributes(state::Registry &, mtl::ComputeChain &, std::span<const state::Entity>);
// Build missing hierarchies for face meshes with unpinned instances and return whether any were added.
// The primitives' refreshed LOD attributes record on the chain.
bool BuildDemandedClusterLods(state::Registry &, mtl::ComputeChain &);
// Return whether shown scenes changed and initialize new SceneBuffers with zero states.
bool SyncShownScenes(state::Registry &);
// Derives a RenderInstance for the ObjectGeometry of each document entity in RenderChanges::InstanceVisibility.
void DeriveRenderInstances(state::Registry &);
// Allocate slots for new document instances and drawing nodes in new blocks and compact released slots.
// Mark affected buffers for layout and rebuild draw order after slot changes.
SyncResult SyncModelsBuffers(state::Registry &);
// Return sorted armatures requiring bone and joint updates and the union of changed state bits.
struct SlotStateWrites {
    std::vector<state::Entity> Armatures;
    uint8_t Changed{};
};
// Update only changed state bytes in affected slots or check every slot with all.
// Include the selected object's own slot and all placements at any depth.
// Include all referencing blocks for visibility changes.
// Delegate affected bones and joints to the bone pass, including stale PlacedHidden bits with all.
SlotStateWrites WriteSlotStates(state::Registry &, std::span<const state::Entity> selected, std::span<const state::Entity> hidden, std::span<const state::Entity> placed, bool all);
// Wait for live consumers before resizing, retain required transmission targets and rebind changed samplers.
// Returns whether a target changed.
bool SyncViewportRenderResources(state::Registry &, state::Entity viewport, numeric::uvec2 render_extent);
// Test Hidden and, for placed entities, PlacedHidden on the owner and placement sources at every depth.
// Parent visibility is local to each object's scene.
bool PlacedHidden(const state::Registry &, state::Entity);
// Include the visibility held at the start and end of the shot.
bool VisibleDuring(const state::Registry &, state::Entity, double start, double end);
// Whether the node draws hidden in the scene: PlacedHidden, or outside the scene.
bool HiddenIn(const state::Registry &, state::Entity, state::Entity scene);
// Return Selected and Active bits for the object or its placement according to SelectionOwner.
uint8_t SelectionBits(const state::Registry &, std::pair<state::Entity, uint32_t> owner);
// Write changed states in each shown scene from first, hide entities outside that scene and return the union of changed bits.
uint8_t WriteInstanceState(const state::Registry &, state::Entity, uint32_t first, std::span<const uint8_t> base);
// Use screen-space outlines only for selected face meshes.
bool IsSilhouetteEligible(const state::Registry &, state::Entity mesh_entity);
