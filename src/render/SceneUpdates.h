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
    bool SlotsChanged{false}; // An instance slot was inserted, removed or moved.
};

// Moves the mesh's contribution to the flag totals to its record's flags, visible instance count and meshlet work.
void RetallyMesh(state::Registry &, state::Entity mesh_entity);
// Points the meshes' instances at their current render records, or at none for a mesh without render records, and refreshes their meshlet work.
// Each mesh's layout and record display fields rederive at the end of the settle pass.
void RepointMeshInstances(state::Registry &, std::span<const state::Entity>);
// Builds and places level-zero meshlets for the meshes and the procedural bone meshes in one batch on the chain, in input order.
// The build submits the chain for its counts and publication, and the refreshed LOD attributes run with its next submit.
void BuildMeshlets(state::Registry &, mtl::ComputeChain &, std::span<const state::Entity> mesh_entities, std::span<const state::Entity> bone_entities);
// The mesh attributes a primitive drawing the material at the record index reads, where `debug_channels` holds one bit per DebugChannel a viewport shows and a mesh with `authored_tangents` reads its tangents.
uint32_t MaterialAttributes(const state::Registry &, uint32_t material, uint32_t debug_channels, bool authored_tangents);
// Recomputes each material's required LOD attributes and returns whether any differ from the attributes the primitives contain.
bool RefreshMaterialLodAttributes(state::Registry &);
// Derives the shading features that follow the materials: the texture features of the document's materials, and for each shown scene the lobes its shown instances' materials make live.
void SyncInstanceMaterials(state::Registry &);
void DeriveMaterialFeatures(state::Registry &);
// Refreshes primitive dependencies and records the refit of coarse groups those changes invalidate.
void RefreshClusterLodAttributes(state::Registry &, mtl::ComputeChain &, std::span<const state::Entity>);
// Builds the cluster hierarchy for each face mesh that lacks one and that an unpinned instance draws, and returns whether any mesh took one.
// The primitives' refreshed LOD attributes record on the chain.
bool BuildDemandedClusterLods(state::Registry &, mtl::ComputeChain &);
// Keeps SceneBuffers on each shown scene and no other, with zero states in each newly shown scene, and returns whether the shown scenes changed.
bool SyncShownScenes(state::Registry &);
// Derives a RenderInstance for the ObjectGeometry of each document entity in RenderChanges::InstanceVisibility.
void DeriveRenderInstances(state::Registry &);
// Places the new render instances of document entities and gives each drawing node of each new block a run of slots, with a render instance for each of its entities, and compacts the released slots.
// It marks each buffer entity whose slots changed for layout, and lists the slots in drawing order again where any changed.
SyncResult SyncModelsBuffers(state::Registry &);
// The armatures whose bone and joint states the bone pass writes, sorted, and the state bits that changed in any slot.
struct SlotStateWrites {
    std::vector<state::Entity> Armatures;
    uint8_t Changed{};
};
// Writes the state of each slot whose bytes differ from its state: of the placed entities' own slots and blocks, of the slots that follow the selected and hidden entities, and of every slot where `all`.
// A selection reaches the entity's own slot and its block, whose entities are what it places at any depth.
// A visibility change also reaches each block holding a node of the entity.
// The bone pass writes the reached bone and joint slots, and with `all` those whose hidden bit differs from PlacedHidden.
SlotStateWrites WriteSlotStates(state::Registry &, std::span<const state::Entity> selected, std::span<const state::Entity> hidden, std::span<const state::Entity> placed, bool all);
// Sizes the viewport's targets to the render extent once the live consumer finishes sampling them, keeps the transmission target its lighting needs, and binds the sampler slot of each target that changed.
// Returns whether a target changed.
bool SyncViewportRenderResources(state::Registry &, state::Entity viewport, numeric::uvec2 render_extent);
// Whether the entity is hidden where it draws: it is Hidden, or for an entity of a block the block's object is PlacedHidden, or the source of its node or of a node placing it at any depth is.
// A placed entity's parent does not hide it, since Hidden holds each object's visibility in its own scene.
bool PlacedHidden(const state::Registry &, state::Entity);
// Whether the node draws hidden in the scene: PlacedHidden, or outside the scene.
bool HiddenIn(const state::Registry &, state::Entity, state::Entity scene);
// The Selected and Active state bits of the slots that follow the object, or the object's placement, as SelectionOwner gives them: where the object is selected or active, or holds the placement selected or active.
uint8_t SelectionBits(const state::Registry &, std::pair<state::Entity, uint32_t> owner);
// Writes the base states into the run of slots from `first` in each shown scene's states where they differ, with the hidden bit also set in each scene the entity is outside, and returns the bits that changed.
uint8_t WriteInstanceState(const state::Registry &, state::Entity, uint32_t first, std::span<const uint8_t> base);
// Whether a mesh's selected instances outline through the screen-space silhouette, which face meshes do and extras, bones, and joints do not.
bool IsSilhouetteEligible(const state::Registry &, state::Entity mesh_entity);
