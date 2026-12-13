#pragma once

#include "gpu/EditSelectionOperation.h"
#include "gpu/EditSelectionSummary.h"
#include "metal/Bindless.h"

#include "selection/Selection.h"
#include "selection/SelectionSchema.h"
#include "state/Entity.h"

struct ElementRange;
struct MeshStore;
struct GeometrySelection;
GeometrySelection EditorGeometrySelection(const MeshStore &, uint32_t id);

// Bindless slots of the object and element pick buffers.
struct SelectionSlots {
    explicit SelectionSlots(mtl::BindlessSet &slots)
        : Owner(slots),
          ObjectPickKey(Owner.Allocate(SlotType::Buffer)), ElementPickKey(Owner.Allocate(SlotType::Buffer)), ElementPickId(Owner.Allocate(SlotType::Buffer)),
          ObjectPickSeenBits(Owner.Allocate(SlotType::Buffer)), ObjectBoxBitset(Owner.Allocate(SlotType::Buffer)) {}

    mtl::SlotOwner Owner;
    uint32_t ObjectPickKey, ElementPickKey, ElementPickId, ObjectPickSeenBits, ObjectBoxBitset;
};

// The selection queries below resolve against the viewport's targets, view uniforms, and the display of its frame view.

// Returns the owners of the slots the box hits, in slot order.
// X-ray display includes occluded objects.
std::vector<state::Entity> RunBoxSelect(state::Registry &, state::Entity viewport, std::pair<uvec2, uvec2> box_px);

// Element-level box selection: collects query words, prepares their source-mask changes for history, then publishes and derives the other domains on the GPU.
// The X-ray flag includes occluded elements.
void RunBoxSelectElements(state::Registry &, state::Entity viewport, std::span<const ElementRange> ranges, Element, std::pair<uvec2, uvec2> box_px, bool is_additive);

bool SelectionThrough(const state::Registry &, state::Entity viewport);
uvec2 SelectionPixel(vec2 extent, vec2 fraction);
std::optional<SelectionHit> PickObject(state::Registry &, state::Entity viewport, uvec2 mouse_px, bool cycle = false);

// Returns the owners of the slots a click hits, sorted by distance, depth, and slot, then advances the 8-bit epoch tag.
std::vector<state::Entity> RunObjectPick(state::Registry &, state::Entity viewport, uvec2 mouse_px, uint32_t radius_px = 0);

// Pick the nearest sound-vertex of an object under the cursor.
std::optional<uint32_t> RunSoundVerticesVertexPick(state::Registry &, state::Entity viewport, state::Entity object_entity, uvec2 mouse_px);

// Resolves a click to a mesh identity and canonical element handle without changing selection.
std::optional<ElementHit> RunEditElementPick(state::Registry &, state::Entity viewport, Element, uvec2 mouse_px);
std::optional<ElementHit> ApplyEditElementPick(state::Registry &, std::span<const ElementRange>, Element, std::optional<ElementHit>, bool toggle);

void ApplyEditSelectionCommand(state::Registry &, std::span<const ElementRange>, Element, EditSelectionOperation);
// Replaces each mesh's selection with its listed elements, relative to the domain's first block.
void ApplyEditSelectionLists(state::Registry &, std::span<const std::pair<state::Entity, std::span<const uint32_t>>>, Element);
// Publish root counts into each summary.
// An explicit mode also clears the active element.
void RefreshElementSelectionSummaries(state::Registry &, std::span<const state::Entity>, std::optional<Element> mode = {});
// Brings each mesh's remembered element selection into `mode` and clears its active element.
void ConvertElementSelections(state::Registry &, std::span<const state::Entity> mesh_entities, Element mode);
// Read the shared GPU summary after selection work has completed.
// Other element domains have no current summary.
const EditSelectionSummary *GetElementSelectionSummary(const state::Registry &, state::Entity mesh_entity, Element);
