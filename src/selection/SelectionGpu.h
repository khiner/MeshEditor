#pragma once

#include "gpu/EditSelectionOperation.h"
#include "gpu/EditSelectionSummary.h"
#include "metal/Bindless.h"

#include "selection/Selection.h"

struct MeshStore;
struct GeometrySelection;
GeometrySelection EditorGeometrySelection(const MeshStore &, uint32_t id);

struct SelectionSlots {
    explicit SelectionSlots(mtl::BindlessSet &slots)
        : Owner(slots),
          ObjectPickKey(Owner.Allocate(SlotType::Buffer)), ElementPickKey(Owner.Allocate(SlotType::Buffer)), ElementPickId(Owner.Allocate(SlotType::Buffer)),
          ObjectPickSeenBits(Owner.Allocate(SlotType::Buffer)), ObjectBoxBitset(Owner.Allocate(SlotType::Buffer)) {}

    mtl::SlotOwner Owner;
    uint32_t ObjectPickKey, ElementPickKey, ElementPickId, ObjectPickSeenBits, ObjectBoxBitset;
};

// Use targets, uniforms and display settings from the viewport's current frame.

std::optional<float> PickFocus(state::Registry &, state::Entity viewport, uvec2 pixel);
// Return slot owners in slot order, including occluded objects in X-ray mode.
std::vector<state::Entity> RunBoxSelect(state::Registry &, state::Entity viewport, std::pair<uvec2, uvec2> box_px);

// Capture source mask changes for history before deriving the other selection domains on the GPU.
// X-ray includes occluded elements.
void RunBoxSelectElements(state::Registry &, state::Entity viewport, std::span<const state::Entity> mesh_entities, Element, std::pair<uvec2, uvec2> box_px, bool is_additive);

bool SelectionThrough(const state::Registry &, state::Entity viewport);
uvec2 SelectionPixel(vec2 extent, vec2 fraction);
std::optional<SelectionHit> PickObject(state::Registry &, state::Entity viewport, uvec2 mouse_px, bool cycle = false);

// Return slot owners in distance, depth and slot order and advance the 8-bit epoch.
std::vector<state::Entity> RunObjectPick(state::Registry &, state::Entity viewport, uvec2 mouse_px, uint32_t radius_px = 0);

std::optional<uint32_t> RunSoundVerticesVertexPick(state::Registry &, state::Entity viewport, state::Entity object_entity, uvec2 mouse_px);

// Return the mesh and canonical element handle without changing selection.
std::optional<ElementHit> RunEditElementPick(state::Registry &, state::Entity viewport, Element, uvec2 mouse_px);
std::optional<ElementHit> ApplyEditElementPick(state::Registry &, std::span<const state::Entity>, Element, std::optional<ElementHit>, bool toggle);

void SelectWholeStrands(state::Registry &, std::span<const state::Entity>);
// `query` merges the pending box query, and `lists` holds each mesh's handles to fill.
void ApplyEditSelectionCommand(state::Registry &, std::span<const state::Entity> mesh_entities, Element, EditSelectionOperation, std::optional<ElementHit> picked = {}, bool query = false, std::span<const std::span<const uint32_t>> lists = {});
// Replace selections with elements indexed from each domain's first block.
void ApplyEditSelectionLists(state::Registry &, std::span<const std::pair<state::Entity, std::span<const uint32_t>>>, Element);
// Publish root counts to summaries and clear the active element for an explicit mode.
void RefreshElementSelectionSummaries(state::Registry &, std::span<const state::Entity>, std::optional<Element> mode = {});
// In Edit mode, convert the edited meshes' selections to the element mode and select every element of meshes without one.
void HoldElementSelections(state::Registry &);
// Read only the current domain's summary after GPU selection completes.
const EditSelectionSummary *GetElementSelectionSummary(const state::Registry &, state::Entity mesh_entity, Element);
