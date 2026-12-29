#pragma once

#include "gpu/InteractionMode.h"
#include "selection/Selection.h"

#include "state/Table.h"
#include <unordered_map>
#include <unordered_set>

struct ModeScope {
    InteractionMode Mode;
    bool Armature, BoneEdit, Bone, MeshEdit;
};
ModeScope ScopeOf(const state::Registry &);

// Refresh changed selection aggregates during Settle for constant-time access each frame.

// Each edited mesh's primary object, in Edit mode only.
struct EditPrimaries {
    selection::PrimaryEditObjectMap Drawn; // Over the shown scenes, preferring the acting scene's object.
    selection::PrimaryEditObjectMap All, Transformable; // In the acting scene.
    vec3 SelectedShapeOffset{};
};

// Choose one visible selected object per mesh, preferring the active object and then the lowest ID.
// Transformable excludes scale-locked objects.
EditPrimaries ComputeEditPrimaries(const state::Registry &);

struct TransformRoots {
    // Use selected bones or objects without selected ancestors.
    // In bone Edit mode include every selected bone because rest-pose edits do not propagate during drags.
    std::vector<state::Entity> Roots;
    // The roots' mean world position, with a selected tip contributing in bone edit mode.
    vec3 PivotPosition{};
    // The active entity's world rotation, the active bone's in bone modes.
    quat PivotRotation{1, 0, 0, 0};
};

struct SelectionFlags {
    std::vector<state::Entity> Meshes; // The meshes that selected objects of the acting scene draw, sorted.
    std::vector<state::Entity> ShownMeshes; // As Meshes, for every shown scene.
    bool AllMeshes{true}; // Every selected object is a mesh object.
    bool Transformable{true}; // A scale-locked user of an edited mesh prevents transforms in Edit mode.
    bool Scalable{true}; // A selected scale-locked entity prevents scaling.
    bool HasTransformTarget{false};

    // Keep selection aggregates current when only a few objects change visibility.
    state::IndexSet Visible;
    uint32_t NonMesh{}, Locked{};
    std::unordered_map<state::Entity, uint32_t> Users;
};

// Sorted unique keyframes from selected objects' active clips and the active mesh's displayed material.
struct SelectedKeyframes {
    std::vector<double> Frames;
};


// List open subtrees depth first in scene or name order at each level.
struct OutlinerRows {
    struct Row {
        state::Entity Entity;
        uint32_t Depth;
        bool HasChildren;
    };
    std::vector<Row> Rows;
    std::string Search;
    std::unordered_set<state::Entity> Open;
    std::unordered_set<state::Entity> SelectedAncestors;
    state::Entity Scene{state::Null};
    bool Alphabetical{}, ShowChildren{true};
    uint64_t Revision{};
};

bool MatchesSearch(std::string_view name, std::string_view filter, bool prefix = false);
void BuildOutlinerRows(const state::Registry &, OutlinerRows &);
std::vector<OutlinerRows::Row> UngroupedObjectRows(const state::Registry &, const OutlinerRows &, const state::IndexSet &grouped);
// Members are in entity order. Reuse scene order across branches.
std::vector<OutlinerRows::Row> CollectionObjectRows(const state::Registry &, const OutlinerRows &, std::span<const state::Entity> members, std::vector<uint32_t> &sceneOrder);

// After updating world transforms, refresh changed aggregates and return meshes whose drawn primary object changed.
std::vector<state::Entity> UpdateSelectionState(state::Registry &, bool rescope, const state::IndexSet &changed);
