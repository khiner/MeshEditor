#pragma once

#include "gpu/InteractionMode.h"
#include "selection/Selection.h"
#include "selection/SelectionSchema.h"

#include <unordered_set>

struct ModeScope {
    InteractionMode Mode;
    bool Armature, BoneEdit, Bone, MeshEdit;
};
ModeScope ScopeOf(const state::Registry &);

// Refresh changed selection aggregates during Settle for constant-time access each frame.

// Each edited mesh's primary object, in Edit mode only.
struct EditPrimaries {
    selection::PrimaryEditObjectMap All, Transformable;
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
    std::vector<state::Entity> Meshes; // The meshes that selected objects draw, sorted.
    bool AllMeshes{true}; // Every selected object is a mesh object.
    bool Transformable{true}; // A scale-locked user of an edited mesh prevents transforms in Edit mode.
    bool Scalable{true}; // A selected scale-locked entity prevents scaling.
    bool HasTransformTarget{false};
};

// Sorted unique keyframes from selected objects' active clips and the active mesh's displayed material.
struct SelectedKeyframes {
    std::vector<float> Frames;
};

// List open subtrees depth first in scene or name order at each level.
struct OutlinerRows {
    enum class SortKind : uint8_t {
        SceneOrder,
        Alphabetical,
    };
    struct Row {
        state::Entity Entity;
        uint32_t Depth;
        bool HasChildren;
    };
    std::vector<Row> Rows;
    std::vector<uint32_t> RowOf; // Row index by entity index, UINT32_MAX for an entity without a row.
    std::unordered_set<state::Entity> Open;
    std::unordered_set<state::Entity> SelectedAncestors;
    state::Entity Scene{state::Null};
    SortKind Sort{SortKind::SceneOrder};

    std::optional<uint32_t> Find(state::Entity) const;
};

void BuildOutlinerRows(const state::Registry &, OutlinerRows &);

// After updating world transforms, refresh changed aggregates and return meshes whose primary edit object changed.
std::vector<state::Entity> UpdateSelectionState(state::Registry &);
