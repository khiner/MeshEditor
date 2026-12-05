#pragma once

// Registry-mutating scene-graph operations: reparenting.

// Unlinks the node from its sibling list, leaving it in none.
void Unlink(state::Registry &, state::Entity node);

// Links the child last among the parent's children, or last among the roots for a null parent, after unlinking it.
// A child leaving a parent for the roots keeps its old root's scenes, and a root taking a parent leaves its own.
// The child keeps its local Transform, so its world becomes the parent's world times its Transform.
void SetParent(state::Registry &, state::Entity child, state::Entity parent);

// Links the children under the parent, preserving each child's world pose by decomposing inverse(parent_world)*old_world into Transform.
// An owned node's world pose is its published world transform, as in ComposeTransform.
// The parent itself and its ancestors stay where they are.
// Returns whether an ancestor of the parent was among the children.
// Nonuniform parent scaling makes this decomposition lossy, as in BKE_object_apply_parent_inverse.
bool SetParentKeepWorld(state::Registry &, std::span<const state::Entity> children, state::Entity parent, std::span<const state::Entity> owned);
