#pragma once

void Unlink(state::Registry &, state::Entity node);
// Move a linked node before another child of the same parent.
void MoveBefore(state::Registry &, state::Entity node, state::Entity sibling);

// Append under the new parent or to the root list while preserving local Transform.
// Detached roots inherit previous scenes and parented roots give up their membership.
void SetParent(state::Registry &, state::Entity child, state::Entity parent);

// Preserve world poses using inverse(parent_world) * old_world with published transforms for owned nodes.
// Nonuniform scale can cause decomposition loss.
// Leave the parent and its ancestors in place and return whether children included an ancestor.
bool SetParentKeepWorld(state::Registry &, std::span<const state::Entity> children, state::Entity parent, std::span<const state::Entity> owned);
