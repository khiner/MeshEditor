#pragma once

#include "Range.h"
#include "object/ObjectSchema.h"
#include "state/Entity.h"

#include <set>
#include <vector>

// Data owners affected by object destruction, resolved against survivors after the frame's actions.
// Destroyed components queue their store entries and buffer ranges, released together in the settle pass.
struct PendingObjectRemovals {
    std::set<state::Entity> Buffers, Armatures;
    std::vector<uint32_t> StoreIds;
    std::vector<Range> InstanceRanges, DeformRanges, MorphRanges, SoundVertexRanges;
    std::vector<Range> BoundsEntryRanges, DeriveEntryRanges, PreludeTileRanges;
    std::vector<state::Entity> Dependents; // Entities a destroyed entity owned, destroyed after it
};
// A scene reset drops the queued removals, whose entities and ranges belong to the reset scene.
void Reset(PendingObjectRemovals &, state::Registry &);

// Slot runs of destroyed render instances and blocks, and retired owners, resolved together by SyncModelsBuffers.
struct PendingSlots {
    std::vector<Range> Released;
    std::vector<state::Entity> Retired;
};
// A scene reset drops the queued slots, whose owners and slots belong to the reset scene.
void Reset(PendingSlots &, state::Registry &);
